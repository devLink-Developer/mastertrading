"""Observe Eudy's eligible entry candidates after trading. Never submit exchange orders."""
import json
import logging
from datetime import timedelta

import httpx
from django.conf import settings
from django.db import transaction
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from core.exchange_runtime import get_runtime_exchange_context
from core.models import AiFeedbackEvent, ApiProviderConfig
from execution.ai_entry_gate import _collect_output_text
from marketdata.models import Candle

logger = logging.getLogger(__name__)
EVENT = "eudy_shadow_rank"
NAMESPACE = "bingx:live:live:eudy"


def enabled(account_alias, service):
    return settings.EUDY_AI_SHADOW_ENABLED and account_alias == "eudy" and service == "bingx"


def needs_independent_check(reason):
    return reason in {"daily_trade_cap", "global_daily_trade_cap", "atomic_daily_trade_cap:cap_reached",
                      "effective_leverage_cap_below_min_qty", "margin_unavailable", "margin_cap_below_min_qty",
                      "insufficient_margin"} or str(reason).startswith("cross_symbol_correlation:")


def candidate(inst, sig, side, score, price, sl, tp, notional, atr, spread, market, session, btc_state):
    fee = (market or {}).get("taker")
    return {
        "symbol": inst.symbol, "signal_id": sig.pk, "side": side, "score": float(score),
        "strategy": sig.strategy, "session": session, "btc_state": btc_state,
        "price": float(price), "sl_price": float(sl), "tp_price": float(tp),
        "notional": float(notional), "atr_pct": float(atr) if atr is not None else None,
        "spread_bps": float(spread) if spread is not None else None,
        "fee_bps": float(fee) * 10000 if fee is not None else None,
        "expires_at": (sig.ts + timedelta(seconds=settings.SIGNAL_TTL_SECONDS)).isoformat(),
    }


def save_cycle(rows, asof, exposure, baseline_equity):
    """Called after releasing the trading lock. Only the separate data worker uses OpenAI."""
    try:
        if len({r["symbol"] for r in rows}) < 2:
            return
        expires = min(parse_datetime(r["expires_at"]) for r in rows)
        data = {
            "asof": asof.isoformat(), "expires_at": expires.isoformat(),
            "candidates": rows, "bot_pick": next((r["symbol"] for r in rows if r["placed"]), None),
            "gross_exposure_pct": round(100 * exposure / baseline_equity, 3) if baseline_equity > 0 else None,
            "strength_pick": None, "pick": None, "decided_at": None, "api_cost_usd": 0,
            "status": "queued", "method": "same_cycle_v1",
        }
        AiFeedbackEvent.objects.create(event_type=EVENT, account_alias="eudy", account_service="bingx",
                                       reason="queued", payload_json=data)
    except Exception as exc:
        logger.warning("Eudy shadow cycle could not be recorded (%s)", type(exc).__name__)


def _relative_moves(rows, asof):
    # Exact, fully closed 1m candles. All symbols share the same endpoints.
    end = asof.replace(second=0, microsecond=0) - timedelta(minutes=1)
    start = end - timedelta(minutes=15)
    symbols = {r["symbol"] for r in rows} | {"BTCUSDT"}
    closes = {(s, t): float(v) for s, t, v in Candle.objects.filter(
        instrument__symbol__in=symbols, timeframe="1m", ts__in=[start, end]
    ).values_list("instrument__symbol", "ts", "close")}
    moves = {s: (closes[s, end] / closes[s, start] - 1) * 10000 for s in symbols
             if closes.get((s, start), 0) > 0 and closes.get((s, end), 0) > 0}
    for row in rows:
        symbol = row["symbol"]
        row["relative_strength_bps"] = None
        if symbol in moves and "BTCUSDT" in moves:
            sign = 1 if row["side"] == "buy" else -1
            row["relative_strength_bps"] = round(sign * (moves[symbol] - moves["BTCUSDT"]), 3)
    if any(r[k] is None for r in rows for k in ("relative_strength_bps","fee_bps","spread_bps")):
        return None
    return min(rows, key=lambda r: (-(r["relative_strength_bps"] - 2*r["fee_bps"] - r["spread_bps"]),
                                     r["symbol"]))["symbol"]


def _ask(profile, rows, exposure):
    # Stable symbol order and explicit allowlist keep the bot's actual choices and identifiers private.
    keys = ("symbol","side","score","strategy","session","btc_state","price","sl_price","tp_price",
            "atr_pct","spread_bps","fee_bps","relative_strength_bps")
    candidates = [{k: r.get(k) for k in keys} for r in sorted(rows, key=lambda r: r["symbol"])]
    symbols = [r["symbol"] for r in candidates]
    schema = {"type":"object","additionalProperties":False,"required":["pick","reason"],
              "properties":{"pick":{"type":"string","enum":symbols},"reason":{"type":"string"}}}
    body = {
        "model":profile.model_name, "store":False, "max_output_tokens":200,
        "instructions":"Choose one candidate for a 60-minute paper comparison. Consider relative strength "
                       "in its direction, exposure and trading costs. Give one brief reason. Only use these data.",
        "input":json.dumps({"candidates":candidates, "gross_exposure_pct":exposure}, allow_nan=False),
        "text":{"format":{"type":"json_schema","name":"candidate_choice","strict":True,"schema":schema}},
    }
    if profile.model_name == "gpt-5":
        body["reasoning"] = {"effort":"minimal"}
    response = httpx.post("https://api.openai.com/v1/responses", headers={"Authorization":"Bearer "+profile.api_key},
                          json=body, timeout=min(12, max(1, profile.timeout_seconds)))
    response.raise_for_status()
    return response.json()


def _cost(model, usage):
    # Standard GPT-5 USD per million tokens. Keep unpriced/unknown usage out of net results.
    if model != "gpt-5" or not isinstance(usage, dict):
        return None
    if not all(isinstance(usage.get(k), int) and usage[k] >= 0 for k in ("input_tokens","output_tokens")):
        return None
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    if not isinstance(cached, int) or not 0 <= cached <= usage["input_tokens"]:
        return None
    return ((usage["input_tokens"]-cached)*1.25 + cached*0.125 + usage["output_tokens"]*10)/1_000_000


def process_one():
    ctx = get_runtime_exchange_context()
    if not enabled(ctx.get("account_alias"), ctx.get("service")) or ctx.get("risk_namespace") != NAMESPACE:
        return "disabled"
    # Claim committed before network I/O. An interrupted request is never replayed.
    pending = AiFeedbackEvent.objects.filter(event_type=EVENT, account_alias="eudy", account_service="bingx")
    with transaction.atomic():
        # SQLite ignores skip_locked (test DB); production uses PostgreSQL.
        row = pending.filter(reason="queued").select_for_update(skip_locked=True).order_by("id").first()
        if not row:
            return "idle"
        data = dict(row.payload_json, status="processing", api_cost_usd=None)
        row.reason, row.payload_json = "processing", data
        row.save(update_fields=["reason","payload_json","updated_at"])
    status = "error"
    try:
        expires = parse_datetime(data["expires_at"])
        if timezone.now() >= expires:
            status, data["api_cost_usd"] = "expired", 0
        else:
            profile = ApiProviderConfig.objects.filter(pk=ctx.get("ai_provider_config_id"), provider="openai",
                                                        active=True).first() if ctx.get("ai_enabled") else None
            if not profile or not profile.api_key or profile.base_url.rstrip("/") not in ("","https://api.openai.com/v1"):
                status, data["api_cost_usd"] = "unavailable", 0
            else:
                rows = data["candidates"]
                data["strength_pick"] = _relative_moves(rows, parse_datetime(data["asof"]))
                if data["strength_pick"] is None or data["gross_exposure_pct"] is None:
                    status, data["api_cost_usd"] = "unavailable", 0
                    data["unavailable_reason"] = "insufficient_comparison_inputs"
                elif timezone.now() >= expires:
                    status, data["api_cost_usd"] = "expired", 0
                else:
                    data["requested_at"] = timezone.now().isoformat()
                    reply = _ask(profile, rows, data["gross_exposure_pct"])
                    decided = timezone.now()
                    data.update(decided_at=decided.isoformat(), model=profile.model_name,
                                usage=reply.get("usage"), api_cost_usd=_cost(profile.model_name,reply.get("usage")))
                    answer = json.loads(_collect_output_text(reply))
                    if reply.get("status") != "completed" or answer.get("pick") not in {r["symbol"] for r in rows}:
                        raise ValueError("Invalid shadow decision")
                    data.update(pick=answer["pick"], explanation=str(answer.get("reason",""))[:240])
                    status = "ok" if decided < expires else "late"
    except httpx.HTTPStatusError as exc:
        data["http_status"] = exc.response.status_code
        if exc.response.status_code in {400, 401, 403, 429}:
            data["api_cost_usd"] = 0
    except Exception as exc:
        data["error_type"] = type(exc).__name__
    data["status"] = status
    row.payload_json, row.reason = data, status
    row.save(update_fields=["payload_json","reason","updated_at"])
    return status
