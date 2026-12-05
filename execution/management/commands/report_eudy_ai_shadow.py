"""Read-only replay of Eudy's recorded BingX candidate rankings."""
import json
from collections import Counter, defaultdict
from datetime import timedelta
from math import isfinite

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from core.models import AiFeedbackEvent
from marketdata.models import Candle


HORIZON = timedelta(hours=1)
MINUTE = timedelta(minutes=1)
DEFAULT_SLIPPAGE_BPS = 2.0
MIN_PAIRS = 30
METHOD = (
    "Estimated single-choice returns on the same notional (minimum quoted across candidates in each event). "
    "Entry uses the next minute's open after the decision. Exit uses the last closed 1m candle within "
    "60 minutes of the decision. Prices come from the recorded market-data feed. Each fill pays half "
    "the candidate's recorded spread plus the stated slippage. Fees apply on both fill notionals. "
    "Each paired AI result includes its estimated API expense at USD/USDT parity. Other API costs "
    "appear under outside_pairs. The bot arm uses its first placed pick or cash. Time exits exclude "
    "funding and managed stops or targets. Totals sum event outcomes and windows may overlap."
)


def _number(value, *, signed=False):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) and (signed or number >= 0) else None


def _timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        stamp = parse_datetime(value)
    except ValueError:
        return None
    return stamp if stamp and timezone.is_aware(stamp) else None


class MissingEvidence(Exception):
    def __init__(self, reason, symbol=None):
        super().__init__(reason)
        self.reason = reason
        self.symbol = symbol


def _rank_outcomes(payload, now, api_cost, slippage_bps):
    decision = _timestamp(payload.get("decided_at"))
    asof = _timestamp(payload.get("asof"))
    if not asof or not decision or not asof <= decision <= now:
        raise MissingEvidence("invalid_decision_time")
    if payload.get("expires_at") is not None:
        expires = _timestamp(payload["expires_at"])
        if not expires:
            raise MissingEvidence("invalid_expiry")
        if decision >= expires:
            raise MissingEvidence("late_decision")
    if now < decision + HORIZON:
        raise MissingEvidence("awaiting_horizon")
    if api_cost is None:
        raise MissingEvidence("missing_api_cost")

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or len(candidates) < 2:
        raise MissingEvidence("insufficient_candidates")
    by_symbol = {}
    notionals = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise MissingEvidence("invalid_candidate")
        symbol = candidate.get("symbol")
        if not isinstance(symbol, str) or not symbol or symbol in by_symbol:
            raise MissingEvidence("invalid_candidate_symbols")
        notional = _number(candidate.get("notional"))
        if not notional:
            raise MissingEvidence("missing_candidate_notional", symbol)
        by_symbol[symbol] = candidate
        notionals.append(notional)
    notional = min(notionals)
    picks = {"ai": payload.get("pick"), "strength": payload.get("strength_pick"), "bot": payload.get("bot_pick")}
    for arm, pick in picks.items():
        if arm == "bot" and pick is None and "bot_pick" in payload:
            if all(candidate.get("placed") is False for candidate in candidates):
                continue
        if not isinstance(pick, str) or pick not in by_symbol:
            raise MissingEvidence(f"missing_{arm}_pick")
        if arm == "bot" and by_symbol[pick].get("placed") is not True:
            raise MissingEvidence("unconfirmed_bot_placement", pick)

    minute = decision.replace(second=0, microsecond=0)
    entry_bar, exit_bar = minute + MINUTE, minute + HORIZON - MINUTE
    symbols = {pick for pick in picks.values() if pick}
    bars = {
        (symbol, ts): (open_px, close_px)
        for symbol, ts, open_px, close_px in Candle.objects.filter(
            instrument__symbol__in=symbols, timeframe=Candle.Timeframe.M1, ts__in=(entry_bar, exit_bar)
        ).values_list("instrument__symbol", "ts", "open", "close")
    }
    trading_pnl = {None: 0.0}
    for symbol in sorted(symbols):
        candidate = by_symbol[symbol]
        if candidate.get("side") not in ("buy", "sell") or not _number(candidate.get("price")):
            raise MissingEvidence("missing_candidate_side_or_price", symbol)
        spread = _number(candidate.get("spread_bps"))
        fee = _number(candidate.get("fee_bps"))
        if spread is None or fee is None:
            raise MissingEvidence("missing_spread_or_fee", symbol)
        friction = (spread / 2 + slippage_bps) / 10_000
        if friction >= 1 or fee >= 10_000:
            raise MissingEvidence("invalid_trading_cost", symbol)
        entry = _number(bars.get((symbol, entry_bar), (None, None))[0])
        exit_px = _number(bars.get((symbol, exit_bar), (None, None))[1])
        if not entry or not exit_px:
            raise MissingEvidence("missing_entry_bar" if not entry else "missing_exit_bar", symbol)
        direction = 1 if candidate["side"] == "buy" else -1
        fill_in = entry * (1 + direction * friction)
        fill_out = exit_px * (1 - direction * friction)
        quantity = notional / fill_in
        trading_pnl[symbol] = quantity * (direction * (fill_out - fill_in) - (fill_in + fill_out) * fee / 10_000)
    net = {arm: trading_pnl[pick] for arm, pick in picks.items()}
    net["ai"] -= api_cost
    return {
        "picks": picks, "common_notional_usdt": notional, "net_usdt": net,
        "entry_at": entry_bar.isoformat(), "exit_at": (exit_bar + MINUTE).isoformat(),
    }


def _cost_bucket():
    return {"events": 0, "known_usd": 0.0, "positive_cost_events": 0, "unknown_cost_events": 0}


def _add_cost(bucket, cost):
    bucket["events"] += 1
    if cost is None:
        bucket["unknown_cost_events"] += 1
    else:
        bucket["known_usd"] += cost
        bucket["positive_cost_events"] += cost > 0


def build_report(*, since, now, slippage_bps=DEFAULT_SLIPPAGE_BPS, details=False):
    events = AiFeedbackEvent.objects.filter(
        account_alias="eudy", account_service="bingx", event_type="eudy_shadow_rank",
        created_at__gte=since, created_at__lte=now,
    ).order_by("created_at", "pk").values_list("pk", "payload_json")
    totals = {"ai": 0.0, "strength": 0.0, "bot": 0.0}
    different_picks = {"strength": 0, "bot": 0}
    statuses = defaultdict(_cost_bucket)
    costs = {group: _cost_bucket() for group in ("all", "paired", "outside_pairs")}
    excludes = Counter()
    evidence_fields = ("price", "notional", "fee_bps", "spread_bps", "relative_strength_bps")
    missing_by_field = dict.fromkeys(evidence_fields, 0)
    candidates_seen = 0
    rows = []
    bot_cash = 0
    for event_id, payload in events.iterator():
        payload = payload if isinstance(payload, dict) else {}
        status = payload.get("status")
        if not isinstance(status, str) or not status:
            status = "unknown"
        cost = _number(payload.get("api_cost_usd"))
        _add_cost(statuses[status], cost)
        _add_cost(costs["all"], cost)
        row = {"event_id": event_id, "status": status, "api_cost_usd": cost}
        snapshots = payload.get("candidates")
        if isinstance(snapshots, list):
            candidates_seen += len(snapshots)
            for snapshot in snapshots:
                candidate = snapshot if isinstance(snapshot, dict) else {}
                for field in evidence_fields:
                    value = _number(candidate.get(field), signed=(field == "relative_strength_bps"))
                    missing_by_field[field] += value is None or (field in ("price", "notional") and value == 0)
        try:
            if status != "ok":
                raise MissingEvidence(f"status_{status}")
            result = _rank_outcomes(payload, now, cost, slippage_bps)
        except MissingEvidence as exc:
            excludes[exc.reason] += 1
            row.update(exclusion=exc.reason, symbol=exc.symbol)
            _add_cost(costs["outside_pairs"], cost)
        else:
            row.update(result)
            _add_cost(costs["paired"], cost)
            for arm in totals:
                totals[arm] += result["net_usdt"][arm]
            for baseline in different_picks:
                different_picks[baseline] += result["picks"]["ai"] != result["picks"][baseline]
            bot_cash += result["picks"]["bot"] is None
        if details:
            rows.append(row)

    pairs = costs["paired"]["events"]
    report = {
        "account": "eudy/bingx", "from": since.isoformat(), "to": now.isoformat(),
        "method": METHOD, "slippage_bps_per_side": slippage_bps,
        "pairs": pairs, "minimum_descriptive_sample": MIN_PAIRS,
        "sample": "insufficient_pairs" if pairs < MIN_PAIRS else "descriptive_only",
        "estimated_paired_net_usdt": totals if pairs else None,
        "estimated_paired_ai_minus_baseline_usdt": {
            arm: totals["ai"] - totals[arm] for arm in different_picks
        } if pairs else None,
        "different_picks_from_ai": different_picks, "bot_cash_pairs": bot_cash,
        "candidate_snapshots": candidates_seen, "missing_candidate_fields": missing_by_field,
        "api_cost": costs, "status_and_cost": dict(statuses), "exclusions": dict(excludes),
    }
    if details:
        report["events"] = rows
    return report


class Command(BaseCommand):
    help = "Compare recorded Eudy AI, relative-strength and bot picks on the same 60-minute window."

    def add_arguments(self, parser):
        parser.add_argument("--days", type=int, default=7)
        parser.add_argument("--slippage-bps", type=float, default=DEFAULT_SLIPPAGE_BPS,
                            help="Additional estimated adverse slippage per side (default 2 bps).")
        parser.add_argument("--details", action="store_true", help="Include event IDs and individual results or exclusions.")
        parser.add_argument("--json", action="store_true", help="Compact JSON for downstream processing.")

    def handle(self, *args, **options):
        slip = _number(options["slippage_bps"])
        if options["days"] < 1 or slip is None or slip >= 10_000:
            raise CommandError("Use positive --days and finite --slippage-bps between 0 and 10000 (exclusive upper bound).")
        now = timezone.now()
        report = build_report(since=now - timedelta(days=options["days"]), now=now,
                              slippage_bps=slip, details=options["details"])
        self.stdout.write(json.dumps(report, indent=None if options["json"] else 2, allow_nan=False))
