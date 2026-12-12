"""
Telegram notification service for critical trading events.
"""
from __future__ import annotations

import logging
import re
from html import escape, unescape
from .alert_text import account, badge, dot, strategy_block as _strategy_block

import httpx
from django.conf import settings

from core.exchange_runtime import get_runtime_exchange_context

logger = logging.getLogger(__name__)

E_ROCKET = "\U0001F680"
E_TROPHY = "\U0001F3C6"
E_STOP = "\U0001F6D1"
E_WARN = "\u26a0\ufe0f"
E_ERROR = "\U0001F6A8"
E_UP = "\u2b06\ufe0f"
E_DOWN = "\u2b07\ufe0f"
E_GREEN = "\U0001F7E2"
E_RED = "\U0001F534"


def _runtime_context() -> tuple[str, str]:
    try:
        ctx = get_runtime_exchange_context()
        return account(ctx), str(ctx.get("primary_asset") or "USDT")
    except Exception:
        return account(), "USDT"


def _plain(text):
    return unescape(re.sub(r"</?(?:b|i|code|pre|u|s)>", "", text))


def _price(value):
    whole, frac = f"{value:.10f}".split(".")
    return whole+"."+frac.rstrip("0").ljust(4,"0")


def send_telegram(message: str, parse_mode: str | None = "HTML") -> bool:
    """Send a Telegram message. Returns True if successful."""
    if not settings.TELEGRAM_ENABLED:
        return False
    if len(message.encode("utf-16-le")) > 8100:
        message = _plain(message) if parse_mode else message
        message = message.encode("utf-16-le")[:8000].decode("utf-16-le","ignore")+"…"
        parse_mode = None
    token = settings.TELEGRAM_BOT_TOKEN
    chat_id = settings.TELEGRAM_CHAT_ID
    if not token or not chat_id:
        logger.debug("Telegram not configured (missing token or chat_id)")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        payload = {"chat_id": chat_id, "text": message}
        if parse_mode:
            payload["parse_mode"] = parse_mode
        resp = httpx.post(
            url,
            json=payload,
            timeout=10,
        )
        if resp.status_code == 200:
            return True

        # Fallback: retry without parse mode when Telegram rejects HTML entities/tags.
        text_lower = resp.text.lower()
        if parse_mode and resp.status_code == 400 and "can't parse entities" in text_lower:
            logger.warning(
                "Telegram API parse error with parse_mode=%s; retrying without parse_mode",
                parse_mode,
            )
            fallback_resp = httpx.post(
                url,
                json={"chat_id": chat_id, "text": _plain(message)},
                timeout=10,
            )
            if fallback_resp.status_code == 200:
                return True
            logger.warning(
                "Telegram API error %s after fallback: %s",
                fallback_resp.status_code,
                fallback_resp.text[:200],
            )
            return False

        logger.warning("Telegram API error %s: %s", resp.status_code, resp.text[:200])
        return False
    except Exception as exc:
        logger.warning("Telegram send failed: %s", type(exc).__name__)
        return False


def notify_kill_switch(reason: str, details: str = ""):
    """Alert: kill-switch activated."""
    msg = f"{E_STOP} <b>{account()} · Operativa detenida</b>\n{escape(str(reason))}"
    if details:
        msg += f"\n{escape(str(details))}"
    send_telegram(msg)


def notify_trade_opened(
    symbol: str,
    side: str,
    qty: float,
    price: float,
    sl: float | None = None,
    tp: float | None = None,
    leverage: float = 0,
    notional: float = 0,
    equity: float = 0,
    risk_pct: float = 0,
    score: float = 0,
    strategy_name: str = "",
    active_modules: list[str] | None = None,
    entry_reason: str = "",
):
    """Alert: new trade opened."""
    env_label, asset = _runtime_context()
    asset = escape(asset)
    direction = "↗ LONG" if side == "buy" else "↘ SHORT"
    lines = [
        f"{badge(env_label)} · Apertura",
        f"<b>{escape(symbol)}  {direction}</b>",
        "",
        f"📍 Entrada  <code>{_price(price)}</code>",
    ]
    for icon, name, level in (("🎯", "Objetivo", tp), ("🛡", "Stop", sl)):
        if level is not None:
            distance = f"  ·  {abs(level-price)/price:.2%}" if price else ""
            lines.append(f"{icon} {name}  <code>{_price(level)}</code>{distance}")
    size = f"Cantidad {qty}"
    if leverage:
        size += f"  ·  {leverage:.0f}×"
    lines.extend(["", size])
    if notional:
        lines.append(f"Nominal <b>{notional:.2f} {asset}</b>")
    if equity:
        lines.append(f"Patrimonio {equity:.2f} {asset}")
    if risk_pct:
        lines.append(f"Riesgo <b>{risk_pct:.2%}</b>")
    lines.extend(["", "🧭 " + _strategy_block(strategy_name, active_modules)])
    if score:
        lines.append(f"Puntaje {score:.2f}")
    if str(entry_reason or "").strip():
        lines.append(f"<b>Motivo</b> {escape(str(entry_reason).strip()[:450])}")
    send_telegram("\n".join(lines))


def notify_trade_closed(
    symbol: str,
    reason: str,
    pnl_pct: float | None,
    pnl_abs: float | None = 0,
    entry_price: float = 0,
    exit_price: float | None = 0,
    qty: float = 0,
    equity_before: float = 0,
    duration_min: float = 0,
    side: str = "",
    leverage: float = 0,
    strategy_name: str = "",
    active_modules: list[str] | None = None,
    accounting_pending: bool = False,
    accounting_execution_only: bool = False,
):
    """Alert: trade closed (TP/SL/signal_flip)."""
    env_label, asset = _runtime_context()
    asset = escape(asset)
    header = env_label
    direction = "LONG" if side == "buy" else "SHORT" if side == "sell" else ""
    accounting_pending = accounting_pending or pnl_pct is None or pnl_abs is None
    reason_labels = {
        "tp": "Objetivo alcanzado",
        "fast_timeout": "Fin del plazo rápido",
        "fast_take_profit": "Objetivo de ganancia neta",
        "sl": "Stop loss",
        "signal_flip": "Cambio de señal",
        "trailing_stop": "Stop dinámico",
        "exchange_close": "Cierre en el exchange",
    }
    reason_display = escape(reason_labels.get(reason, reason))

    lines = [f"{badge(header)} · Cierre", f"<b>{escape(symbol)}  {direction}</b>"]
    if accounting_pending:
        lines.append("🟡 <b>Cierre pendiente de conciliación</b>")
    else:
        result = "WIN" if pnl_pct > 0 else "LOSS" if pnl_pct < 0 else "BE"
        pnl_label = "PnL ejecución" if accounting_execution_only else "PnL"
        lines.append(f"{dot(pnl_pct)} <b>{pnl_label}:</b> {pnl_pct:+.2%}  [{result}]")
        if pnl_abs:
            lines.append(f"<b>{pnl_abs:+.4f} {asset}</b>")
        if accounting_execution_only:
            lines.append("<i>comisiones incluidas; funding excluido</i>")
    lines.extend([reason_display, ""])
    if entry_price:
        prices = f"📍 Entrada <code>{_price(entry_price)}</code>"
        if not accounting_pending and exit_price:
            prices += f" → <code>{_price(exit_price)}</code>"
        lines.append(prices)
    if qty:
        lines.append(f"Cantidad {qty}" + (f"  ·  {leverage:.0f}×" if leverage else ""))
    if duration_min > 0:
        elapsed = f"{round(duration_min*60)} s" if duration_min < 1 else f"{int(duration_min)}m"
        if duration_min >= 60:
            elapsed = f"{int(duration_min//60)}h {int(duration_min%60)}m"
        lines.append(f"⏱ Duración {elapsed}")
    if equity_before and not accounting_pending and not accounting_execution_only:
        lines.append(f"Patrimonio {equity_before:.2f} → {equity_before+pnl_abs:.2f} {asset}"
                     f" ({pnl_abs/equity_before:+.2%})")
    lines.extend(["", "🧭 " + _strategy_block(strategy_name, active_modules)])
    send_telegram("\n".join(lines))


def notify_risk_event(kind: str, severity: str, details: str = ""):
    """Alert: risk event detected."""
    severity_icon = E_RED if severity.lower() == "critical" else E_WARN
    msg = f"{severity_icon} <b>{account()} · Riesgo · {escape(severity)}</b>\n{escape(kind)}"
    if details:
        msg += f"\n{escape(str(details))}"
    send_telegram(msg)


def notify_error(context: str, error: str = ""):
    """Alert: system error."""
    msg = f"{E_ERROR} <b>{account()} · ERROR</b>\n{escape(str(context))}"
    if error:
        msg += f"\n<b>Error:</b> {escape(str(error[:500]))}"
    send_telegram(msg)
