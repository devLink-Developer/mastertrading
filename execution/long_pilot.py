"""Bounded, account-specific execution of the six LONG comparisons."""
import math
from datetime import datetime, timedelta, timezone

from django.conf import settings
from django.utils import timezone as clock

from marketdata.models import Candle
from rejected_simulator.long_rules import STEP, rules
from signals.models import StrategyConfig
from signals.runtime_overrides import get_runtime_override
from signals.sessions import get_current_session
from .models import Order, Position

KEY = "ENTRY_QUALITY_LONG_PILOT_UNTIL"
NY_KEY = "ENTRY_QUALITY_NY_SHORT_UNTIL"


def active(alias, strategy, session, signal_session, signal_ts):
    if (alias != "rortigoza" or strategy != "alloc_long" or session != signal_session
            or session not in ("asia", "london", "ny") or signal_ts is None):
        return False
    until = get_runtime_override(KEY, None)
    now = clock.now()
    return (type(until) is int and signal_ts <= now and now.timestamp() < until
            and get_current_session(signal_ts) == session == get_current_session(now))


def markets(symbol, ts):
    boundary = datetime.fromtimestamp(ts // STEP * STEP, timezone.utc)
    quotes = {}
    for pair in {symbol, "BTCUSDT"}:
        data = Candle.objects.filter(
            instrument__symbol=pair, timeframe="15m",
            ts__gte=boundary-timedelta(hours=6), ts__lt=boundary,
        ).values_list("ts", "open", "high", "low", "close")
        bars = {}
        for t, *values in data:
            o,h,l,c = map(float, values)
            if not (0 < l <= min(o,c) <= max(o,c) <= h and math.isfinite(h)):
                return {}
            bars[int(t.timestamp())] = (o,h,l,c)
        quotes[pair] = bars
    return quotes


def match(symbol, session, modules, score, signal_ts):
    if not math.isfinite(score) or score <= 0:
        return []
    row = dict(symbol=symbol, session=session, modules=modules, score=score,
               ts=int(signal_ts.timestamp()))
    try:
        # Baseline trend signals need no market context.
        return rules(row, {})
    except KeyError:
        if session != "asia" and settings.ALLOCATOR_LONG_SCORE_PENALTY != .70:
            return []
    try:
        return rules(row, markets(symbol, row["ts"]))
    except (KeyError, ValueError, ArithmeticError):
        return []


def order_allowed(session, equity, notional, price, stop):
    """Called inside atomic(). Lock the same NY row as SHORT before counting attempts."""
    if not (0 < notional <= equity * .25 and 0 < stop < price
            and notional * (price-stop)/price <= equity * .003):
        return False
    locked = StrategyConfig.objects.select_for_update().filter(version="runtime_cfg_v1")
    if session == "ny" and not locked.filter(name=NY_KEY).first():
        return False
    cfg = locked.filter(name=KEY, enabled=True).first()
    until = cfg.params_json.get("value") if cfg else None
    now = clock.now()
    if (type(until) is not int or now.timestamp() >= until
            or session != get_current_session(now) or session not in ("asia","london","ny")):
        return False
    start = now.replace(hour=23, minute=0, second=0, microsecond=0)
    if start > now:
        start -= timedelta(days=1)
    entries = Order.objects.filter(reduce_only=False)
    if entries.filter(side="buy", created_at__gte=start).exists():
        return False
    if session == "ny" and entries.filter(
        created_at__gte=now.replace(hour=14, minute=0, second=0, microsecond=0)
    ).exists():
        return False
    return not Position.objects.filter(is_open=True).exists()
