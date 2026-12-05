"""Position-scoped protective order acknowledgements in the Eudy entry record."""
from datetime import timedelta
from decimal import Decimal

from django.db import transaction
from django.utils.dateparse import parse_datetime

from core.exchange_runtime import get_runtime_exchange_context
from execution.models import Order


def is_eudy_bingx(runtime):
    return runtime.get("service") == "bingx" and str(runtime.get("account_alias", "")).lower() == "eudy"


def _entry(symbol, side, opened_at, correlation_id, entry_order=None, *, lock=False):
    rows = Order.objects.filter(instrument__symbol=symbol, side=side, reduce_only=False,
                                status=Order.OrderStatus.FILLED)
    if lock:
        rows = rows.select_for_update()
    if entry_order is not None:
        correlation_id = entry_order.parent_correlation_id or entry_order.correlation_id
        if not entry_order.parent_correlation_id:
            rows = rows.filter(pk=entry_order.pk)
        else:
            opened_at = None  # scale-in belongs to the original root
    if correlation_id:
        rows = rows.filter(correlation_id=correlation_id)
    if isinstance(opened_at, str):
        opened_at = parse_datetime(opened_at)
    if opened_at:
        rows = rows.filter(opened_at__range=(opened_at - timedelta(seconds=120),
                                            opened_at + timedelta(seconds=120)))
    elif not correlation_id:
        return None
    matches = list(rows[:2])
    return matches[0] if len(matches) == 1 else None


def _state(entry, runtime):
    return ((entry.raw_response or {}).get("eudy_protection") or {}).get(runtime["risk_namespace"], {}) if entry else {}


def record_stop(symbol, side, opened_at, entry_price, stop_id, trigger_price, *, entry_order=None, correlation_id=None):
    runtime = get_runtime_exchange_context()
    if not is_eudy_bingx(runtime) or not stop_id:
        return False
    price = Decimal(str(trigger_price))
    if not price.is_finite() or price <= 0:
        return False
    with transaction.atomic():
        entry = _entry(symbol, side, opened_at, correlation_id, entry_order, lock=True)
        if entry is None:
            return False
        raw = dict(entry.raw_response or {})
        accounts = dict(raw.get("eudy_protection") or {})
        state = dict(accounts.get(runtime["risk_namespace"]) or {})
        stops = dict(state.get("orders") or {})
        ident = str(stop_id)
        if ident in stops:
            return Decimal(stops[ident]) == price
        stops[ident] = str(price)
        best = Decimal(state.get("best", str(price)))
        state.update(orders=stops, best=str(max(price, best) if side == "buy" else min(price, best)),
                     latest=ident)
        accounts[runtime["risk_namespace"]] = state
        raw["eudy_protection"] = accounts
        entry.raw_response = raw
        entry.save(update_fields=["raw_response", "updated_at"])
        return True


def _read(symbol, side, opened_at, correlation_id):
    runtime = get_runtime_exchange_context()
    if not is_eudy_bingx(runtime):
        return {}
    return _state(_entry(symbol, side, opened_at, correlation_id), runtime)


def confirmed_stop_price(symbol, side, opened_at, entry_price, *, correlation_id=None):
    price = _read(symbol, side, opened_at, correlation_id).get("best")
    return float(price) if price else None


def confirmed_stop_ids(symbol, side, opened_at, entry_price, *, correlation_id=None):
    state = _read(symbol, side, opened_at, correlation_id)
    orders = state.get("orders") or {}
    # PostgreSQL JSONB key order is not insertion order. Always query the latest first.
    latest = state.get("latest")
    return tuple(([latest] if latest in orders else []) + [i for i in reversed(sorted(orders)) if i != latest])


def record_market_exit_id(symbol, side, opened_at, entry_price, order_id, *, correlation_id=None):
    runtime = get_runtime_exchange_context()
    if not is_eudy_bingx(runtime) or not order_id:
        return False
    with transaction.atomic():
        entry = _entry(symbol, side, opened_at, correlation_id, lock=True)
        if entry is None:
            return False
        raw = dict(entry.raw_response or {})
        accounts = raw.setdefault("eudy_protection", {})
        state = accounts.setdefault(runtime["risk_namespace"], {})
        ids = state.setdefault("market_exits", [])
        if str(order_id) not in ids:
            ids.append(str(order_id))
            entry.raw_response = raw
            entry.save(update_fields=["raw_response", "updated_at"])
        return True


def market_exit_ids(symbol, side, opened_at, correlation_id):
    return tuple(reversed(_read(symbol, side, opened_at, correlation_id).get("market_exits", [])))
