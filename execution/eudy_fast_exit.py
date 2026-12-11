"""Eudy's live, position-scoped profit and time exits."""
from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal
import logging
import math
from threading import local

from django.conf import settings
from django.db import connection
from django.utils import timezone

from core.exchange_runtime import get_runtime_exchange_context
from execution.models import EudyFastExit, OperationReport, Order

logger = logging.getLogger(__name__)
NAMESPACE = "bingx:live:live:eudy"
HOLD = timedelta(minutes=10)
QUOTE_AGE_MS = 2000
_local = local()


def enabled(alias, service):
    return (getattr(settings, "EUDY_FAST_EXIT_ENABLED", False)
            and settings.TRADING_ENABLED and settings.MODE == "live"
            and alias == "eudy" and service == "bingx"
            and get_runtime_exchange_context().get("risk_namespace") == NAMESPACE)


@contextmanager
def instrument_lock(instrument_id):
    """A PostgreSQL session lock is released automatically if a process dies."""
    with connection.cursor() as cursor:
        key = [1163215945, instrument_id]
        cursor.execute("SELECT pg_try_advisory_lock(%s, %s)", key)
        acquired = cursor.fetchone()[0]
        try:
            yield acquired
        finally:
            if acquired:
                cursor.execute("SELECT pg_advisory_unlock(%s, %s)", key)


def enroll(order, response, contract_size):
    # Initial fills reference their own root (older fills leave the parent empty).
    # A scale-in has its own correlation ID and points to a different root.
    is_scale_in = bool(order.parent_correlation_id) and order.parent_correlation_id != order.correlation_id
    if not order.exchange_order_id or order.reduce_only or is_scale_in:
        return
    price = response.get("average") or response.get("price") or order.price
    EudyFastExit.objects.get_or_create(entry=order, defaults={
        "entry_price": price, "contract_size": contract_size,
        "started_at": order.closed_at,
    })


def active():
    return EudyFastExit.objects.filter(finished_at__isnull=True).select_related("entry__instrument")


def pending(instrument_id):
    return active().filter(entry__instrument_id=instrument_id).exclude(reason="").exists()


def book_value(book, side, qty, now_ms):
    """Sum executable price times contracts across fresh depth for the full quantity."""
    if not book or not book.get("timestamp") or not 0 <= now_ms-book["timestamp"] <= QUOTE_AGE_MS:
        return None
    bids, asks = book.get("bids"), book.get("asks")
    if not bids or not asks or not 0 < bids[0][0] <= asks[0][0] or not qty.is_finite() or qty <= 0:
        return None
    remaining, total = qty, Decimal(0)
    for raw_price, raw_amount, *_ in (bids if side == "buy" else asks):
        price, amount = Decimal(str(raw_price)), Decimal(str(raw_amount))
        if not (price.is_finite() and amount.is_finite() and price > 0 and amount >= 0):
            return None
        used = min(amount, remaining)
        total += price * used
        remaining -= used
        if remaining == 0:
            return total
    return None


def exit_reason(watch, book, now):
    if now >= watch.started_at + HOLD:
        return "fast_timeout"
    entry = watch.entry
    qty, price = Decimal(str(entry.qty)), Decimal(str(watch.entry_price))
    size = Decimal(str(watch.contract_size))
    executable = book_value(book, entry.side, qty, now.timestamp()*1000)
    if executable is None or price <= 0 or size <= 0:
        return ""
    entry_value, exit_value = price * qty * size, executable * size
    taker = max(Decimal("0.0005"), Decimal(str(settings.ORDER_FEE_FALLBACK_TAKER_PCT)))
    paid = Decimal(str(entry.fee_usdt))
    opening_fee = paid if paid > 0 else entry_value * taker
    gross = exit_value - entry_value if entry.side == "buy" else entry_value - exit_value
    net_usdt = gross - opening_fee - exit_value * taker
    return "fast_take_profit" if net_usdt > 0 else ""


def finish(watch):
    watch.finished_at = timezone.now()
    watch.save(update_fields=["finished_at"])


def reconcile_external_close(watch, adapter):
    """A stop can fill before the minute worker has ever seen the position."""
    from execution import tasks
    entry = watch.entry
    report = tasks._log_operation(entry.instrument, entry.side, float(entry.qty), float(watch.entry_price),
        float(watch.entry_price), "exchange_close", str(tasks._origin_signal_id_from_correlation(entry.correlation_id) or ""),
        entry.correlation_id, float(entry.leverage), opened_at=entry.opened_at,
        contract_size=float(watch.contract_size), adapter=adapter, exchange_closed=True)
    if report is not None:
        finish(watch)
        if getattr(report, "accounting_transitioned", False):
            tasks._notify_accounted_close(report, entry.instrument.symbol, report.reason, None, side=entry.side)


def adapter_for_thread():
    from adapters import get_default_adapter
    from adapters.credentials import get_default_adapter_signature
    signature = get_default_adapter_signature()
    if getattr(_local, "signature", None) != signature:
        _local.adapter = get_default_adapter()
        _local.signature = signature
    return _local.adapter


def check_exit(watch_id, book):
    """Check a single lifecycle again under the same mutex as both worker paths."""
    from execution import tasks
    watch = active().filter(pk=watch_id).first()
    if not watch or not enabled("eudy", "bingx"):
        return
    entry = watch.entry
    with instrument_lock(entry.instrument_id) as acquired:
        if not acquired:
            return
        watch = active().filter(pk=watch_id).first()
        if not watch:
            return
        entry = watch.entry
        if OperationReport.objects.filter(instrument_id=entry.instrument_id, correlation_id=entry.correlation_id,
                                         opened_at__range=(entry.opened_at-timedelta(seconds=120),
                                                           entry.opened_at+timedelta(seconds=120))).exists():
            finish(watch)
            return
        # Never let a stale watch claim a later entry on the same instrument.
        if Order.objects.filter(instrument_id=entry.instrument_id, reduce_only=False,
                                status="filled", pk__gt=entry.pk).exists():
            finish(watch)
            return
        reason = watch.reason or exit_reason(watch, book, timezone.now())
        if not reason:
            return
        adapter = adapter_for_thread()
        symbol = entry.instrument.symbol
        positions = adapter.fetch_positions([symbol])
        if not isinstance(positions, list):
            return
        qty, price, opened = tasks._current_position(adapter, symbol, positions=positions)
        if not qty:
            if timezone.now() > watch.started_at + timedelta(seconds=20):
                reconcile_external_close(watch, adapter)
            return
        if ((qty > 0) != (entry.side == "buy") or price <= 0
                or (opened and abs((opened-entry.opened_at).total_seconds()) > 120)):
            logger.warning("Fast exit deferred: position identity mismatch for %s", symbol)
            return
        if not math.isclose(price, float(watch.entry_price), rel_tol=1e-7):
            # The first acknowledgement may precede the exchange's final average.
            actual = adapter.client.fetch_order(entry.exchange_order_id, adapter._map_symbol(symbol))
            if (str(actual.get("id")) != entry.exchange_order_id or str(actual.get("side")) != entry.side
                    or not math.isclose(float(actual.get("average") or 0), price, rel_tol=1e-7)):
                logger.warning("Fast exit deferred: unverified average fill for %s", symbol)
                return
            watch.entry_price = price
            watch.save(update_fields=["entry_price"])
        if not watch.reason:
            # Network checks can age the WS observation. Use a fresh executable snapshot.
            if reason == "fast_take_profit":
                snapshot = adapter.client.fetch_order_book(adapter._map_symbol(symbol), 5)
                reason = exit_reason(watch, snapshot, timezone.now())
                if not reason:
                    return
            watch.reason = reason
            watch.save(update_fields=["reason"])
        context = dict(inst=entry.instrument, signal_id=str(tasks._origin_signal_id_from_correlation(entry.correlation_id) or ""),
                       correlation_id=entry.correlation_id, equity_before=None, leverage=float(entry.leverage),
                       accounting_opened_at=entry.opened_at, exit_reason=reason)
        done, fee = tasks._close_eudy_crossed_stop(adapter, symbol, entry.side, price, price,
            entry.opened_at, float(watch.contract_size), context)
        if not done:
            return
        response = context["order_response"]
        closed_price = float(response.get("average") or response.get("price") or price)
        report = tasks._log_operation(entry.instrument, entry.side, context["close_qty"], price, closed_price,
            reason, context["signal_id"], entry.correlation_id, float(entry.leverage),
            fee_usdt=fee, opened_at=entry.opened_at, contract_size=float(watch.contract_size),
            adapter=adapter, close_response=response, close_record=context["close_record"])
        tasks._mark_position_closed(entry.instrument)
        finish(watch)
        tasks._notify_accounted_close(report, symbol, reason,
            float(report.pnl_pct) if report.pnl_pct is not None else None,
            pnl_abs=float(report.pnl_abs) if report.pnl_abs is not None else None, entry_price=price,
            exit_price=closed_price, qty=context["close_qty"], side=entry.side, leverage=float(entry.leverage),
            duration_min=(timezone.now()-watch.started_at).total_seconds()/60)
        logger.info("Fast exit completed: %s reason=%s entry=%s", symbol, reason, entry.pk)
