"""Position-scoped protective stop management for the Eudy BingX account."""
import hashlib
import logging
import math

from execution import eudy_stop_evidence as evidence
from execution.close_evidence import _raw_order

logger = logging.getLogger(__name__)


def _number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _symbol(value):
    return str(value or "").upper().split(":")[0].replace("/", "").replace("-", "")


def _id(order):
    return str(order.get("id") or order.get("orderId") or _raw_order(order).get("orderId") or "")


def _classify(order, symbol, side, known):
    """Return (id, trigger, remaining) for same-leg protective market stops."""
    info = _raw_order(order)
    if _symbol(order.get("symbol") or info.get("symbol")) != _symbol(symbol):
        return None
    if str(order.get("side") or info.get("side") or "").lower() != ("sell" if side == "buy" else "buy"):
        return None
    if str(order.get("status") or info.get("status") or "").lower() in {
        "canceled", "cancelled", "filled", "closed", "expired", "rejected"
    }:
        return None
    leg = str(info.get("positionSide") or order.get("positionSide") or "").upper()
    expected_leg = "LONG" if side == "buy" else "SHORT"
    if leg not in ("", "BOTH", expected_leg):
        return None
    reduce = any(str(v).lower() in {"true", "1"} for v in (order.get("reduceOnly"), info.get("reduceOnly"), info.get("closePosition")))
    if not reduce and not (leg == expected_leg and _id(order) in known):
        return None
    kind = str(info.get("type") or order.get("type") or "").upper().replace("-", "_")
    if "TAKE" in kind or _number(order.get("takeProfitPrice")):
        return None
    expected_direction = "down" if side == "buy" else "up"
    direction = str(info.get("stop") or order.get("stop") or "").lower()
    if direction and direction != expected_direction:
        return None
    stop_id = _id(order)
    explicit = kind == "STOP_MARKET" or (kind == "MARKET" and _number(order.get("stopLossPrice")))
    generic = kind in ("MARKET", "TRIGGER_MARKET") and (direction == expected_direction or stop_id in known)
    trigger = _number(order.get("stopLossPrice") or order.get("triggerPrice") or order.get("stopPrice") or info.get("stopPrice"))
    if not (stop_id and trigger and (explicit or generic)):
        return None
    remaining = order.get("remaining")
    qty = _number(remaining) if remaining is not None else max(
        0.0, _number(order.get("amount") or info.get("origQty") or info.get("quantity")) - _number(order.get("filled") or info.get("executedQty"))
    )
    return stop_id, trigger, qty


def _rows(adapter, symbol, side, known):
    orders = adapter.fetch_open_stop_orders(symbol)
    if not isinstance(orders, list):
        raise ValueError("missing open-order snapshot")
    return [row for order in orders if (row := _classify(order, symbol, side, known))]


def client_id(*parts):
    fingerprint = "|".join(str(part) for part in parts)
    return "eu" + hashlib.sha256(fingerprint.encode()).hexdigest()[:32]


def find_submitted_order(adapter, symbol, client_order_id):
    """Recover an ambiguous acknowledgement by exact client ID only."""
    mapped = adapter._map_symbol(symbol)
    for fetch in (adapter.client.fetch_open_orders, adapter.client.fetch_canceled_and_closed_orders):
        orders = fetch(mapped, limit=100)
        if not isinstance(orders, list):
            raise ValueError("missing order lookup snapshot")
        for order in orders:
            info = _raw_order(order)
            if (order.get("clientOrderId") or info.get("clientOrderID")) == client_order_id:
                return order
    return None


def residual(adapter, symbol, side, entry_price, opened_at):
    """Return fresh same-leg contracts. A failed fetch raises instead of implying flat."""
    positions = adapter.fetch_positions([symbol])
    if not isinstance(positions, list):
        raise ValueError("missing position snapshot")
    expected_leg = "long" if side == "buy" else "short"
    for position in positions:
        if _symbol(position.get("symbol")) != _symbol(symbol) or position.get("side") != expected_leg:
            continue
        current_entry = _number(position.get("entryPrice") or position.get("averagePrice"))
        if not current_entry or not math.isclose(current_entry, entry_price, rel_tol=1e-7):
            raise ValueError("position entry changed during stop reconciliation")
        current_open_ms = _number(position.get("openingTimestamp"))
        if opened_at and current_open_ms and abs(opened_at.timestamp() * 1000 - current_open_ms) > 120_000:
            raise ValueError("position lifetime changed during stop reconciliation")
        contracts = position.get("contracts")
        if contracts is None:
            contracts = position.get("size")
        if contracts is None or not math.isfinite(float(contracts)):
            raise ValueError("position quantity unavailable")
        return abs(float(contracts))
    return 0.0


def protect(adapter, symbol, side, qty, entry_price, opened_at, proposed, last, *,
            correlation_id="", entry_order=None, min_move=0.0):
    """Return a crossed target for the caller's normal accounted exit."""
    try:
        return _protect(adapter, symbol, side, qty, entry_price, opened_at, proposed, last,
                        correlation_id=correlation_id, entry_order=entry_order, min_move=min_move)
    except Exception as exc:
        logger.warning("Eudy stop refresh deferred for %s (%s)", symbol, type(exc).__name__)
        return None


def _protect(adapter, symbol, side, qty, entry_price, opened_at, proposed, last, *,
             correlation_id, entry_order, min_move):
    identity = (symbol, side, opened_at, entry_price)
    scoped = {"correlation_id": correlation_id}
    preferred = max if side == "buy" else min
    recorded_ids = evidence.confirmed_stop_ids(*identity, **scoped)
    known = set(recorded_ids)
    historical = _number(evidence.confirmed_stop_price(*identity, **scoped))
    rows = _rows(adapter, symbol, side, known)

    def remember(row):
        stop_id, trigger, _ = row
        if evidence.record_stop(*identity, stop_id, trigger, entry_order=entry_order, **scoped) is False:
            raise ValueError("unable to bind protective order to the original entry")
        if stop_id not in known:
            logger.info("Eudy protective stop confirmed %s side=%s trigger=%s id=%s", symbol, side, trigger, stop_id)
            known.add(stop_id)

    for row in rows:
        if row[0] not in known:
            remember(row)
    prices = [price for _, price, _ in rows]
    if historical:
        prices.append(historical)
    target = _number(adapter.client.price_to_precision(adapter._map_symbol(symbol), proposed))
    if not target:
        return None
    if prices:
        best = preferred(prices)
        if abs(target - best) <= best * min_move:
            target = best
        target = preferred(target, best)
    if last and ((side == "buy" and last <= target) or (side == "sell" and last >= target)):
        return target
    qty = abs(qty)
    if len(rows) == 1 and rows[0][1] == target and math.isclose(rows[0][2], qty, rel_tol=1e-9):
        return None
    qty = residual(adapter, symbol, side, entry_price, opened_at)
    if not qty and entry_order is not None and not prices:
        # A newly filled entry can precede the position endpoint's snapshot.
        response = entry_order.raw_response or {}
        qty = _number(response.get("filled"))
    if not qty:
        return None
    keep = next((row for row in rows if row[1] == target and math.isclose(row[2], qty, rel_tol=1e-9)), None)
    if not keep:
        if recorded_ids and recorded_ids[0] not in {row[0] for row in rows}:
            # A delayed open-order snapshot may omit an already accepted replacement.
            latest = recorded_ids[0]
            previous = adapter.client.fetch_order(latest, adapter._map_symbol(symbol))
            if _id(previous) != latest or str(previous.get("status") or "").lower() not in {
                "closed", "filled", "expired", "rejected", "cancelled", "canceled"
            }:
                return None
        params = {
            "stopLossPrice": target, "reduceOnly": True,
            "clientOrderId": client_id(correlation_id or opened_at, symbol, side, target, qty,
                                       recorded_ids[0] if recorded_ids and not rows else "",
                                       ",".join(sorted(row[0] for row in rows))),
        }
        try:
            response = adapter.create_order(symbol, "sell" if side == "buy" else "buy", "market", qty, params=params)
            stop_id = _id(response)
            if stop_id and str(response.get("status") or "").lower() not in {"canceled", "rejected", "expired"}:
                remember((stop_id, target, qty))
                known.add(stop_id)
        except Exception as exc:
            logger.warning("Uncertain Eudy stop placement for %s (%s); refreshing orders", symbol, type(exc).__name__)
        rows = _rows(adapter, symbol, side, known)
        for row in rows:
            remember(row)
        keep = next((row for row in rows if row[1] == target and math.isclose(row[2], qty, rel_tol=1e-9)), None)
    if not keep:
        # A trigger can fill between create and the open-orders read, even when create timed out.
        recovered = find_submitted_order(adapter, symbol, params["clientOrderId"])
        if recovered is not None and _id(recovered):
            state = str(recovered.get("status") or "").lower()
            if state not in {"canceled", "expired", "rejected"}:
                remember((_id(recovered), target, qty))
    if keep:
        for stop_id, price, _ in rows:
            if stop_id != keep[0] and preferred(target, price) == target:
                try:
                    adapter.cancel_order(stop_id, symbol)
                except Exception:
                    # The cancel may have succeeded. Re-read once and leave subsequent changes to a fresh cycle.
                    _rows(adapter, symbol, side, known)
                    raise
    return None
