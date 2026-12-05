"""Verify BingX triggered orders and their settlement fees for Eudy."""
from dataclasses import replace
from datetime import datetime
from decimal import Decimal, InvalidOperation
import logging

from execution.close_evidence import CloseEvidence, _position_side, _reduce_only, _symbol, resolve_close_evidence

logger = logging.getLogger(__name__)


def terminal_partial_response(response):
    """Build evidence for the executed leg only; retain the exchange's canceled remainder."""
    if not isinstance(response, dict):
        return None
    raw = response.get("info") or {}
    if (str(raw.get("status", "")).upper() not in {"CANCELLED", "CANCELED", "EXPIRED"}
            or str(response.get("status", "")).lower() not in {"canceled", "cancelled", "expired"}
            or not response.get("id") or str(raw.get("orderId", "")) != str(response["id"])):
        return None
    try:
        qty = Decimal(str(raw["executedQty"]))
        original = Decimal(str(raw["origQty"]))
        price = Decimal(str(raw["avgPrice"]))
        if not (qty.is_finite() and original.is_finite() and price.is_finite()
                and 0 < qty < original and price > 0):
            return None
    except (KeyError, ValueError, TypeError, InvalidOperation):
        return None
    # For this leg, 'closed' means all of the recorded executed quantity is
    # final. The original raw order status and requested size remain auditable.
    return qty, dict(response, status="closed", remaining=0, executed_leg_only=True)


def with_settled_fee(adapter, symbol, evidence, *, opening):
    """Use the ledger's precision only when a single fill and fee identify this leg."""
    if not (evidence.is_full_close and evidence.fee_known and evidence.filled_timestamp_ms):
        return evidence
    client = adapter.client
    market = _symbol(symbol)
    venue_symbol = market.removesuffix("USDT") + "-USDT"
    stamp = evidence.filled_timestamp_ms
    second = stamp // 1000 * 1000
    try:
        trades = client.swapV2PrivateGetTradeAllFillOrders({
            "symbol": venue_symbol, "startTs": second - 1000, "endTs": second + 999,
        })["data"]["fill_orders"]
        # Ledger tradeId is not the orderId. Avoid attributing fees by time when fills overlap.
        if len(trades) != 1 or str(trades[0]["orderId"]) != evidence.order_id:
            return evidence
        fill = trades[0]
        if (fill.get("symbol") != venue_symbol or fill.get("currency") != evidence.fee_currency
                or Decimal(str(fill["price"])) != evidence.average_price
                or Decimal(str(fill["commission"])) != -evidence.fee
                or int(datetime.fromisoformat(fill["filledTm"].replace("Z", "+00:00")).timestamp()) != second // 1000):
            return evidence
        ledger = client.swapV2PrivateGetUserIncome({
            "symbol": venue_symbol, "incomeType": "TRADING_FEE",
            "startTime": second - 60_000, "endTime": second + 60_000, "limit": 100,
        })["data"]
        if not isinstance(ledger, list) or len(ledger) >= 100:
            return evidence
        ledger = [row for row in ledger if int(row["time"]) // 1000 == second // 1000]
        if len(ledger) != 1:
            return evidence
        row = ledger[0]
        if (row.get("asset") != evidence.fee_currency or row.get("symbol") != venue_symbol
                or row.get("incomeType") != "TRADING_FEE" or not row.get("tranId")
                or int(row["time"]) // 1000 != second // 1000
                or row.get("info") != ("Position opening fee" if opening else "Position closing fee")):
            return evidence
        fee = -Decimal(str(row["income"]))
        # Order/volume endpoints deliver six decimal places; the ledger delivers eight.
        if not fee.is_finite() or abs(fee - evidence.fee) >= Decimal("0.000001"):
            return evidence
        return replace(evidence, fee=fee, source=evidence.source + ":fee_ledger",
                       reason="verified_fill", fee_transaction_id=str(row["tranId"]))
    except (KeyError, TypeError, ValueError, InvalidOperation, AttributeError):
        return evidence
    except Exception as exc:
        logger.info("BingX fee ledger unavailable for %s (%s)", symbol, type(exc).__name__)
        return evidence


def verified_stop_fill(adapter, symbol, context, stop_id, *, position_bound=False):
    """BingX can issue a different child ID when a protective trigger executes."""
    try:
        order = adapter.client.fetch_order(str(stop_id), adapter._map_symbol(symbol))
        raw = order["info"]
        child_id = str(raw["orderId"])
        if not order.get("id") or str(order["id"]) != child_id:
            return None
        if child_id != str(stop_id) and str(raw.get("triggerOrderId") or "") != str(stop_id):
            return None
        side = "sell" if context["side"] == "buy" else "buy"
        pos_side = "long" if context["side"] == "buy" else "short"
        hedge_close = position_bound and _position_side(order) == pos_side and str(raw.get("side", "")).lower() == side
        if (raw.get("type") not in {"STOP", "STOP_MARKET", "TRIGGER_MARKET", "STOP_LOSS", "STOP_LOSS_MARKET"}
                or not (_reduce_only(order) or hedge_close) or _position_side(order) not in {pos_side, "both"}
                or _symbol(order.get("symbol")) != _symbol(symbol) or order.get("side") != side):
            return None
        fill = resolve_close_evidence(adapter, symbol, context["requested_qty"], order_id=child_id,
            order_response=order, close_side=side, position_side=pos_side, account_asset=context["exchange_fee_asset"],
            contract_size=context["contract_size"])
        if not (fill.is_full_close and fill.filled_timestamp_ms):
            return None
        stamp = fill.filled_timestamp_ms / 1000
        opened = datetime.fromisoformat(context["opened_at"]).timestamp()
        closed = datetime.fromisoformat(context["closed_at"]).timestamp()
        if stamp < int(opened) or stamp > closed + 120 or (not position_bound and stamp < closed - 120):
            return None
        return replace(fill, source="bingx_protective_order", protective_order_id=str(stop_id))
    except (AttributeError, KeyError, ValueError, TypeError):
        return None
    except Exception as exc:
        logger.info("BingX protective order lookup unavailable for %s (%s)", symbol, type(exc).__name__)
        return None
