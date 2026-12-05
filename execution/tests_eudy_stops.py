from unittest.mock import Mock, patch

from django.test import SimpleTestCase, override_settings

from execution import eudy_stops
from execution.tasks import _check_trailing_stop, _close_eudy_crossed_stop


def stop(order_id, price, *, side="buy", qty=4, kind="STOP_MARKET", reduce=True, leg="SHORT"):
    return {"id": order_id, "side": side, "symbol": "LINK/USDT:USDT", "amount": qty,
            "triggerPrice": price, "status": "open",
            "info": {"type": kind, "reduceOnly": reduce, "positionSide": leg}}


class EudyProtectTests(SimpleTestCase):
    def setUp(self):
        self.rows = []
        self.orders = []
        self.removed = []
        self.history = {}
        self.qty = 4
        self.side = "sell"
        self.adapter = Mock()
        self.adapter.client.price_to_precision.side_effect = lambda symbol, price: f"{price:.3f}"
        self.adapter.fetch_positions.side_effect = lambda symbols: [{
            "symbol": "LINK/USDT:USDT", "side": "short" if self.side == "sell" else "long",
            "entryPrice": 7.016, "contracts": self.qty,
        }]
        self.adapter.fetch_open_stop_orders.side_effect = lambda symbol: list(self.rows)
        self.adapter.create_order.side_effect = self.place
        self.adapter.cancel_order.side_effect = self.cancel
        self.evidence = self.enterContext(patch.object(eudy_stops, "evidence"))
        self.evidence.confirmed_stop_ids.side_effect = lambda *a, **kw: tuple(reversed(self.history))
        self.evidence.confirmed_stop_price.side_effect = lambda *a, **kw: (
            (min if self.side == "sell" else max)(self.history.values()) if self.history else None)
        self.evidence.record_stop.side_effect = lambda *a, **kw: self.history.update({a[4]: a[5]})

    def place(self, symbol, side, kind, qty, params):
        self.orders.append((qty, params["stopLossPrice"]))
        row = stop(f"new{len(self.orders)}", params["stopLossPrice"], side=side, qty=qty,
                   leg="SHORT" if self.side == "sell" else "LONG")
        self.rows.append(row)
        return row

    def cancel(self, order_id, symbol):
        self.assertTrue(any(row["id"] != order_id for row in self.rows))
        self.removed.append(order_id)
        self.rows[:] = [row for row in self.rows if row["id"] != order_id]

    def run_protect(self, target, last):
        return eudy_stops.protect(self.adapter, "LINKUSDT", self.side, self.qty, 7.016, None,
                                  target, last, correlation_id="origin")

    def test_short_and_mirrored_long_never_widen(self):
        self.rows = [stop("short", 7.008)]
        self.run_protect(7.115, 6.99)
        self.assertEqual(self.history, {"short": 7.008})
        self.assertEqual(self.orders, [])
        self.side = "buy"
        self.history.clear()
        self.rows = [stop("long", 7.024, side="sell", leg="LONG")]
        self.run_protect(6.917, 7.05)
        self.assertEqual(self.history, {"long": 7.024})
        self.assertEqual(self.orders, [])

    def test_reinstall_persisted_level_for_residual_after_restart(self):
        self.history = {"previous": 7.008}
        self.qty = 1.5
        self.adapter.client.fetch_order.return_value = {"id": "previous", "status": "canceled"}
        self.run_protect(7.115, 6.99)
        self.assertEqual(self.orders, [(1.5, 7.008)])
        self.assertIn("new1", self.history)

    def test_keep_only_confirmed_sls_and_leave_tp_and_wrong_leg_alone(self):
        self.rows = [stop("old", 7.115), stop("best", 7.008), stop("tp", 6.5, kind="TAKE_PROFIT_MARKET"),
                     stop("other", 7.005, side="sell", leg="LONG"),
                     stop("entry", 7.003, reduce=False, leg="BOTH")]
        self.run_protect(7.115, 6.99)
        self.assertEqual(self.removed, ["old"])
        self.assertEqual(set(self.history), {"old", "best"})

    def test_timeout_preserves_old_until_replacement_is_visible(self):
        self.rows = [stop("old", 7.115)]
        self.adapter.create_order.side_effect = TimeoutError
        self.run_protect(7.008, 6.99)
        self.assertEqual(self.removed, [])
        self.assertGreaterEqual(self.adapter.fetch_open_stop_orders.call_count, 2)
        def placed_but_timed_out(*args, **kwargs):
            self.place(*args, **kwargs)
            raise TimeoutError
        self.adapter.create_order.side_effect = placed_but_timed_out
        self.run_protect(7.008, 6.99)
        self.assertEqual(self.removed, ["old"])
        self.assertEqual(self.history["new1"], 7.008)

    def test_accepted_id_without_readback_keeps_old_and_records_id(self):
        self.rows = [stop("old", 7.115)]
        self.adapter.create_order.side_effect = lambda *a, **kw: {"id": "accepted"}
        self.run_protect(7.008, 6.99)
        self.assertEqual(self.removed, [])
        self.assertEqual(self.history["accepted"], 7.008)

    def test_unknown_open_orders_never_mutates(self):
        self.adapter.fetch_open_stop_orders.side_effect = TimeoutError
        self.run_protect(7.008, 6.99)
        self.adapter.create_order.assert_not_called()
        self.adapter.cancel_order.assert_not_called()

    def test_crossed_prior_stop_requests_exit_without_cancel_or_widen(self):
        self.history["old"] = 7.008
        self.assertEqual(self.run_protect(7.115, 7.02), 7.008)
        self.assertEqual(self.orders, [])
        self.assertEqual(self.removed, [])

    def test_crossed_flat_does_not_submit_again(self):
        self.qty = 0
        ctx = {"correlation_id": "origin"}
        self.assertEqual(_close_eudy_crossed_stop(
            self.adapter, "LINKUSDT", "sell", 7.016, 7.02, None, 1, ctx), (False, 0.0))
        self.assertTrue(ctx["position_missing"])
        self.adapter.create_order.assert_not_called()

    def test_legacy_generic_requires_durable_identity_or_explicit_direction(self):
        self.rows = [stop("known", 7.008, kind="TRIGGER_MARKET"), stop("unrelated", 6.9, kind="TRIGGER_MARKET")]
        self.history["known"] = 7.008
        self.run_protect(7.115, 6.99)
        self.assertEqual(self.orders, [])
        self.assertEqual(self.removed, [])
        self.assertEqual(self.history, {"known": 7.008})
    def test_open_ack_omitted_next_snapshot_does_not_submit_duplicate(self):
        self.history = {"old": 7.115, "accepted": 7.008}
        self.rows = [stop("old", 7.115)]
        self.adapter.client.fetch_order.return_value = {"id": "accepted", "status": "open"}
        self.run_protect(7.115, 6.99)
        self.assertEqual(self.orders, [])
        self.assertEqual(self.removed, [])

    def test_resizes_at_best_price_and_confirms_before_removing_oversize(self):
        self.qty = 1
        self.rows = [stop("old", 7.008, qty=4)]
        self.run_protect(7.115, 6.99)
        self.assertEqual(self.orders, [(1, 7.008)])
        self.assertEqual(self.removed, ["old"])

    def test_crossed_exit_after_timeout_does_not_repeat_partial_order(self):
        self.adapter.client.fetch_open_orders.return_value = []
        self.adapter.client.fetch_canceled_and_closed_orders.return_value = []
        self.qty = 1.5
        key = eudy_stops.client_id("close", "LINKUSDT", "sell", "origin")
        partial = {"id": "market", "clientOrderId": key, "amount": 1.5, "filled": 1,
                   "status": "open", "symbol": "LINK/USDT:USDT"}
        def time_out(*args, **kwargs):
            self.adapter.client.fetch_open_orders.return_value = [partial]
            self.qty = 0.5
            raise TimeoutError
        self.adapter.create_order.side_effect = time_out
        ctx = {"correlation_id": "origin", "inst": Mock(), "signal_id": "43", "leverage": 2, "equity_before": 10}
        with patch("execution.eudy_stop_evidence.record_market_exit_id", return_value=True) as record, \
                patch("execution.close_accounting.capture_close") as capture:
            for _ in range(2):
                self.assertEqual(_close_eudy_crossed_stop(
                    self.adapter, "LINKUSDT", "sell", 7.016, 7.02, None, 1, ctx), (False, 0.0))
                self.assertTrue(ctx["position_missing"])
            self.assertEqual(record.call_count, 2)
            capture.assert_not_called()
        self.adapter.create_order.assert_called_once()
        self.adapter.cancel_order.assert_not_called()

    @override_settings(TRAILING_STOP_ENABLED=True, BREAKEVEN_STOP_ENABLED=True, BREAKEVEN_WINDOW_MINUTES=0,
                       BREAKEVEN_STOP_AT_R=0.1, TRAILING_STOP_ACTIVATION_R=0.1, TRAILING_ADAPTIVE_ENABLED=False,
                       TRAILING_STOP_LOCK_IN_PCT=0.5, PARTIAL_CLOSE_AT_R=999)
    def test_breakeven_and_trailing_share_confirmed_floor_with_base_reconciliation(self):
        self.rows = [stop("legacy", 7.008)]
        ctx = {"eudy_stops": True, "correlation_id": "origin"}
        with patch("execution.tasks._redis_client", return_value=None):
            closed, _ = _check_trailing_stop(self.adapter, "LINKUSDT", "sell", -4, 7.016, 6.92, .01,
                                             close_context=ctx)
        self.assertFalse(closed)
        best = min(self.history.values())
        self.assertLess(best, 7.008)
        count = len(self.orders)
        self.run_protect(7.115, 6.92)
        self.assertEqual(len(self.orders), count)
        self.assertEqual(self.rows[0]["triggerPrice"], best)

    def test_terminal_partial_confirms_residual_before_second_market_exit(self):
        key = eudy_stops.client_id("close", "LINKUSDT", "sell", "origin")
        prior = {"id": "partial", "clientOrderId": key, "amount": 4, "filled": 1.5, "status": "canceled",
                 "info": {"orderId": "partial", "origQty": 4, "executedQty": 1.5, "avgPrice": 7.02,
                          "status": "CANCELED"}}
        self.adapter.client.fetch_open_orders.return_value = []
        self.adapter.client.fetch_closed_orders.return_value = []
        self.adapter.client.fetch_canceled_and_closed_orders.return_value = [prior]
        self.qty = 2.5
        def close(*args, **kwargs):
            self.assertEqual(args[3], 2.5)
            self.qty = 0
            return {"id": "final", "amount": 2.5, "filled": 2.5, "status": "closed"}
        self.adapter.create_order.side_effect = close
        ctx = {"correlation_id": "origin", "inst": Mock(), "signal_id": "43", "leverage": 2, "equity_before": 10}
        with patch("execution.eudy_stop_evidence.record_market_exit_id", return_value=True), \
                patch("execution.close_accounting.capture_close", return_value=(Mock(), None)) as capture:
            self.assertTrue(_close_eudy_crossed_stop(
                self.adapter, "LINKUSDT", "sell", 7.016, 7.02, None, 1, ctx)[0])
        self.assertEqual([(call.kwargs["qty"], call.kwargs["is_partial"]) for call in capture.call_args_list],
                         [(1.5, True), (2.5, False)])
        self.adapter.create_order.assert_called_once()
