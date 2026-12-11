from contextlib import nullcontext
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone

from core.models import Instrument
from execution import eudy_fast_exit as exits, tasks
from execution.models import Order


def book(price, now):
    return {"timestamp": int(now.timestamp() * 1000),
            "bids": [[price, 2]], "asks": [[price + .01, 2]]}


@override_settings(ORDER_FEE_FALLBACK_TAKER_PCT=.0005)
class NetTargetTests(SimpleTestCase):
    def setUp(self):
        self.now = timezone.now()
        entry = SimpleNamespace(side="buy", fee_usdt=.05, qty=1)
        self.watch = SimpleNamespace(entry=entry, entry_price=100, contract_size=1,
                                     started_at=self.now-timedelta(seconds=3))

    def test_seconds_and_executable_side_in_both_directions(self):
        for bid, expected in [(100.10, ""), (100.11, "fast_take_profit")]:
            self.assertEqual(exits.exit_reason(self.watch, book(bid, self.now), self.now), expected)
        self.watch.entry.side = "sell"
        for ask, expected in [(99.91, ""), (99.90, "fast_take_profit")]:
            quote = book(99.8, self.now)
            quote["asks"] = [[ask, 1]]
            self.assertEqual(exits.exit_reason(self.watch, quote, self.now), expected)

    def test_exact_break_even_across_two_levels(self):
        self.watch.entry.fee_usdt = Decimal("0.04995")
        quote = book(100.2, self.now)
        quote["bids"] = [[100.2, .5], [100, .5]]
        self.assertEqual(exits.exit_reason(self.watch, quote, self.now), "")
        quote["bids"][1][0] = 100.0001
        self.assertEqual(exits.exit_reason(self.watch, quote, self.now), "fast_take_profit")

    def test_missing_entry_fee_estimates_both_legs_and_scales_contracts(self):
        self.watch.entry.fee_usdt = 0
        self.watch.contract_size = Decimal("0.1")
        for bid, expected in [(100.09, ""), (100.11, "fast_take_profit")]:
            self.assertEqual(exits.exit_reason(self.watch, book(bid, self.now), self.now), expected)
        self.watch.entry.fee_usdt = Decimal("0.02")
        self.assertEqual(exits.exit_reason(self.watch, book(100.11, self.now), self.now), "")

    def test_xrp_short_with_recorded_entry_fee(self):
        self.watch.entry.side, self.watch.entry.qty = "sell", 3
        self.watch.entry_price = Decimal("0.7614")
        self.watch.entry.fee_usdt = Decimal("0.0011424")
        quote = book(.7599, self.now)
        for ask, expected in [(.7607, ""), (.7606, "fast_take_profit"), (.7601, "fast_take_profit")]:
            quote["asks"] = [[ask, 3]]
            self.assertEqual(exits.exit_reason(self.watch, quote, self.now), expected)

    def test_depth_staleness_and_deadline_without_quotes(self):
        depth = book(101, self.now)
        depth["bids"] = [[101, .01], [99, .99]]
        self.assertEqual(exits.exit_reason(self.watch, depth, self.now), "")
        depth["bids"] = [[101, .5]]
        self.assertEqual(exits.exit_reason(self.watch, depth, self.now), "")
        self.assertEqual(exits.exit_reason(self.watch, book(101, self.now-timedelta(seconds=3)), self.now), "")
        self.assertEqual(exits.exit_reason(self.watch, None, self.watch.started_at+exits.HOLD), "fast_timeout")

    @override_settings(MODE="live", TRADING_ENABLED=True, EUDY_FAST_EXIT_ENABLED=True)
    def test_namespace(self):
        with patch.object(exits, "get_runtime_exchange_context", return_value={"risk_namespace":exits.NAMESPACE}):
            self.assertTrue(exits.enabled("eudy", "bingx"))
            self.assertFalse(exits.enabled("ricardo", "bingx"))
        with patch.object(exits, "get_runtime_exchange_context", return_value={"risk_namespace":"bingx:demo:live:eudy"}):
            self.assertFalse(exits.enabled("eudy","bingx"))

    def test_minute_worker_defers_to_active_monitor_and_pending_close(self):
        with patch.object(exits, "enabled", return_value=True), patch.object(tasks,"_manage_open_position_locked") as old:
            for acquired, pending in [(False,False),(True,True)]:
                with patch.object(exits,"instrument_lock",return_value=nullcontext(acquired)), patch.object(exits,"pending",return_value=pending):
                    self.assertTrue(tasks._manage_open_position(current_qty=1, account_service="bingx",
                        account_alias="eudy", inst=SimpleNamespace(pk=1))[0])
            old.assert_not_called()


@override_settings(ORDER_FEE_FALLBACK_TAKER_PCT=.0005)
class EntryEnrollmentTests(TestCase):
    def setUp(self):
        self.now = timezone.now()
        self.instrument = Instrument.objects.create(symbol="ADAUSDT")
        self.root = "123-ADAUSDT"

    def entry(self, correlation, parent, **changes):
        fields = dict(instrument=self.instrument, status=Order.OrderStatus.FILLED,
                      side="sell", type="market", qty=17, price=Decimal("0.1242"),
                      fee_usdt=Decimal("0.0010557"), opened_at=self.now-timedelta(seconds=1),
                      closed_at=self.now, exchange_order_id="ack",
                      correlation_id=correlation, parent_correlation_id=parent)
        fields.update(changes)
        return Order.objects.create(**fields)

    def test_initial_short_with_its_own_parent_arms_both_exits_once(self):
        entry = self.entry(self.root, self.root)
        ack = {"average": "0.1241"}
        exits.enroll(entry, ack, 1)
        # A repeated acknowledgement must preserve the first fill time and price.
        entry.closed_at += timedelta(seconds=30)
        exits.enroll(entry, {"average": "0.1242"}, 1)
        watch = exits.active().get(entry=entry)
        self.assertEqual(watch.started_at, self.now)
        self.assertEqual(watch.entry_price, Decimal("0.1241"))
        when = self.now + timedelta(seconds=3)
        quote = {"timestamp": int(when.timestamp()*1000),
                 "bids": [[0.1237, 17]], "asks": [[0.1238, 17]]}
        self.assertEqual(exits.exit_reason(watch, quote, when), "fast_take_profit")
        self.assertEqual(exits.exit_reason(watch, None, self.now+timedelta(seconds=599)), "")
        self.assertEqual(exits.exit_reason(watch, None, self.now+timedelta(seconds=600)), "fast_timeout")

    def test_add_close_and_unacknowledged_entry_are_excluded(self):
        root = self.entry(self.root, "")
        add = self.entry(self.root + ":add1", self.root)
        close = self.entry("close", self.root, reduce_only=True)
        missing_ack = self.entry("pending", "pending", exchange_order_id="")
        for order in (root, add, close, missing_ack):
            exits.enroll(order, {"average": "0.1241"}, 1)
        self.assertEqual(list(exits.active().values_list("entry_id", flat=True)), [root.pk])


@override_settings(ORDER_FEE_FALLBACK_TAKER_PCT=.0005)
class FastExitIntegrationTests(TestCase):
    def setUp(self):
        self.now = timezone.now()
        self.inst = Instrument.objects.create(symbol="LINKUSDT")
        self.order = Order.objects.create(instrument=self.inst, side="buy", type="market", qty=1, price=100,
            notional_usdt=100, status="filled", correlation_id="12-LINK", parent_correlation_id="12-LINK", fee_usdt=Decimal(".05"), opened_at=self.now,
            closed_at=self.now, exchange_order_id="entry")
        exits.enroll(self.order, {"average":100}, 1)
        exits.enroll(self.order, {"average":100}, 1)
        self.watch = exits.active().get()
        self.enterContext(patch.object(exits, "enabled", return_value=True))
        self.enterContext(patch.object(exits, "instrument_lock", return_value=nullcontext(True)))
        self.adapter = self.enterContext(patch.object(exits, "adapter_for_thread")).return_value
        self.adapter.fetch_positions.return_value = [{"symbol":"LINKUSDT","side":"long","contracts":1,"entryPrice":100}]
        self.adapter.client.fetch_order_book.side_effect = lambda *args:book(100.11,timezone.now())
        self.close = self.enterContext(patch.object(tasks, "_close_eudy_crossed_stop"))
        self.close.return_value = (False,0)
        self.report = self.enterContext(patch.object(tasks,"_log_operation"))
        self.enterContext(patch.object(tasks,"_notify_accounted_close"))

    def test_fresh_recheck_drops_a_reversed_quote(self):
        self.adapter.client.fetch_order_book.return_value = None
        self.adapter.client.fetch_order_book.side_effect = lambda *a: book(100,timezone.now())
        exits.check_exit(self.watch.pk,book(101,self.now))
        self.close.assert_not_called()
        self.assertFalse(exits.pending(self.inst.pk))

    def test_pending_timeout_survives_restart_and_completed_exit_is_not_repeated(self):
        self.watch.started_at -= exits.HOLD
        self.watch.save()
        exits.check_exit(self.watch.pk,None)
        self.assertTrue(exits.pending(self.inst.pk))
        self.assertEqual(exits.active().get().reason,"fast_timeout")
        def complete(*args):
            args[-1].update(close_qty=1,order_response={"average":99},close_record=Mock())
            return True,.05
        self.close.side_effect = complete
        exits.check_exit(self.watch.pk,None)
        exits.check_exit(self.watch.pk,None)
        self.assertEqual(self.close.call_count,2)
        self.assertFalse(exits.active().exists())
        self.assertEqual(self.report.call_args.args[5],"fast_timeout")

    def test_replacement_entry_and_wrong_side_cannot_close(self):
        self.adapter.fetch_positions.return_value[0]["side"]="short"
        exits.check_exit(self.watch.pk,book(101,self.now))
        self.close.assert_not_called()
        Order.objects.create(instrument=self.inst, side="buy",type="market",qty=1,status="filled",correlation_id="new")
        exits.check_exit(self.watch.pk,book(101,self.now))
        self.close.assert_not_called()
        self.assertFalse(exits.active().exists())

    def test_exchange_stop_before_first_minute_reconciled_without_another_order(self):
        self.watch.started_at -= exits.HOLD
        self.watch.save()
        self.adapter.fetch_positions.return_value = []
        exits.check_exit(self.watch.pk, None)
        self.close.assert_not_called()
        self.assertTrue(self.report.call_args.kwargs["exchange_closed"])
        self.assertFalse(exits.active().exists())

    def test_successful_profit_uses_own_accounted_path_once(self):
        def complete(*args):
            self.assertEqual(args[-1]["exit_reason"],"fast_take_profit")
            args[-1].update(close_qty=1,order_response={"average":100.11},close_record=Mock())
            return True,.05
        self.close.side_effect=complete
        exits.check_exit(self.watch.pk,book(100.11,self.now))
        exits.check_exit(self.watch.pk,book(100.11,self.now))
        self.close.assert_called_once()
        self.assertEqual(self.report.call_args.args[5],"fast_take_profit")

    def test_same_instrument_busy_cannot_submit(self):
        with patch.object(exits,"instrument_lock",return_value=nullcontext(False)):
            exits.check_exit(self.watch.pk,book(101,self.now))
        self.close.assert_not_called()
        self.assertFalse(exits.pending(self.inst.pk))
