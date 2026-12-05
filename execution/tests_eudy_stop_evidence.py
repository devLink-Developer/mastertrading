from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.test import TestCase
from django.core.management.base import CommandError
from django.utils import timezone

from core.models import Instrument
from execution.close_accounting import capture_close, refresh_close
from execution.eudy_bingx_fills import verified_stop_fill, with_settled_fee
from execution.eudy_stop_evidence import record_stop, confirmed_stop_price
from execution.models import Order
from execution.management.commands.reconcile_eudy_stop import Command
from execution.eudy_bingx_fills import terminal_partial_response


class EudyStopEvidenceTests(TestCase):
    def setUp(self):
        self.inst = Instrument.objects.create(symbol="LINKUSDT", base="LINK", quote="USDT", exchange="bingx")
        self.opened = timezone.now() - timedelta(hours=1)
        self.runtime = dict(service="bingx", account_alias="eudy", primary_asset="USDT",
                            mode="live", risk_namespace="bingx:live:live:eudy")
        for path in ("close_accounting", "eudy_stop_evidence"):
            p = patch("execution." + path + ".get_runtime_exchange_context", return_value=self.runtime)
            p.start()
            self.addCleanup(p.stop)
        self.root = Order.objects.create(instrument=self.inst, side="sell", type="market", qty="0.3",
            price="7.016", status="filled", correlation_id="trade1", opened_at=self.opened)
        self.now = timezone.now()
        self.stamp = int(self.now.timestamp()) * 1000
        self.order = dict(id="child", symbol="LINK/USDT:USDT", side="buy", status="closed",
            reduceOnly=True, remaining=0, lastTradeTimestamp=self.stamp, fee={"currency":"USDT","cost":"0.001051"},
            info=dict(orderId="child", triggerOrderId="parent", type="TRIGGER_MARKET", avgPrice="7.009",
                      executedQty="0.3", positionSide="SHORT"))
        self.client = Mock()
        self.client.fetch_order.return_value = self.order
        self.client.swapV2PrivateGetTradeAllFillOrders.return_value = {"data":{"fill_orders":[dict(
            orderId="child",symbol="LINK-USDT",currency="USDT",price="7.009",commission="-0.001051",
            filledTm=self.now.replace(microsecond=0).isoformat())]}}
        self.client.swapV2PrivateGetUserIncome.return_value = {"data":[dict(asset="USDT",symbol="LINK-USDT",
            incomeType="TRADING_FEE",tranId="tx",time=self.stamp,info="Position closing fee",income="-0.00105135")]}
        self.adapter = SimpleNamespace(client=self.client, _map_symbol=lambda _: "LINK/USDT:USDT")
        self.context = dict(side="sell", opened_at=self.opened.isoformat(), closed_at=self.now.isoformat(),
                            requested_qty="0.3", exchange_fee_asset="USDT", contract_size=1)

    def test_monotonic_storage_scoped_to_position_and_account(self):
        args = ("LINKUSDT","sell",self.opened,7.016)
        for ident,price in (("old",7.115),("new",7.008),("old",7.115)):
            self.assertTrue(record_stop(*args,ident,price,entry_order=self.root))
        self.assertEqual(confirmed_stop_price(*args,correlation_id="trade1"),7.008)
        self.assertIsNone(confirmed_stop_price(*args,correlation_id="different"))
        self.runtime["account_alias"] = "ricardo"
        self.assertFalse(record_stop(*args,"other",7.005,entry_order=self.root))
        self.assertIsNone(confirmed_stop_price(*args))

    def test_linked_child_fees_and_idempotent_retry(self):
        record_stop("LINKUSDT","sell",self.opened,7.016,"parent",7.008,entry_order=self.root)
        order,summary = capture_close(self.adapter,inst=self.inst,side="sell",qty=.3,entry_price=7.016,
            reason="exchange_close",signal_id="sig",correlation_id="trade1",leverage=10,equity_before=47,
            opened_at=self.opened,exchange_closed=True)
        self.assertEqual(summary.status,"confirmed")
        self.assertEqual(order.exchange_order_id,"child")
        again,summary = refresh_close(self.adapter,order)
        self.assertEqual(again.pk,order.pk)
        self.assertEqual(summary.exit_fee,Decimal("0.00105135"))
        self.assertEqual(again.raw_response["close_accounting"]["evidence"]["protective_order_id"],"parent")
        self.assertEqual(Order.objects.filter(reduce_only=True).count(),1)

    def test_wrong_parent_wrong_time_and_partial_never_match(self):
        self.assertIsNone(verified_stop_fill(self.adapter,"LINKUSDT",self.context,"stranger"))
        self.assertIsNone(verified_stop_fill(self.adapter,"LINKUSDT",
            dict(self.context,closed_at=(self.now+timedelta(minutes=4)).isoformat()),"parent"))
        self.assertTrue(verified_stop_fill(self.adapter,"LINKUSDT",
            dict(self.context,closed_at=(self.now+timedelta(minutes=4)).isoformat()),"parent",
            position_bound=True).is_full_close)
        self.order["info"]["executedQty"]="0.2"
        self.assertIsNone(verified_stop_fill(self.adapter,"LINKUSDT",self.context,"parent"))

    def test_multiple_ledger_candidates_do_not_overwrite_verified_fee(self):
        fill = verified_stop_fill(self.adapter,"LINKUSDT",self.context,"parent")
        self.client.swapV2PrivateGetUserIncome.return_value["data"] *= 2
        self.assertEqual(with_settled_fee(self.adapter,"LINKUSDT",fill,opening=False).fee,Decimal("0.001051"))

    def test_hedge_close_requires_stored_parent_id_and_explicit_opposite_leg(self):
        self.order.update(reduceOnly=False)
        self.order["info"]["side"]="BUY"
        self.assertIsNone(verified_stop_fill(self.adapter,"LINKUSDT",self.context,"parent"))
        self.assertTrue(verified_stop_fill(self.adapter,"LINKUSDT",self.context,"parent",position_bound=True))
        self.order["info"]["positionSide"]="LONG"
        self.assertIsNone(verified_stop_fill(self.adapter,"LINKUSDT",self.context,"parent",position_bound=True))

    def test_historical_settlement_requires_both_fee_ids_and_expected_net(self):
        expected = Decimal("-0.00000375")
        report = SimpleNamespace(pnl_abs=expected, accounting_details={"protective_order_id":"parent",
            "exit_fee_transaction_id":"close-fee","entry_evidence":{"legs":[{"fee_transaction_id":"entry-fee"}]}})
        Command._check_settlement(report, "parent", expected)
        with self.assertRaises(CommandError):
            Command._check_settlement(report, "parent", Decimal("0"))
        report.accounting_details["entry_evidence"]["legs"] = [{}]
        with self.assertRaises(CommandError):
            Command._check_settlement(report, "parent", expected)

    def test_terminal_partial_only_uses_executed_leg(self):
        order = {"id":"child","status":"canceled","info":{"orderId":"child","status":"CANCELLED",
                 "origQty":"0.3","executedQty":"0.1","avgPrice":"7.009"}}
        qty, evidence = terminal_partial_response(order)
        self.assertEqual(qty,Decimal("0.1"))
        self.assertEqual(evidence["info"]["origQty"],"0.3")
        self.assertEqual(order["status"],"canceled")
        self.assertIsNone(terminal_partial_response(dict(order,status="open")))
