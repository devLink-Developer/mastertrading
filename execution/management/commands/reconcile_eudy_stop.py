"""Recover a historical protective close from its BingX acknowledgement."""
from decimal import Decimal
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils.dateparse import parse_datetime

from adapters import get_default_adapter
from core.exchange_runtime import get_runtime_exchange_context
from core.models import Instrument
from execution.close_accounting import _save_evidence, summarize_position
from execution.eudy_bingx_fills import verified_stop_fill, with_settled_fee
from execution.eudy_stop_evidence import is_eudy_bingx
from execution.models import OperationReport, Order
from execution.tasks import _log_operation


class Command(BaseCommand):
    help = "Verify one Eudy protective stop against a pending report. Pass --apply to settle it."

    def add_arguments(self, parser):
        parser.add_argument("--report", required=True, type=int)
        parser.add_argument("--stop-id", required=True)
        parser.add_argument("--expected-net", type=Decimal, required=True,
                            help="Expected realized PnL from the independent ledger, before funding.")
        parser.add_argument("--apply", action="store_true")

    def handle(self, *args, **options):
        runtime = get_runtime_exchange_context()
        if not is_eudy_bingx(runtime):
            raise CommandError("Requires the Eudy BingX account.")
        report = OperationReport.objects.select_related("instrument").get(pk=options["report"])
        leg = Order.objects.get(pk=report.accounting_details["close_order_db_id"], instrument=report.instrument)
        meta = (leg.raw_response or {}).get("close_accounting") or {}
        context = meta.get("context") or {}
        if (not report.accounting_key or meta.get("position_key") != report.accounting_key
                or context.get("namespace") != runtime["risk_namespace"] or not context.get("exchange_closed")
                or context.get("is_partial") or context.get("correlation_id") != report.correlation_id):
            raise CommandError("The report and close leg must belong to the same Eudy position.")
        stop_id = options["stop_id"]
        if report.accounting_status == "confirmed":
            self._check_settlement(report, stop_id, options["expected_net"])
            self.stdout.write(f"Already reconciled report={report.pk} net={report.pnl_abs}.")
            return

        adapter = get_default_adapter()
        fill = verified_stop_fill(adapter, report.instrument.symbol, context, stop_id)
        if not fill or not fill.fee_known or leg.exchange_order_id not in {"", fill.order_id}:
            raise CommandError("The exchange did not confirm this stop, fill identity, quantity, fee and lifecycle.")
        fill = with_settled_fee(adapter, report.instrument.symbol, fill, opening=False)
        if not fill.fee_transaction_id:
            raise CommandError("Cannot uniquely verify the exit settlement fee in the ledger.")
        self.stdout.write(f"Verified report={report.pk} stop={stop_id} fill={fill.order_id} qty={fill.filled_qty} "
                          f"price={fill.average_price} exit_fee={fill.fee}.")
        if not options["apply"]:
            return

        with transaction.atomic():
            Instrument.objects.select_for_update().get(pk=report.instrument_id)
            report.refresh_from_db()
            leg.refresh_from_db()
            if (report.accounting_status == "confirmed"
                    and report.accounting_details.get("protective_order_id") == stop_id):
                self._check_settlement(report, stop_id, options["expected_net"])
                self.stdout.write(f"Already reconciled report={report.pk} net={report.pnl_abs}.")
                return
            if report.accounting_status != "pending" or leg.exchange_order_id not in {"", fill.order_id}:
                raise CommandError("The pending report changed. Recheck its current evidence.")
            result = _save_evidence(report.instrument, context, fill, None)
            summary = summarize_position(result)
            if result.pk != leg.pk or summary.status != "confirmed":
                raise CommandError(f"Cannot settle this position: {summary.reason}")
            updated = _log_operation(report.instrument, context["side"], float(context["requested_qty"]),
                float(context["entry_price"]), float(fill.average_price), context["reason"], context["signal_id"],
                context["correlation_id"], float(context["leverage"]), equity_before=report.equity_before,
                equity_after=report.equity_after, opened_at=parse_datetime(context["opened_at"]),
                contract_size=float(context["contract_size"]), close_sub_reason="exchange_stop",
                adapter=adapter, close_record=result)
            if updated.pk != report.pk or updated.accounting_status != "confirmed":
                raise CommandError("Unconfirmed entry or mismatched report. No changes applied.")
            updated.refresh_from_db()
            self._check_settlement(updated, stop_id, options["expected_net"])
        updated.refresh_from_db()
        self.stdout.write(f"Reconciled report={updated.pk} net={updated.pnl_abs} fee={updated.fee_usdt}.")

    @staticmethod
    def _check_settlement(report, stop_id, expected_net):
        details = report.accounting_details
        legs = details.get("entry_evidence", {}).get("legs", [])
        if (details.get("protective_order_id") != stop_id or not details.get("exit_fee_transaction_id")
                or not legs or not all(leg.get("fee_transaction_id") for leg in legs)
                or report.pnl_abs != expected_net):
            raise CommandError("The linked IDs, settled fees or verified net do not match the requested settlement.")
