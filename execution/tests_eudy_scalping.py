from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from django.db import OperationalError
from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone

from config.celery import _notify_task_failure
from core import eudy_runtime
from core.models import Instrument
from execution import tasks
from execution.models import OperationReport
from marketdata import tasks as marketdata
from risk.tasks import _build_performance_report
from signals.models import Signal


@override_settings(EUDY_FAST_EXIT_ENABLED=True, MODE="live", EUDY_RECOVERY_ENABLED=True,
                   EUDY_RECOVERY_ACCOUNT_ALIASES={"eudy"}, EUDY_RECOVERY_BYPASS_STATIC_PROFILE=True)
class ScalpTests(SimpleTestCase):
    @patch("execution.tasks.get_runtime_bool", side_effect=lambda key, default: default)
    def test_only_confirmed_aligned_xrp_shorts_receive_exception(self, runtime):
        trend = dict(direction="short", is_strong=False, confidence=.70, adx_htf=25,
                     volume_ratio=.9, volume_ok_for_solo=True)
        rows = [dict(module=m, direction="short") for m in ("carry", "trend")]
        reasons = dict(trend_context=trend, module_rows=rows)
        args = dict(inst=SimpleNamespace(symbol="XRPUSDT"), strategy_name="alloc_short",
                    current_session="london", account_alias="eudy", fast_exit=True,
                    sig_payload={"reasons": reasons})
        check = tasks._entry_quality_profile_precheck
        self.assertTrue(check(**args)[0])
        for changes in (dict(fast_exit=False), dict(current_session="dead"),
                        dict(inst=SimpleNamespace(symbol="ADAUSDT")), dict(strategy_name="alloc_long")):
            self.assertFalse(check(**dict(args, **changes))[0])
        for changes in (dict(confidence=.699), dict(volume_ratio=.89), dict(adx_htf=24.99),
                        dict(volume_ok_for_solo=False), dict(direction="long"), dict(volume_ratio="nan")):
            with patch.dict(trend, changes):
                self.assertFalse(check(**args)[0])
        rows[0]["direction"] = "long"
        self.assertFalse(check(**args)[0])
        trend["is_strong"] = True
        self.assertTrue(check(**dict(args, fast_exit=False))[0])

    @patch("core.eudy_runtime.time.sleep")
    def test_only_matching_transient_reads_retry(self, sleep):
        error = ValueError('bingx {"code":100410}')
        read = Mock(side_effect=[error, error, [1]])
        self.assertEqual(eudy_runtime.read_with_retry(read, "100410", "XRP"), [1])
        self.assertEqual(sleep.call_count, 2)
        for code, count in (("109500", 3), ("1095000", 1), ("100410", 1)):
            read = Mock(side_effect=ValueError('{"code": "' + code + '"}'))
            with self.assertRaises(ValueError):
                eudy_runtime.read_with_retry(read, "109500")
            self.assertEqual(read.call_count, count)

    @patch("core.eudy_runtime.time.sleep")
    @patch("core.eudy_runtime.connection")
    def test_startup_waits_for_postgres(self, connection, sleep):
        connection.cursor.side_effect = [OperationalError(), MagicMock()]
        eudy_runtime.wait_for_database()
        self.assertEqual(connection.cursor.call_count, 2)
        sleep.assert_called_once_with(2)

    @override_settings(EUDY_FAST_EXIT_ENABLED=False, EUDY_AI_SHADOW_ENABLED=True)
    @patch("marketdata.tasks._redis_client", return_value=None)
    @patch("marketdata.tasks.Instrument.objects.filter")
    @patch("marketdata.tasks.get_runtime_exchange_context")
    @patch("marketdata.tasks.fetch_instrument_data")
    def test_dispatch_is_scoped(self, fetch, ctx, instruments, redis):
        instruments.return_value.values_list.return_value = [1, 2, 3]
        ctx.return_value = {"risk_namespace": eudy_runtime.NAMESPACE}
        marketdata.fetch_ohlcv_and_funding()
        self.assertEqual([c.kwargs["countdown"] for c in fetch.apply_async.call_args_list], [0, 2, 4])
        ctx.return_value = {"risk_namespace": "bingx:live:live:other"}
        marketdata.fetch_ohlcv_and_funding()
        self.assertEqual(fetch.delay.call_count, 3)
        self.assertEqual(fetch.apply_async.call_count, 3)

    @patch.dict("os.environ", CELERY_NOTIFY_ON_FAILURE="true")
    @patch("config.celery._dlq_client")
    @patch("risk.notifications.notify_error")
    def test_db_restart_groups_alerts_without_hiding_other_errors(self, notify, client):
        client.return_value.set.side_effect = [True, False, True]
        for name in ("signals", "trading"):
            _notify_task_failure(name, "id", "database system is starting up")
        _notify_task_failure("orders", "id", "unexpected")
        keys = [c.args[0] for c in client.return_value.set.call_args_list]
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[1], keys[2])
        self.assertEqual(notify.call_count, 2)


@override_settings(MODE="live", SYMBOL_SIDE_HEALTH_GUARD_ENABLED=True,
                   SYMBOL_SIDE_HEALTH_GUARD_MIN_TRADES=1, SYMBOL_SIDE_HEALTH_GUARD_LOOKBACK_HOURS=48,
                   SYMBOL_SIDE_HEALTH_GUARD_EXEMPT_SYMBOLS=set(), SYMBOL_SIDE_HEALTH_GUARD_RESET_AT="")
class EudyHistoryTests(TestCase):
    def setUp(self):
        self.inst = Instrument.objects.create(symbol="XRPUSDT")

    @patch("signals.runtime_overrides.get_runtime_overrides", return_value={})
    def test_only_one_confirmed_timed_loss_can_expire_early(self, overrides):
        now = timezone.now()
        def loss(hours, reason="fast_timeout"):
            return OperationReport.objects.create(instrument=self.inst, mode="live", side="sell",
                reason=reason, accounting_status="confirmed", outcome="loss", qty=1, entry_price=1,
                closed_at=now-timedelta(hours=hours), pnl_pct=-.002, pnl_abs=-.002)
        def allowed(fast=True):
            return tasks._symbol_side_health_precheck(self.inst, "sell", fast_exit=fast)[0]
        report = loss(5)
        self.assertFalse(allowed())
        report.closed_at = now-timedelta(hours=6)
        report.save()
        self.assertTrue(allowed())
        self.assertFalse(allowed(False))
        report.reason = "sl"
        report.save()
        self.assertFalse(allowed())
        report.reason = "fast_timeout"
        report.save()
        loss(9)
        self.assertFalse(allowed())

    @patch("risk.tasks.get_runtime_exchange_context")
    def test_report_counts_match_original(self, context):
        for name in ("alloc_long", "alloc_short", "alloc_flat", "mod_carry_long", "smc_short"):
            Signal.objects.create(instrument=self.inst, strategy=name, ts=timezone.now(), score=1)
        context.return_value = dict(account_alias="eudy", service="bingx")
        with patch("risk.tasks.dj_tz.now", return_value=timezone.now()):
            original = _build_performance_report(60)
            context.return_value["risk_namespace"] = eudy_runtime.NAMESPACE
            self.assertEqual(_build_performance_report(60), original)

    @patch("execution.tasks.notify_risk_event")
    @patch("execution.tasks._redis_client")
    def test_stale_batch_keeps_symbol_events(self, client, notify):
        from risk.models import RiskEvent
        client.return_value.set.side_effect = [True, True, True, False]
        other = Instrument.objects.create(symbol="ADAUSDT")
        for inst in (self.inst, other):
            tasks._create_risk_event("data_stale", "medium", inst,
                {"symbol": inst.symbol, "affected": "XRPUSDT, ADAUSDT"}, eudy_runtime.NAMESPACE)
        self.assertEqual(RiskEvent.objects.filter(kind="data_stale").count(), 2)
        notify.assert_called_once()
        self.assertIn("XRPUSDT, ADAUSDT", notify.call_args.args[2])
