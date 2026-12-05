import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from io import StringIO
from unittest.mock import patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase

from core.models import AiFeedbackEvent, Instrument
from execution.management.commands.report_eudy_ai_shadow import build_report
from marketdata.models import Candle


class EudyShadowReportTests(TestCase):
    decision = datetime(2026, 12, 4, 8, 0, 31, tzinfo=timezone.utc)
    minute = decision.replace(second=0)
    now = decision + timedelta(hours=3)

    @classmethod
    def setUpTestData(cls):
        for symbol, price, final in [("BTCUSDT", 100, 110), ("ETHUSDT", 50, 48)]:
            inst = Instrument.objects.create(symbol=symbol, base=symbol[:-4], quote="USDT")
            for offset, px in [(0, 1000), (1, price), (59, final), (60, 2000)]:
                Candle.objects.create(instrument=inst, ts=cls.minute + timedelta(minutes=offset),
                                      timeframe="1m", open=px, high=px, low=px, close=px, volume=1)

    def payload(self):
        return {
            "status": "ok", "asof": (self.decision - timedelta(seconds=5)).isoformat(),
            "decided_at": self.decision.isoformat(), "expires_at": (self.decision + timedelta(minutes=1)).isoformat(),
            "pick": "BTCUSDT", "strength_pick": "ETHUSDT", "bot_pick": "BTCUSDT", "api_cost_usd": 0.20,
            "candidates": [
                {"symbol": "BTCUSDT", "side": "buy", "price": 87, "placed": True, "spread_bps": 10,
                 "fee_bps": 5, "notional": 150, "relative_strength_bps": 0},
                {"symbol": "ETHUSDT", "side": "sell", "price": 52, "placed": False, "spread_bps": 10,
                 "fee_bps": 5, "notional": 100, "relative_strength_bps": -10},
            ],
        }

    def record(self, payload, **kwargs):
        fields = {"account_alias": "eudy", "account_service": "bingx", "event_type": "eudy_shadow_rank"}
        event = AiFeedbackEvent.objects.create(payload_json=payload, **{**fields, **kwargs})
        AiFeedbackEvent.objects.filter(pk=event.pk).update(created_at=self.decision)
        return event.pk

    def report(self, **kwargs):
        return build_report(since=self.decision - timedelta(days=1), now=kwargs.pop("now", self.now),
                            details=True, **kwargs)

    def test_time_aligned_long_short_net_results_use_both_fills_and_one_api_cost(self):
        self.record(self.payload())
        result = self.report(slippage_bps=3)
        self.assertEqual(result["sample"], "insufficient_pairs")
        self.assertEqual(result["pairs"], 1)
        event = result["events"][0]
        self.assertEqual(event["entry_at"], (self.minute + timedelta(minutes=1)).isoformat())
        self.assertEqual(event["exit_at"], (self.minute + timedelta(minutes=60)).isoformat())
        self.assertEqual(event["common_notional_usdt"], 100)
        btc_exit_value = 100 / 100.08 * 109.912
        btc = btc_exit_value - 100 - 0.0005 * (100 + btc_exit_value)
        eth_exit_value = 100 / 49.96 * 48.0384
        eth = 100 - eth_exit_value - 0.0005 * (100 + eth_exit_value)
        self.assertAlmostEqual(event["net_usdt"]["ai"], btc - 0.20)
        self.assertAlmostEqual(event["net_usdt"]["bot"], btc)
        self.assertAlmostEqual(event["net_usdt"]["strength"], eth)
        self.assertAlmostEqual(result["estimated_paired_ai_minus_baseline_usdt"]["bot"], -0.20)
        self.assertEqual(result["different_picks_from_ai"], {"bot": 0, "strength": 1})

    def test_late_failed_and_missing_costs_are_excluded_but_paid_costs_count(self):
        base = self.payload()
        self.record(base)
        for status, cost in [("error", 0.5), ("error", None), ("late", 0.4), ("expired", 0.0)]:
            self.record({**base, "status": status, "api_cost_usd": cost})
        self.record({**base, "api_cost_usd": None})
        missing_fee = deepcopy(base)
        missing_fee["candidates"][1]["spread_bps"] = None
        del missing_fee["candidates"][1]["relative_strength_bps"]
        self.record(missing_fee)
        self.record({**base, "decided_at": base["expires_at"]})
        result = self.report()
        self.assertEqual(result["pairs"], 1)
        self.assertEqual(result["status_and_cost"]["error"],
                         {"events": 2, "known_usd": 0.5, "positive_cost_events": 1, "unknown_cost_events": 1})
        self.assertEqual(result["api_cost"]["outside_pairs"]["events"], 7)
        self.assertEqual(result["api_cost"]["outside_pairs"]["positive_cost_events"], 4)
        self.assertEqual(result["api_cost"]["all"]["unknown_cost_events"], 2)
        self.assertAlmostEqual(result["api_cost"]["all"]["known_usd"], 1.50)
        self.assertAlmostEqual(result["api_cost"]["outside_pairs"]["known_usd"], 1.30)
        self.assertEqual(result["events"][-2]["exclusion"], "missing_spread_or_fee")
        self.assertEqual(result["events"][-2]["symbol"], "ETHUSDT")
        self.assertEqual(result["events"][-1]["exclusion"], "late_decision")
        self.assertEqual(result["candidate_snapshots"], 16)
        self.assertEqual(result["missing_candidate_fields"],
                         {"price": 0, "notional": 0, "fee_bps": 0, "spread_bps": 1, "relative_strength_bps": 1})

    def test_no_backfill_substitution_for_missing_target_candle(self):
        self.record(self.payload())
        Candle.objects.filter(instrument__symbol="ETHUSDT", ts=self.minute + timedelta(minutes=59)).delete()
        result = self.report()
        self.assertIsNone(result["estimated_paired_net_usdt"])
        self.assertIsNone(result["estimated_paired_ai_minus_baseline_usdt"])
        self.assertEqual(result["exclusions"], {"missing_exit_bar": 1})
        self.assertEqual(result["events"][0]["symbol"], "ETHUSDT")

    def test_pending_horizon_matches_exact_decision_age(self):
        self.record(self.payload())
        result = self.report(now=self.decision + timedelta(minutes=60) - timedelta(seconds=1))
        self.assertEqual(result["exclusions"], {"awaiting_horizon": 1})
        self.assertEqual(self.report(now=self.decision + timedelta(minutes=60))["pairs"], 1)

    def test_recorded_cash_is_distinct_from_incomplete_bot_or_strength_evidence(self):
        base = self.payload()
        self.record({**base, "strength_pick": None})
        self.record({**base, "bot_pick": None})
        self.record({**base, "bot_pick": "ETHUSDT"})
        for candidate in base["candidates"]:
            candidate["placed"] = False
        self.record({**base, "bot_pick": None})
        result = self.report()
        self.assertEqual(result["pairs"], 1)
        self.assertEqual(result["bot_cash_pairs"], 1)
        self.assertEqual(result["estimated_paired_net_usdt"]["bot"], 0)
        self.assertEqual(result["exclusions"],
                         {"missing_strength_pick": 1, "missing_bot_pick": 1, "unconfirmed_bot_placement": 1})

    def test_command_empty_sample_and_account_and_type_isolation(self):
        for changes in [{"account_alias": "main"}, {"account_service": "kucoin"}, {"event_type": "ai_gate"}]:
            self.record(self.payload(), **changes)
        out = StringIO()
        with patch("execution.management.commands.report_eudy_ai_shadow.timezone.now", return_value=self.now):
            call_command("report_eudy_ai_shadow", "--json", stdout=out)
        result = json.loads(out.getvalue())
        self.assertEqual(result["api_cost"]["all"]["events"], 0)
        self.assertEqual(result["sample"], "insufficient_pairs")
        self.assertIsNone(result["estimated_paired_net_usdt"])
        with self.assertRaises(CommandError):
            call_command("report_eudy_ai_shadow", "--slippage-bps", "-1")

    def test_malformed_payloads_never_turn_into_opportunities(self):
        base = self.payload()
        self.record({**base, "asof": self.now.isoformat()})
        self.record({**base, "asof": "2026-12-04T08:00:00"})
        self.record({**base, "candidates": base["candidates"][:1]})
        self.record({**base, "candidates": [base["candidates"][0]] * 2})
        self.record({**base, "pick": "unknown"})
        self.record({**base, "api_cost_usd": "NaN"})
        result = self.report()
        self.assertEqual(result["pairs"], 0)
        self.assertEqual(result["exclusions"], {"invalid_decision_time": 2, "insufficient_candidates": 1,
                                                "invalid_candidate_symbols": 1, "missing_ai_pick": 1,
                                                "missing_api_cost": 1})
