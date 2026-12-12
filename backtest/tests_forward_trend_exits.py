from unittest.mock import patch
from django.core.management.base import CommandError
from django.test import SimpleTestCase, override_settings

from backtest.management.commands import forward_trend_exits as f


def flat(symbol, end):
    p = dict(ADA=.12, BTC=90000, XRP=.7, DOGE=.05, LINK=7, SOL=55)[symbol]
    return {t: (p,)*4 for t in range(f.START, f.START+15*f.STEP, f.STEP)}, {}


class ForwardTests(SimpleTestCase):
    def test_matching_and_maturity(self):
        rows = [(f.START, s, 1) for s in ("ADA","BTC","XRP","DOGE","LINK","SOL")]
        rows.extend([(f.START+1,"ADA",-1), (f.START+900,"BTC",1)])
        result = f.evaluate(rows, f.START+14*f.STEP, flat)
        self.assertEqual(result["counts"], dict(candidates=6, minimum=1, capacity=1))
        for arm in result["results"].values():
            self.assertEqual(arm["n"], 4)
        self.assertIsNone(result["paired_interval_pp"])
        self.assertEqual(result["delta_pp"], 0)

    def test_boundary(self):
        rows = [(f.START-1,"ADA",1), (f.START,"ADA",1)]
        self.assertIsNone(f.evaluate(rows, f.START+13*f.STEP, flat)["delta_pp"])
        self.assertEqual(f.evaluate(rows, f.END, flat)["paired_interval_pp"], [0., 0.])

    @override_settings(MODE="live")
    def test_live_disabled(self):
        with self.assertRaises(CommandError):
            f.Command().handle()

    @patch.object(f, "public", return_value=[])
    def test_missing_price(self, mock):
        with self.assertRaisesRegex(CommandError, "Incomplete bars"):
            f.history("ADA", f.START+900)

    @patch.object(f, "public")
    def test_missing_funding(self, mock):
        mock.side_effect = [[dict(time=f.START*1000, open=1, high=1, low=1, close=1)], []]
        with self.assertRaisesRegex(CommandError, "settlement"):
            f.history("ADA", f.START+900)
