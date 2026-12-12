from unittest import TestCase

from backtest.adaptive_exit import trade, exposure


class ExitTests(TestCase):
    def setUp(self):
        self.bars = {t: (100, 100, 100, 100) for t in range(0, 10801, 300)}

    def test_adaptive_uses_closed_price_and_next_open(self):
        self.bars[600] = (100, 100, 99.5, 99.5)
        self.bars[900] = (99.6, 120, 80, 110)
        net, _, reason, _ = trade(self.bars, {}, 0, 1, "adaptive", 300)
        self.assertEqual(reason, "15")
        self.assertAlmostEqual(net, -.004 - .0007 * 1.996)

    def test_exit_boundary_funding_has_direction(self):
        for side in (-1, 1):
            net, _, reason, _ = trade(self.bars, {0: (.01,100), 3600: (.001,100)},
                                      0, side, "adaptive", 300)
            self.assertEqual(reason, "60")
            self.assertAlmostEqual(net, -.0014 - side * .001)

    def test_ambiguous_stop_and_gap(self):
        self.bars[300] = (100, 110, 90, 100)
        for side in (-1, 1):
            self.assertEqual(trade(self.bars, {}, 0, side, 180, 300)[2], "stop")
        self.bars[300] = (96, 100, 96, 100)
        self.assertAlmostEqual(trade(self.bars, {}, 0, 1, 180, 300)[0], -.04-.0007*1.96)

    def test_minimum_does_not_force_more_exposure(self):
        contract = dict(quantityPrecision=4, tradeMinQuantity=.0001, tradeMinUSDT=2)
        self.assertEqual(exposure(80000, contract, 47.74), 0)
        self.assertAlmostEqual(exposure(48000, contract, 47.74), 4.8/47.74)
