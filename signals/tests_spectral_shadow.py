from unittest import TestCase
from unittest.mock import patch

import numpy as np

from signals.spectral_shadow import SYMBOLS, WINDOW, evaluate, regime


class SpectralTest(TestCase):
    def test_common_wave_does_not_imply_a_specific_direction(self):
        t = np.arange(WINDOW)
        movement = np.sin(2 * np.pi * t / 48) * 0.001
        path = np.cumsum(np.r_[0, movement])[:, None] * np.ones(len(SYMBOLS))
        self.assertEqual(regime(np.exp(path))["direction"], -1)
        self.assertEqual(regime(np.exp(-path))["direction"], 1)
        self.assertIsNone(regime(np.ones_like(path)))

    def test_no_current_close_or_overlapping_reentry(self):
        bars = {i * 300: {s: (100, 99) for s in SYMBOLS} for i in range(-145, 14)}
        symbol = SYMBOLS[0]
        bars[0][symbol] = (100, 777)
        bars[3900][symbol] = (101, 888)
        with patch("signals.spectral_shadow.regime", return_value={"direction": 1}) as model:
            rows, missing = evaluate([(20, symbol, 1), (330, symbol, -1)], bars)
            self.assertEqual(np.max(model.call_args.args[0]), 99)
            self.assertEqual((len(rows), missing), (1, 0))
            self.assertAlmostEqual(rows[0][2], 85.93)
            self.assertAlmostEqual(rows[0][3], 79.9)
        del bars[-300]
        self.assertEqual(evaluate([(20, symbol, 1)], bars), ([], 1))
