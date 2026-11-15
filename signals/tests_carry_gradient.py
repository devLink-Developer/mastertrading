from unittest.mock import patch

import pandas as pd
from django.test import SimpleTestCase, override_settings

from signals.modules.carry import detect


@override_settings(FUNDING_EXTREME_PERCENTILE=0.001, MODULE_CARRY_FUNDING_MULT=1.0)
class CarryGradientTests(SimpleTestCase):
    def test_extreme_funding_has_higher_score_when_gradient_enabled(self):
        candles = pd.DataFrame({"close": [1.0] * 80})
        with patch("signals.modules.carry.compute_atr_pct", return_value=0.0), patch(
            "signals.modules.carry.get_runtime_bool", return_value=True
        ):
            threshold = detect(candles, candles, [0.001] * 6, "london")
            double = detect(candles, candles, [0.002] * 6, "london")
        self.assertIsNotNone(threshold)
        self.assertIsNotNone(double)
        self.assertLess(threshold["confidence"], double["confidence"])
        self.assertEqual(threshold["reasons"]["funding_strength_ratio"], 1.0)
        self.assertEqual(double["reasons"]["funding_strength_ratio"], 2.0)

    def test_disabled_keeps_existing_score(self):
        candles = pd.DataFrame({"close": [1.0] * 80})
        with patch("signals.modules.carry.compute_atr_pct", return_value=0.0), patch(
            "signals.modules.carry.get_runtime_bool", return_value=False
        ):
            threshold = detect(candles, candles, [0.001] * 6, "london")
            double = detect(candles, candles, [0.002] * 6, "london")
        self.assertEqual(threshold["confidence"], double["confidence"])
