import json
from unittest.mock import patch
from django.test import SimpleTestCase, override_settings
from risk.micro_summary import micro_summary


class MicroTests(SimpleTestCase):
    @override_settings(MODE="live")
    def test_never_live(self):
        self.assertEqual(micro_summary(True), "")

    @override_settings(MODE="demo")
    @patch("risk.micro_summary.time.time", return_value=1000)
    @patch("risk.micro_summary.Path.read_text")
    def test_fresh_and_stale(self, read, clock):
        read.return_value = json.dumps(dict(last_event=999000, counts={"signal": 1},
            filtered=0, overall=[dict(cohort="all",method="taker",horizon="10",n=1,avg_bp=-12)]))
        self.assertIn("SIMULACIÓN", micro_summary())
        self.assertIn("-12.00 pb", micro_summary(True))
        clock.return_value = 2000
        self.assertNotIn("pb", micro_summary(True))
        self.assertIn("desactualizados", micro_summary())
