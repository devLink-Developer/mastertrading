from unittest.mock import patch
from django.test import SimpleTestCase, override_settings
from .alert_text import activity, direction, strategy_block
from .notifications import notify_trade_closed, notify_trade_opened, send_telegram


@override_settings(MODE="demo")
class AlertTests(SimpleTestCase):
    def test_families_and_neutral(self):
        self.assertEqual(direction("alloc_flat"), "SIN ENTRADA")
        self.assertNotEqual(direction("unknown"),"SHORT")
        self.assertEqual(activity({"mod_grid_long":3, "mod_grid_short":1,
                                   "alloc_flat":5,"mod_microvol_long":1}),
                         "Grid 4 · Microvolatilidad 1")
        self.assertEqual(strategy_block("mod_grid_long", ["grid","grid"]).count("Grid"),1)
        self.assertIn("&lt;test&gt;", strategy_block("mod_<test>_long"))

    @patch("risk.notifications.send_telegram")
    def test_safe_and_precise(self, send):
        notify_trade_opened("ADAUSDT","buy",20,.123456,entry_reason="x < y & z",
                            strategy_name="mod_microvol_long")
        msg = send.call_args.args[0]
        for expected in ("Main DEMO", "0.123456", "x &lt; y &amp; z", "Microvolatilidad"):
            self.assertIn(expected,msg)
        notify_trade_closed("ADAUSDT","fast_timeout",0,0,duration_min=.5)
        msg = send.call_args.args[0]
        self.assertIn("[BE]",msg)
        self.assertIn("30 s",msg)
        self.assertNotIn("WIN",msg)

    @override_settings(TELEGRAM_ENABLED=True, TELEGRAM_BOT_TOKEN="dummy", TELEGRAM_CHAT_ID="dummy")
    @patch("risk.notifications.httpx.post")
    def test_large_plain_fallback(self, post):
        post.return_value.status_code = 200
        self.assertTrue(send_telegram("<b>"+"🔬"*3000+"</b>"))
        request = post.call_args.kwargs["json"]
        self.assertNotIn("parse_mode", request)
        self.assertLess(len(request["text"].encode("utf-16-le")),8192)
        self.assertNotIn("<b>",request["text"])
