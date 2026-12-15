from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from execution import tasks as t


class NYPilotTests(TestCase):
    now = datetime(2026,12,16,15,tzinfo=timezone.utc)

    def check(self, score=-.35, account="rortigoza", strategy="alloc_short",
              session="ny", symbol="ZECUSDT", modules=("carry","trend"), until=None):
        payload = {"net_score":score, "reasons":{"session":session,"active_modules":list(modules)}}
        lists = {"ALLOWED_SYMBOLS":["zecusdt"],"ALLOWED_SESSIONS":["london"],
                 "ALLOWED_MODULE_SETS":["carry+trend"]}
        with patch.object(t,"get_runtime_bool",return_value=True), \
             patch.object(t,"get_runtime_float",return_value=.4), \
             patch.object(t,"get_runtime_override",return_value=until), \
             patch.object(t,"get_runtime_str_list",side_effect=lambda k,d: lists[k.removeprefix("ENTRY_QUALITY_PROFILE_")]), \
             patch.object(t.dj_tz,"now",return_value=self.now):
            return t._entry_quality_profile_precheck(
                inst=SimpleNamespace(symbol=symbol),strategy_name=strategy,
                current_session=session,sig_payload=payload,account_alias=account)[0]

    def test_boundaries(self):
        end=int(self.now.timestamp())+3600
        self.assertTrue(self.check(until=end))
        for kwargs in [dict(score=-.3499),dict(score=.45),dict(score=float("nan")),
                       dict(account="eudy"),dict(strategy="alloc_long"),
                       dict(symbol="LINKUSDT"),dict(modules=["trend"]),dict(session="asia")]:
            self.assertFalse(self.check(until=end,**kwargs))
        self.assertTrue(self.check(session="london",score=-.4,until=end))
        self.assertFalse(self.check(session="london",score=-.39,until=end))

    def test_disabled_and_expired(self):
        self.assertFalse(self.check())
        self.assertFalse(self.check(until=int(self.now.timestamp())))
        for h in (13,20,23):
            self.assertFalse(t._ny_active(int(self.now.timestamp())+86400,self.now.replace(hour=h)))

    def test_attempt_and_size_limits(self):
        with patch.object(t,"StrategyConfig") as cfg, patch.object(t,"Order") as order:
            row=cfg.objects.select_for_update.return_value.filter.return_value.first.return_value
            row.params_json={"value":int(self.now.timestamp())+3600}
            previous=order.objects.filter.return_value.exists
            previous.return_value=False
            self.assertTrue(t._ny_order_allowed(self.now,10,2.1,100,101.2))
            self.assertFalse(t._ny_order_allowed(self.now,10,2.6,100,101))
            self.assertFalse(t._ny_order_allowed(self.now,10,2.1,100,102))
            self.assertFalse(t._ny_order_allowed(self.now,10,2.1,100,99))
            previous.return_value=True
            self.assertFalse(t._ny_order_allowed(self.now,10,2.1,100,101))
            previous.return_value=False
            row.params_json={"value":0}
            self.assertFalse(t._ny_order_allowed(self.now,10,2.1,100,101))
