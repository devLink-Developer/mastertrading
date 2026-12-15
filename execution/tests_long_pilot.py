from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from execution import long_pilot as lp, tasks as t


class LongPilotTests(TestCase):
    def setUp(self):
        self.now = datetime(2026,12,16,1,tzinfo=timezone.utc)
        self.exp = int(self.now.timestamp())+86400
        patcher = patch.object(lp.clock, "now", side_effect=lambda:self.now)
        patcher.start()
        self.addCleanup(patcher.stop)

    def profile(self, session, modules, score, until=None, alias="rortigoza"):
        lists = {"ALLOWED_SYMBOLS":["dogeusdt"],"ALLOWED_SESSIONS":["london"],
                 "ALLOWED_MODULE_SETS":["carry+trend"]}
        payload = {"reasons":{"session":session,"active_modules":modules.split("+")},
                   "net_score":score}
        with patch.object(lp,"get_runtime_override",return_value=until), \
             patch.object(t,"get_runtime_bool",return_value=True), \
             patch.object(t,"get_runtime_float",return_value=.4), \
             patch.object(t,"get_runtime_str_list",side_effect=lambda k,d:lists[k.removeprefix("ENTRY_QUALITY_PROFILE_")]):
            return t._entry_quality_profile_precheck(
                inst=SimpleNamespace(symbol="DOGEUSDT"),strategy_name="alloc_long",
                current_session=session,signal_ts=self.now,account_alias=alias,sig_payload=payload)

    def test_all_six_and_roll_back(self):
        def candles(sym, ts):
            data = {sym:{ts-i*900:(100,103,99,101.5) for i in range(1,25)}
                    for sym in ("DOGEUSDT","BTCUSDT")}
            if self.now.hour==1:
                data["BTCUSDT"][ts-900]=(100,101,99,100)
                data["DOGEUSDT"][ts-900]=(99.2,100,98.9,99.7)
            return data
        with patch.object(lp,"markets",side_effect=candles), \
             patch.object(lp.settings,"ALLOCATOR_LONG_SCORE_PENALTY",.70):
            self.assertEqual(self.profile("asia","meanrev+trend",.21,self.exp),
                             (True,"long_pilot:asia_meanrev,asia_bounce"))
            for h,session,threshold in ((8,"london",.4),(15,"ny",.3)):
                self.now=self.now.replace(hour=h)
                self.assertEqual(self.profile(session,"carry+trend",threshold,self.exp),
                                 (True,f"long_pilot:{session}_base,{session}_adaptive"))
                self.assertEqual(self.profile(session,"carry+trend",threshold*.75,self.exp),
                                 (True,f"long_pilot:{session}_adaptive"))
                self.assertFalse(self.profile(session,"carry+trend",threshold*.75)[0])

    def test_guards(self):
        for alias, expiry in [("eudy",self.exp),("rortigoza",None),("rortigoza",1)]:
            self.assertFalse(self.profile("asia","meanrev+trend",.21,expiry,alias)[0])
        with patch.object(lp,"markets",return_value={}):
            for modules,score in (("meanrev+trend",.21),("carry+trend",.4),
                                  ("meanrev+trend",-.3),("meanrev+trend",float("nan"))):
                self.assertFalse(self.profile("asia",modules,score,self.exp)[0])
            self.assertFalse(self.profile("ny","carry+trend",.4,self.exp)[0])

    def test_atomic_limit(self):
        with patch.object(lp,"StrategyConfig") as cfg, patch.object(lp,"Order") as order, \
             patch.object(lp,"Position") as pos:
            locked=cfg.objects.select_for_update.return_value.filter.return_value
            row=locked.filter.return_value.first.return_value
            row.params_json={"value":self.exp}
            pos.objects.filter.return_value.exists.return_value=False
            entries=order.objects.filter.return_value
            exists=entries.filter.return_value.exists
            exists.return_value=False
            self.assertTrue(lp.order_allowed("asia",10,2,100,99))
            entries.filter.assert_called_with(side="buy",created_at__gte=self.now-timedelta(hours=2))
            for n,stop in ((2.6,99),(2,98),(2,101)):
                self.assertFalse(lp.order_allowed("asia",10,n,100,stop))
            exists.return_value=True
            self.assertFalse(lp.order_allowed("asia",10,2,100,99))
            self.now=self.now.replace(hour=15)
            exists.side_effect=[False,True]
            self.assertFalse(lp.order_allowed("ny",10,2,100,99))
            row.params_json={"value":0}
            self.assertFalse(lp.order_allowed("ny",10,2,100,99))
