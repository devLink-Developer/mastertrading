import tempfile
import unittest
from unittest.mock import patch
from engine import next_open, profile_reason, simulate
from store import database, record, order, settle, pending, mark, START, DAY, cleanup
from report import report
from market import process, public


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db=database(self.tmp.name)
        self.addCleanup(self.db.close)
        self.entry=next_open(START)
        self.bars={self.entry+60*i:(100,100,100,100) for i in range(61)}
        self.now=START+4000
        mark(self.db,"equity",1000000000)

    def add(self,i=1,strategy="alloc_long"):
        record(self.db,(i,START,"ZECUSDT",strategy,"london",.26,["carry","trend"]),
               {},{"ZECUSDT":(3,.003,2)})

    def test_no_flat_or_duplicates(self):
        self.add(2,"alloc_flat")
        self.add()
        self.add()
        self.assertEqual(len(pending(self.db,self.now)),3)
        self.assertFalse(pending(self.db,self.entry+15*60))
        self.assertEqual(len(pending(self.db,self.entry+15*60+120)),1)
        self.assertEqual(self.entry,START+60)

    def test_match_and_late_order(self):
        self.add()
        settle(self.db,pending(self.db,self.now),self.bars,{})
        order(self.db,(14,START+2,"ZECUSDT","1-ZECUSDT","filled"))
        r=report(self.db,self.now)
        self.assertEqual(r["estados"],{"orden_real":1})
        self.assertEqual(r["horizontes"][60]["individual"]["n"],0)
        order(self.db,(14,START+2,"ZECUSDT","1-ZECUSDT","rejected"))
        self.assertEqual(report(self.db,self.now)["estados"],{"rechazo_exchange":1})

    def test_scale_not_counted(self):
        self.add()
        order(self.db,(2,START+5,"ZECUSDT","7-ZECUSDT:add2","filled"))
        self.assertFalse(pending(self.db,self.now))

    def test_gap_recovers(self):
        self.add()
        q=pending(self.db,self.now)
        self.assertEqual(settle(self.db,q,{},{}),3)
        self.assertEqual(len(pending(self.db,self.now)),3)
        self.assertEqual(settle(self.db,q,self.bars,{}),0)
        self.assertFalse(pending(self.db,self.now))

    def test_price_and_funding(self):
        self.bars[self.entry+60]=(100,102,97,101)
        for side in (-1,1):
            result=simulate(self.bars,{self.entry+60:(.001,100)},self.entry,side,15)
            self.assertEqual(result[3],"stop")
            self.assertAlmostEqual(result[4],-.012)
            self.assertAlmostEqual(result[5],side*.001)
            self.assertLess(result[-1],result[-2])

    def test_no_lookahead_on_timeout(self):
        self.bars[self.entry+900]=(100,200,10,100)
        r=simulate(self.bars,{},self.entry,1,15)
        self.assertEqual(r[3],"tiempo")
        self.assertAlmostEqual(r[-2],-.0014)

    def test_book_and_evidence(self):
        self.add()
        self.add(2,"mod_microvol_short")
        self.add(3,"smc_long")
        self.db.execute("INSERT INTO evidence VALUES(2,'direction_policy')")
        settle(self.db,pending(self.db,self.now),self.bars,{})
        r=report(self.db,self.now)
        self.assertEqual(r["motivos"]["direction_policy"],1)
        self.assertEqual(r["estados"]["modulo"],1)
        x=r["horizontes"][60]
        self.assertEqual(x["individual"]["n"],2)
        self.assertEqual(x["cartera"]["operaciones"],1)
        self.assertAlmostEqual(x["cartera"]["neto_usdt"],-.0035)
        cleanup(self.db,self.now+181*DAY)
        self.assertEqual(self.db.execute("SELECT count(*) FROM outcomes").fetchone()[0],0)

    def test_restart(self):
        self.add()
        self.db.commit()
        self.db.close()
        self.db=database(self.tmp.name)
        self.addCleanup(self.db.close)
        self.assertEqual(len(pending(self.db,self.now)),3)

    def test_inferred_quality(self):
        c=dict(ENABLED=True,ALLOWED_SYMBOLS=["ZECUSDT"],ALLOWED_SESSIONS=["london"],
               ALLOWED_MODULE_SETS=["trend+carry"],MIN_NET_SCORE=.4)
        fn=lambda session,score: profile_reason("ZECUSDT","alloc_short",session,score,"carry+trend",c)
        self.assertEqual(fn("asia",.44),"sesion")
        self.assertEqual(fn("london",-.28),"puntuacion")
        self.assertEqual(fn("london",-.41),"sin_orden")

    def test_public_data_only(self):
        with self.assertRaises(ValueError):
            public("trade/order")
        self.add()
        quotes=[dict(time=t*1000,open=100,high=100,low=100,close=100) for t in self.bars]
        fund=[dict(fundingTime=(START-3600)*1000,fundingRate=.001,markPrice=100)]
        with patch("market.public",side_effect=[quotes,fund]):
            self.assertEqual(process(self.db,"ZECUSDT",pending(self.db,self.now),self.now),0)
        self.assertFalse(pending(self.db,self.now))

    def test_public_retry(self):
        with patch("market.time.sleep"), patch("market.urlopen") as request:
            request.side_effect=TimeoutError()
            with self.assertRaises(TimeoutError):
                public("v2/quote/contracts")
            self.assertEqual(request.call_count,3)


    def test_separate_mix_and_module(self):
        self.add()
        self.add(2)
        self.add(3,"mod_trend_long")
        self.add(4)
        order(self.db,(12,START,"ZECUSDT","4-ZECUSDT","filled"))
        settle(self.db,pending(self.db,self.now),self.bars,{})
        groups=report(self.db,self.now)["estrategias_60m"]
        mix=groups["combinaciones"]["carry+trend"]
        self.assertEqual((mix["senales"],mix["operaciones"]),(2,1))
        self.assertAlmostEqual(mix["neto_usdt"],-.0035)
        self.assertEqual(groups["componentes"]["carry+trend"]["senales"],1)
