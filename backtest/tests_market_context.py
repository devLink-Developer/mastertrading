import json
import sqlite3
from unittest import TestCase

from django.core.management.base import CommandError
from django.test import override_settings
from backtest.context_review import Review, classify
from backtest.management.commands.review_market_context import Command
from backtest.management.commands import forward_trend_exits as f
from backtest.tests_forward_trend_exits import flat
from micro_scalping.context import END, oi_change, structure, pressure


class MarketContextTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE samples(symbol,entry,started,received,oi,data)")
        self.ts = f.START+1000
        self.at = f.START+1800

    def insert(self, age, oi=.01, partial=False, **kwargs):
        data = dict(flow=.2,book=.3,rate=0,settlement=self.at+3600,sweep=1,brk=1)
        data.update(kwargs)
        self.db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?)",
                        ("ADA",self.at,self.ts-age-2,self.ts-age,oi,None if partial else json.dumps(data)))

    def check(self, side=1):
        return classify(self.db,"ADA",self.ts,self.at,side)

    def test_clock_and_expiry(self):
        self.insert(-1)
        self.insert(0)
        self.insert(101)
        self.assertEqual(self.check(),{})
        self.insert(30)
        self.assertTrue(self.check()["combined"])
        self.assertFalse(self.check(-1)["combined"])

    def test_funding_and_missing(self):
        self.insert(50,rate=.001)
        self.assertEqual(self.check()["failed"],["funding"])
        self.insert(10,partial=True,oi=-.01)
        self.assertFalse(self.check()["oi"])
        self.assertNotIn("combined",self.check())

    def test_paired_no_baseline_change(self):
        self.insert(10)
        r = Review(self.db)
        rows = [(self.ts,"ADA",1)]
        end = f.START+14400
        def history(symbol,finish):
            data,_ = flat(symbol,finish)
            return {t: data[f.START] for t in range(f.START,finish,f.STEP)},{}
        base = f.evaluate(rows,end,history)
        self.assertEqual(base,f.evaluate(rows,end,history,observer=r.record))
        self.assertEqual(r.summary()["groups"]["combined_accepted"]["n"],1)

    def test_oi_exact_times(self):
        self.assertEqual(END,f.END)
        values = [dict(symbol="BTCUSDT",timestamp=(self.at-age)*1000,sumOpenInterest=q)
                  for age,q in ((1800,120),(5400,100),(900,50))]
        self.assertAlmostEqual(oi_change(values,self.at),.2)
        with self.assertRaises(KeyError):
            oi_change(values[1:],self.at)

    def test_sweep_and_closed_candle_only(self):
        bars = [dict(time=i*300000,high=11,low=9,close=10) for i in range(10)]
        bars[7]["low"]=8
        bars[8].update(high=13,close=12)
        bars[9].update(low=1,close=2)
        self.assertEqual(structure(bars,2701),(1,1))

    def test_pressure(self):
        book=dict(T=999,bids=[[10,3]]*5,asks=[[11,1]]*5)
        trades=[dict(time=990,isBuyerMaker=False,qty=3,fillId=i) for i in range(3)]
        self.assertEqual(pressure(trades,book,1000),(.5,1.))
        with self.assertRaises(ValueError):
            pressure(trades,book,9000)

    @override_settings(MODE="live")
    def test_no_live(self):
        with self.assertRaises(CommandError):
            Command().handle()
