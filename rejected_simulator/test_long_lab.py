import unittest
from long_lab import STEP, evaluate, rules


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.markets = {sym:{i*STEP:(100,103,99,101.5) for i in range(24)}
                        for sym in ("BTCUSDT","DOGEUSDT")}
        self.row = dict(ts=24*STEP+25, symbol="DOGEUSDT", session="london",
                        modules="carry+trend",score=.29)

    def test_both_markets_and_closed_bars(self):
        self.assertEqual(rules(self.row,self.markets),["london_adaptive"])
        btc = self.markets["BTCUSDT"]
        btc[24*STEP] = (101,102,80,81)
        self.assertEqual(rules(self.row,self.markets),["london_adaptive"])
        btc[23*STEP] = (101,102,80,99)
        self.assertFalse(rules(self.row,self.markets))
        self.assertEqual(len(rules(dict(self.row,score=.4),self.markets)),2)

    def test_asia(self):
        row = dict(self.row, session="asia",modules="meanrev+trend",score=.21)
        self.assertEqual(rules(row,self.markets),["asia_meanrev"])
        self.markets["BTCUSDT"][23*STEP]=(101,102,98,100)
        self.markets["DOGEUSDT"][23*STEP]=(99.2,100,98.9,99.7)
        self.assertEqual(rules(row,self.markets),["asia_meanrev","asia_bounce"])
        self.assertFalse(rules(dict(row,score=.19),self.markets))
        self.assertFalse(rules(dict(row,symbol="ADAUSDT"),self.markets))

    def test_gaps_and_repeated_signals(self):
        row = dict(self.row,id=1,entry=24*STEP+60,minutes=30,precision=1,min_qty=.1,
                   min_cost=2.,price=1.,net=.01,stress=.009)
        self.assertEqual(evaluate([row],{},10)["sin_contexto"],1)
        result=evaluate([row,dict(row,id=2)],self.markets,10)["escenarios"]
        self.assertEqual(result["london_adaptive"][30]["operaciones"],1)
        self.assertEqual(result["london_base"][30]["operaciones"],0)
        self.assertEqual(result["london_adaptive"][30]["neto_usdt"],.025)
