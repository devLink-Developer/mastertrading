from unittest import TestCase
from micro_scalping.engine import features, Market, Trial, size


class TestReplay(TestCase):
    def setUp(self):
        self.rows = []
        self.trial = Trial("XRP", 10000, .78, .781, dict(side=1), self.rows.append)

    def test_reclaim(self):
        ticks = [(100000, .76, 2), (150000, .82, -2), (355000, .75, -1), (359900,.77, 4)]
        signal = features(ticks,360000,.4,.77,.771)
        self.assertTrue(signal["filtered"])
        self.assertEqual(signal["side"], 1)
        self.assertFalse(features(ticks,360000,-.3,.77,.771)["filtered"])
        self.assertIsNone(features(ticks,365000,.4,.77,.771))
        short = [(t,1.6-p,-q) for t,p,q in ticks]
        self.assertEqual(features(short,360000,-.4,.829,.83)["side"],-1)

    def test_touch_and_late_fill(self):
        x = self.trial
        x.book(10100,.78,.781,0,0)
        self.assertFalse(x.open)
        x.book(10200,.78,.781,0,0)
        x.tick(11000,.78,-10)
        x.tick(13001,.779,-10)
        x.book(13100,.78,.781,0,0)
        self.assertEqual(list(x.open), ["taker"])
        self.assertEqual(self.rows[-1]["kind"], "expired")

    def test_fills_and_exits(self):
        x = self.trial
        x.book(10200,.78,.781,0,0)
        x.tick(10400,.779,-10)
        x.book(20500,.781,.782,-.3,-1)
        exits = [r for r in self.rows if r["kind"]=="exit"]
        self.assertEqual(len(exits),4)
        self.assertAlmostEqual(exits[0]["net_bp"], -10)
        self.assertGreater(exits[-1]["net_bp"],0)
        x.book(70500,.78,.781,0,0)
        self.assertFalse(x.open)

    def test_post_only_and_minimum(self):
        self.trial.book(10500,.779,.78,0,0)
        self.assertEqual(self.rows[-1]["kind"],"post_rejected")
        self.assertEqual(size("XRP",.90),0)

    def test_duplicate_trade_stale_and_gap(self):
        m = Market("XRP",self.rows.append)
        row = dict(T=9999, t="12", p=.78, q=6, m=True)
        m.tick(row,10000)
        m.tick(row,10001)
        m.tick(dict(row,t="13"),15000)
        self.assertEqual(len(m.trades),1)
        self.assertEqual(m.trades[0][2],-6)
        data = dict(bids=[[.78,50]],asks=[[.781,60]])
        m.book(data,10000,10000)
        with self.assertRaises(ValueError):
            m.book(data,16000,16000)
