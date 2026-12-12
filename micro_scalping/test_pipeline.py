from unittest import TestCase
from micro_scalping.engine import Market
from micro_scalping.report import summarize


class PipelineTests(TestCase):
    def test_full_cycle(self):
        rows = []
        m = Market("XRP", rows.append)
        base = 600000
        quotes = dict(bids=[[.77, 400]],asks=[[.771, 50]])
        for delta in range(0, 423000, 500):
            now = base + delta
            if delta in (100000,150000,355000,359500,361000):
                price = {100000:.76,150000:.82,355000:.75,359500:.77,361000:.769}[delta]
                m.tick(dict(T=now,t=now,p=price,q=4 if delta==359500 else 1,
                            m=delta in (355000,361000)),now+200)
            m.book(quotes,now,now+200)
        stats = summarize(rows)
        self.assertEqual(stats["filtered"],1)
        self.assertEqual(stats["counts"]["exit"],8)
        self.assertEqual(stats["counts"]["maker_fills"],1)
        self.assertEqual(stats["counts"]["taker_fills"],1)
        self.assertEqual(len(stats["performance"]),16)
        self.assertTrue(all(r["net_bp"]<0 for r in stats["performance"]))

    def test_exclude_interrupted_outcomes(self):
        rows = [dict(symbol="XRP",start=1,kind="signal",filtered=False),
                dict(symbol="XRP",start=1,kind="exit",method="maker")]
        self.assertFalse(summarize(rows)["performance"])
