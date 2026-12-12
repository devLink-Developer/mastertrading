"""Pair decisions only with market data received strictly before the signal."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json

from .adaptive_exit import report


def classify(db, symbol, ts, at, side):
    row = db.execute("""
        SELECT received,oi,data FROM samples
        WHERE symbol=? AND entry=? AND received<? AND started>=? AND started<=received
        ORDER BY received DESC LIMIT 1
    """, (symbol,at,ts,ts-100)).fetchone()
    if not row:
        return {}
    received, change, data = row
    result = dict(oi=change>0, age_s=round(ts-received,2), btc_change_bp=round(change*1e4,3))
    if data is None:
        return result
    d = json.loads(data)
    if d["settlement"] <= ts:
        return result
    # The quoted rate is a proxy. The simulator settles actual historical funding.
    expensive = at <= d["settlement"] <= at+10800 and side*d["rate"]>.0001
    checks = dict(oi=change>0, pressure=side*d["flow"]>0 and side*d["book"]>0,
                  funding=not expensive, sweep=d["sweep"]==side, structure=d["brk"]==side)
    result.update(combined=all(checks.values()), failed=[k for k,v in checks.items() if not v])
    return result


class Review:
    def __init__(self, db):
        self.db = db
        self.first, self.last = db.execute("SELECT min(received),max(received) FROM samples").fetchone()
        self.counts = Counter()
        self.samples = defaultdict(list)
        self.failures = Counter()
        self.decisions = []

    def record(self, symbol, ts, at, side, weight, result):
        if self.first is None or ts<=self.first:
            self.counts["before_collection"] += 1
            return
        data = classify(self.db,symbol,ts,at,side)
        self.decisions.append(dict(symbol=symbol,ts=ts,entry=at,side=side,**data))
        self.failures.update(data.get("failed",[]))
        for key in ("oi","combined"):
            if key not in data:
                self.counts[key+"_missing"] += 1
                continue
            self.samples[key+"_baseline"].append((weight,result))
            self.samples[key+("_accepted" if data[key] else "_rejected")].append((weight,result))
        if "combined" in data and data["oi"]:
            self.samples["oi_on_complete_data"].append((weight,result))

    def summary(self):
        groups = {}
        for key in ("oi_baseline","oi_accepted","oi_rejected","combined_baseline",
                    "oi_on_complete_data","combined_accepted","combined_rejected"):
            batch = self.samples[key]
            stats = report(batch)
            if batch:
                stats["stress_pct"] = round(100*sum(w*r[1] for w,r in batch),4)
            groups[key] = stats
        return dict(first_received_utc=datetime.fromtimestamp(self.first,timezone.utc).isoformat()
                    if self.first else None, last_received=self.last,
                    counts=self.counts, failed_checks=self.failures, groups=groups,
                    decisions=self.decisions)
