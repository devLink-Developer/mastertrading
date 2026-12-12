"""Read-only summary of paired, completed opportunities."""
import json
import sqlite3
import time
from collections import Counter, defaultdict
from statistics import mean


def summarize(events):
    counts = Counter()
    groups = defaultdict(list)
    signals = {}
    exits = defaultdict(list)
    health = None
    for row in events:
        kind = row["kind"]
        counts[kind] += 1
        if kind=="health":
            health = row
        if "symbol" not in row:
            continue
        key = row["symbol"], row["start"]
        if kind=="signal":
            signals[key] = row
        if kind=="fill":
            counts[row["method"]+"_fills"] += 1
        if kind=="exit":
            exits[key, row["method"]].append(row)
    for (key, method), batch in exits.items():
        if key not in signals or len(batch)!=4:
            continue
        for row in batch:
            for cohort in (["all","filtered"] if row["filtered"] else ["all"]):
                tag = (cohort,row["symbol"],"long" if row["side"]==1 else "short",
                       method,row["horizon"])
                groups[tag].append(row)
    metrics = []
    for key, batch in sorted(groups.items()):
        net = mean(r["net_bp"] for r in batch)
        stress = mean(r["stress_bp"] for r in batch)
        label = "insufficient" if len(batch)<50 else ("discard" if stress<=0 else "review")
        metrics.append(dict(group=key,n=len(batch),net_bp=round(net,3),
                            stress_bp=round(stress,3),status=label))
    return dict(latest_health=health,counts=counts,filtered=sum(r["filtered"] for r in signals.values()),
                performance=metrics)


if __name__=="__main__":
    with sqlite3.connect("file:/data/micro.sqlite?mode=ro",uri=True) as db:
        rows = db.execute("SELECT payload FROM events WHERE ts>=? ORDER BY ts,rowid",
                          (int(time.time()*1000)-86400000,))
        print(json.dumps(summarize(json.loads(r[0]) for r in rows),indent=2))
