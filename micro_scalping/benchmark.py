"""Aggregate shadow observations. Executed inside micro with stdin, no Django access."""
from collections import Counter, defaultdict
import json
import sqlite3
from statistics import mean
import time

from micro_scalping.report import summarize


def dashboard(data):
    report = summarize(data)
    signals = {}
    attempts = Counter()
    complete = defaultdict(list)
    for row in data:
        if "symbol" not in row:
            continue
        key = row["symbol"], row["start"]
        if row["kind"] == "signal":
            signals[key] = row
        if row["kind"] == "exit":
            complete[key, row["method"]].append(row)
        if row["kind"] in ("minimum", "expired", "post_rejected", "fill"):
            attempts[row["method"]+"_"+row["kind"]] += 1
    stats = defaultdict(list)
    for (key, method), batch in complete.items():
        if key not in signals or len(batch)!=4:
            continue
        for row in batch:
            for group in (["all","filtered"] if row["filtered"] else ["all"]):
                stats[group, method, row["horizon"]].append(row["net_bp"])
    report["attempts"] = attempts
    report["by_symbol"] = report.pop("performance")
    report["overall"] = [
        dict(cohort=c, method=m, horizon=h, n=len(v), avg_bp=round(mean(v),3),
             stress_bp=round(mean(v)-4,3))
        for (c,m,h),v in sorted(stats.items())]
    return report


if __name__=="__main__":
    now = int(time.time()*1000)
    with sqlite3.connect("file:/data/micro.sqlite?mode=ro",uri=True) as db:
        records = db.execute("SELECT ts,payload FROM events WHERE ts>=? ORDER BY ts,rowid",
                             (now-86400000,)).fetchall()
    if not records:
        raise SystemExit("No observations")
    result = dashboard([json.loads(v) for t,v in records])
    result.update(begin=records[0][0], end=now, last_event=records[-1][0])
    print(json.dumps(result))
