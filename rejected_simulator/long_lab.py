"""Read-only research on emitted LONG signals. All timestamps are UTC seconds."""
import json
import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from engine import iso, portfolio
from market import public

DAY = 86400
STEP = 900
SYMBOLS = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ENAUSDT", "ZECUSDT"}
TREND = {"carry+trend", "smc+trend", "carry+smc+trend"}
RULES = ("london_base", "london_adaptive", "ny_base", "ny_adaptive", "asia_meanrev", "asia_bounce")


def context(bars, ts):
    # The candle starting at the signal boundary is still forming.
    end = ts // STEP * STEP
    return [bars[t] for t in range(end - 24 * STEP, end, STEP)]


def rules(r, markets):
    symbol = r["symbol"]
    if symbol not in SYMBOLS or not 0 < r["score"] <= 1:
        return []
    score = r["score"]
    session = r["session"]
    if session in ("london", "ny") and r["modules"] in TREND:
        target = .40 if session == "london" else .30
        if score >= target:
            return [session+"_base", session+"_adaptive"]
        if score < target * .70 - 1e-10:
            return []
        asset, btc = (context(markets[s], r["ts"]) for s in (symbol, "BTCUSDT"))
        # Restore half the penalty at +0.5% and all at +1% over six hours.
        strength = min(v[-1][3] / v[0][0] - 1 for v in (asset, btc))
        factor = .70 + .30 * min(1., max(0., strength / .01))
        return [session+"_adaptive"] if score * factor / .70 >= target - 1e-10 else []
    if r["session"] != "asia" or r["modules"] != "meanrev+trend" or score < .20:
        return []
    asset = context(markets[symbol], r["ts"])
    btc = context(markets["BTCUSDT"], r["ts"])
    floor = min(v[2] for v in asset[:-1])
    high = max(v[1] for v in asset[:-1])
    o, _, low, close = asset[-1]
    result = ["asia_meanrev"]
    if (high > floor and abs(btc[-1][3]/btc[0][0]-1) <= .01
            and low <= floor * 1.002 and close > max(o, floor)
            and close <= floor + .35 * (high - floor)):
        result.append("asia_bounce")
    return result


def evaluate(rows, markets, equity, horizons=(15, 30, 60)):
    groups = defaultdict(list)
    missing = set()
    for row in rows:
        try:
            labels = rules(row, markets)
        except KeyError:
            missing.add(row["id"])
            continue
        for name in labels:
            groups[name, row["minutes"]].append(row)
    result = {}
    for name in RULES:
        result[name] = {}
        for m in horizons:
            group = sorted(groups[name, m], key=lambda x:(x["entry"], x["ts"], x["id"]))
            avg = round(10000 * sum(x["net"] for x in group)/len(group),3) if group else None
            result[name][m] = dict(senales=len(group), media_individual_pb=avg,
                                   **portfolio(group, equity))
    return dict(sin_contexto=len(missing), escenarios=result)


def refresh(cache, symbol, targets):
    if symbol not in SYMBOLS:
        raise ValueError("unexpected symbol")
    bars = {t:(o,h,l,c) for t,o,h,l,c in cache.execute(
        "SELECT t,o,h,l,c FROM candles WHERE symbol=?", (symbol,))}
    gaps = sorted(targets - bars.keys())
    while gaps:
        a, b = gaps[0], min(gaps[-1], gaps[0] + 959 * STEP)
        quotes = public("v3/quote/klines", symbol=symbol[:-4]+"-USDT", interval="15m",
                        startTime=a*1000, endTime=(b+STEP)*1000-1, limit=1000)
        new = {}
        for q in quotes:
            t = int(q["time"]) // 1000
            v = tuple(float(q[k]) for k in ("open","high","low","close"))
            o,h,l,c = v
            if a <= t <= b and t % STEP == 0 and 0 < l <= min(o,c) <= max(o,c) <= h and math.isfinite(h):
                new[t] = v
        with cache:
            cache.executemany("INSERT OR REPLACE INTO candles VALUES(?,?,?,?,?,?)",
                              [(symbol,t,*v) for t,v in new.items()])
        bars.update(new)
        gaps = [t for t in gaps if t > b]
    return bars


def cycle(db, cache, now):
    db.execute("BEGIN")
    try:
        state = dict(db.execute("SELECT name,value FROM cursor_state"))
        if now-state["ingested"] > 300 or state["equity"] <= 0:
            raise ValueError("stale or unavailable ledger")
        rows = db.execute("""SELECT s.*,o.* FROM classified s JOIN outcomes o USING(id)
            WHERE s.strategy='alloc_long' AND s.ts>=? AND s.ts<?
            AND s.status NOT IN ('orden_real','incierta')""",(now-30*DAY,now)).fetchall()
    finally:
        db.rollback()
    required = defaultdict(set)
    for r in rows:
        if r["symbol"] not in SYMBOLS or r["session"] not in ("london","asia","ny"):
            continue
        end = r["ts"] // STEP * STEP
        for s in (r["symbol"], "BTCUSDT"):
            required[s].update(range(end-24*STEP,end,STEP))
    markets = {s:refresh(cache,s,t) for s,t in required.items()}
    with cache:
        cache.execute("DELETE FROM candles WHERE t<?",(now-32*DAY,))
    result = evaluate(rows, markets, state["equity"]/1e8)
    return dict(utc=iso(now), desde=iso(min((r["ts"] for r in rows),default=now)) if rows else None,
                observadas=len({r["id"] for r in rows}), errores=["contexto"] if result["sin_contexto"] else [],
                **result)


if __name__ == "__main__":
    db = sqlite3.connect("file:/ledger/ledger.sqlite?mode=ro",uri=True,timeout=10)
    db.row_factory = sqlite3.Row
    cache = sqlite3.connect("/out/context.sqlite")
    cache.execute("CREATE TABLE IF NOT EXISTS candles(symbol,t,o,h,l,c,PRIMARY KEY(symbol,t))")
    while True:
        try:
            report = cycle(db, cache, int(time.time()))
            temp = Path("/out/status.tmp")
            temp.write_text(json.dumps(report,indent=2))
            temp.replace("/out/status.json")
            print(report["utc"], report["observadas"], report["errores"], flush=True)
        except Exception as exc:
            print("long research unavailable", type(exc).__name__, flush=True)
            time.sleep(45)
            continue
        time.sleep(120)
