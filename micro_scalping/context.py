"""Time-stamped, credential-free DEMO context for the paired forward test."""
from concurrent.futures import ThreadPoolExecutor
import json
from math import isfinite
import os
from pathlib import Path
import sqlite3
import time
from urllib.parse import urlencode
from urllib.request import urlopen

SYMBOLS = "BTC ETH XRP SOL DOGE ADA ENA LINK".split()
BING = "https://open-api.bingx.com/openApi/swap/"
OI = "https://fapi.binance.com/futures/data/openInterestHist"
END = 1800662400  # 2027-01-23 00:00 UTC
DB = Path("/out/market.sqlite")


def get(url, **params):
    with urlopen(url+"?"+urlencode(params),timeout=6) as response:
        obj = json.load(response)
    if url == OI:
        return obj
    if obj["code"] != 0:
        raise ValueError(obj["code"])
    return obj["data"]


def positive(x):
    value = float(x)
    if not (isfinite(value) and value>0):
        raise ValueError("invalid quote")
    return value


def oi_change(rows, entry):
    oi = {int(r["timestamp"]):positive(r["sumOpenInterest"]) for r in rows
          if r["symbol"]=="BTCUSDT"}
    return oi[(entry-1800)*1000]/oi[(entry-5400)*1000]-1


def structure(rows, now):
    # Only completed 5-minute candles, evaluated at the time of collection.
    boundary = int(now)//300*300
    prices = {int(r["time"])//1000:tuple(positive(r[k]) for k in ("high","low","close"))
              for r in rows if int(r["time"])//1000 < boundary}
    bars = [prices[t] for t in range(boundary-9*300,boundary,300)]
    if not all(lo<=c<=hi for hi,lo,c in bars):
        raise ValueError("invalid candle")
    sweeps = set()
    for i in range(5,8):
        hi,lo,c = bars[i]
        top = max(x[0] for x in bars[i-5:i])
        floor = min(x[1] for x in bars[i-5:i])
        if floor<c<top and (hi>top)!=(lo<floor):
            sweeps.add(1 if lo<floor else -1)
    c = bars[-1][2]
    return (next(iter(sweeps)) if len(sweeps)==1 else 0,
            int(c>bars[-2][0])-int(c<bars[-2][1]))


def pressure(trades, depth, now_ms):
    if not 0<=now_ms-int(depth["T"])<=5000:
        raise ValueError("stale book")
    bids,asks = depth["bids"][:5],depth["asks"][:5]
    if len(bids)!=5 or len(asks)!=5 or positive(bids[0][0])>=positive(asks[0][0]):
        raise ValueError("invalid book")
    b,a = [sum(positive(q) for p,q in side) for side in (bids,asks)]
    amounts = {}
    for row in trades:
        if 0<=now_ms-int(row["time"])<=30000:
            if not isinstance(row["isBuyerMaker"],bool):
                raise ValueError("trade direction")
            amounts[row["fillId"]] = positive(row["qty"])*(-1 if row["isBuyerMaker"] else 1)
    if len(amounts)<3:
        raise ValueError("insufficient prints")
    return (b-a)/(b+a), sum(amounts.values())/sum(map(abs,amounts.values()))


def snapshot(symbol):
    started = time.time()
    pair = symbol+"-USDT"
    candles = get(BING+"v3/quote/klines",symbol=pair,interval="5m",limit=12)
    premium = get(BING+"v2/quote/premiumIndex",symbol=pair)
    trades = get(BING+"v2/quote/trades",symbol=pair,limit=500)
    book = get(BING+"v2/quote/depth",symbol=pair,limit=5)
    now = time.time()
    if now-started>15 or int(premium["nextFundingTime"])<=now*1000:
        raise ValueError("expired quote")
    sweep,brk = structure(candles,started)
    imb,flow = pressure(trades,book,int(now*1000))
    return dict(book=imb,flow=flow,sweep=sweep,brk=brk,rate=float(premium["lastFundingRate"]),
                settlement=int(premium["nextFundingTime"])//1000)


def collect(db):
    start = time.time()
    entry = int(start)//900*900+900
    try:
        rows = get(OI,symbol="BTCUSDT",period="5m",limit=25)
        change = oi_change(rows,entry)
    except Exception as exc:
        print("Missing BTC OI",type(exc).__name__,str(exc)[:60])
        return
    complete = 0
    with ThreadPoolExecutor(3) as pool:
        futures = {s:pool.submit(snapshot,s) for s in SYMBOLS}
        for s,future in futures.items():
            try:
                data = json.dumps(future.result(),allow_nan=False)
                complete += 1
            except Exception as exc:
                data = None
                print(s,type(exc).__name__,str(exc)[:60])
            received = time.time()
            if received>=entry or received-start>45:
                continue
            db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?)",
                       (s,entry,start,received,change,data))
            if entry-start<=120:
                try:
                    ahead = oi_change(rows,entry+900)
                except KeyError:
                    pass
                else:
                    db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?)",
                               (s,entry+900,start,received,ahead,data))
            db.commit()
    print("Next entry",entry,"BTC OI change",round(change,6),"full snapshots",complete)


def main():
    if os.getenv("MODE")!="demo":
        raise SystemExit("DEMO only")
    with sqlite3.connect(DB) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS samples
                   (symbol TEXT,entry INTEGER,started REAL,received REAL,oi REAL,data TEXT,
                    PRIMARY KEY(symbol,entry,received))""")
        while time.time()<END:
            collect(db)
            time.sleep(60-time.time()%60)


if __name__=="__main__":
    main()
