"""Run as python -m micro_scalping.stream in a credential-free container."""
from collections import Counter
import gzip
import json
import os
import sqlite3
import time

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from .engine import Market, LIMITS

URL = "wss://open-api-swap.bingx.com/swap-market"


def milliseconds():
    return time.time_ns()//1000000


def run(db):
    def emit(event):
        db.execute("INSERT INTO events VALUES (?,?)", (milliseconds(), json.dumps(event)))
        db.commit()

    markets = {s: Market(s,emit) for s in LIMITS}
    start = last = milliseconds()
    counts = Counter()
    delays = []
    with connect(URL, open_timeout=10, close_timeout=3) as ws:
        for s in markets:
            for channel in ("trade","depth5@500ms"):
                name = s+"-USDT@"+channel
                ws.send(json.dumps(dict(id=name,reqType="sub",dataType=name)))
                time.sleep(.08)
        while True:
            raw = ws.recv(timeout=10)
            now = milliseconds()
            msg = gzip.decompress(raw).decode() if isinstance(raw,bytes) else raw
            if msg == "Ping":
                ws.send("Pong")
                continue
            obj = json.loads(msg)
            if obj.get("code") != 0:
                raise ValueError(str(obj.get("msg"))[:100])
            if not obj.get("data"):
                continue
            symbol, channel = obj["dataType"].split("@",1)
            m = markets[symbol.split("-")[0]]
            if channel == "trade":
                for row in obj["data"]:
                    m.tick(row,now)
                    counts["prints"] += 1
            elif channel == "depth5@500ms":
                t = int(obj["ts"])
                m.book(obj["data"], t, now)
                delays.append(now-t)
                counts["books"] += 1
            if now-last >= 15000:
                if any(now-x.last>10000 for x in markets.values()):
                    raise ValueError("inactive depth")
                delays.sort()
                status = dict(kind="health", uptime_s=(now-start)//1000, **counts,
                              median_ms=delays[len(delays)//2], p95_ms=delays[int(len(delays)*.95)],
                              ticks={s:len(m.trades) for s,m in markets.items()})
                emit(status)
                print(json.dumps(status))
                db.execute("DELETE FROM events WHERE ts < ?", (now-30*86400000,))
                db.commit()
                last = now
                delays.clear()
                counts.clear()


def main():
    if os.getenv("MODE") != "demo":
        raise SystemExit("requires Main DEMO")
    with sqlite3.connect("/data/micro.sqlite") as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS events (ts INTEGER, payload TEXT)")
        db.execute("CREATE INDEX IF NOT EXISTS event_time ON events(ts)")
        while True:
            try:
                run(db)
            except (OSError, ValueError, KeyError, TimeoutError, EOFError, ConnectionClosed) as e:
                print("reconnecting", type(e).__name__, str(e)[:120])
                db.execute("INSERT INTO events VALUES (?,?)",(milliseconds(),'{"kind":"reset"}'))
                db.commit()
                time.sleep(5)


if __name__=="__main__":
    main()
