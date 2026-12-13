"""Public BingX market data only. No authenticated endpoints."""
import json
import math
import random
import re
import time
from urllib.parse import urlencode
from urllib.request import urlopen

from store import DAY, marker, mark, settle

BASE = "https://open-api.bingx.com/openApi/swap/"


def public(endpoint, **params):
    if endpoint not in ("v2/quote/contracts","v3/quote/klines","v2/quote/fundingRate"):
        raise ValueError("unknown market endpoint")
    for attempt, delay in enumerate((1, 2, 5)):
        time.sleep(delay + random.random() * .5)
        try:
            with urlopen(BASE+endpoint+"?"+urlencode(params), timeout=9) as response:
                result = json.load(response)
            if result.get("code") != 0 or not isinstance(result.get("data"),list):
                raise ValueError("public quotes unavailable")
            return result["data"]
        except (ValueError, OSError) as exc:
            if attempt == 2 or getattr(exc,"code",None) in (403, 429):
                raise


def contracts(db, now):
    if now-marker(db,"limits") < 6*3600:
        return
    items=[]
    for r in public("v2/quote/contracts"):
        if r["symbol"].endswith("-USDT"):
            items.append((r["symbol"].replace("-",""),int(r["quantityPrecision"]),
                          float(r["tradeMinQuantity"]),float(r["tradeMinUSDT"])))
    if not items:
        raise ValueError("empty contracts")
    with db:
        db.executemany("INSERT OR REPLACE INTO limits VALUES(?,?,?,?)",items)
        db.execute("""UPDATE signals AS s SET (precision,min_qty,min_cost)=
                      (SELECT precision,min_qty,min_cost FROM limits l WHERE l.symbol=s.symbol)
                      WHERE precision IS NULL""")
        mark(db,"limits",now)


def process(db,symbol,group,now):
    if not re.fullmatch("[A-Z0-9]+USDT",symbol):
        raise ValueError("bad symbol")
    pair = symbol[:-4]+"-USDT"
    lo = min(r[2] for r in group)
    hi = max(r[2]+60*r[4] for r in group)
    if hi > now-120:
        raise ValueError("partial bar")
    def window(table):
        return {r[1]:tuple(r[2:]) for r in db.execute(
            f"SELECT * FROM {table} WHERE symbol=? AND ts BETWEEN ? AND ?",(symbol,lo,hi))}
    bars=window("bars")
    gaps=sorted({t for _,_,entry,_,minutes in group
                 for t in range(entry,entry+minutes*60+1,60) if t not in bars})
    while gaps:
        a=gaps[0]
        b=min(hi,a+959*60)
        quotes=public("v3/quote/klines",symbol=pair,interval="1m",startTime=a*1000,
                      endTime=(b+60)*1000-1,limit=1000)
        values={}
        for q in quotes:
            t=int(q["time"])//1000
            if a<=t<=b and t%60==0:
                val=tuple(float(q[k]) for k in ("open","high","low","close"))
                if all(math.isfinite(v) and v>0 for v in val):
                    values[t]=val
        with db:
            db.executemany("INSERT OR REPLACE INTO bars VALUES(?,?,?,?,?,?)",
                           [(symbol,t,*v) for t,v in values.items()])
        bars.update(values)
        gaps=[t for t in gaps if t>b]
    # Settlements are on UTC hour boundaries. Cache only completed hours.
    key="fund:"+symbol
    if hi//3600 > marker(db,key) or lo<now-2*DAY:
        quotes=public("v2/quote/fundingRate",symbol=pair,startTime=(lo-DAY)*1000,
                      endTime=(hi+60)*1000-1,limit=1000)
        if not quotes or len(quotes)>=1000:
            raise ValueError("funding history unavailable")
        records=[(symbol,int(q["fundingTime"])//1000,float(q["fundingRate"]),
                  float(q["markPrice"])) for q in quotes]
        if any(t%60 or mark_price<=0 or not math.isfinite(rate)
               for _,t,rate,mark_price in records):
            raise ValueError("bad settlement")
        with db:
            db.executemany("INSERT OR REPLACE INTO funding VALUES(?,?,?,?)",records)
            mark(db,key,hi//3600)
    with db:
        return settle(db,group,bars,window("funding"))
