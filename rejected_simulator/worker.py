import os
import signal
import time
from collections import defaultdict
from pathlib import Path
from threading import Event

from market import process, contracts
from report import publish
from source import ingest
from store import database, marker, cleanup, pending

stop=Event()


def cycle(db,folder):
    now=int(time.time())
    errors=[]
    try:
        contracts(db,now)
    except Exception as exc:
        errors.append("limits:"+type(exc).__name__)
    ingest(db,now)
    if now-marker(db,"cleanup")>=86400:
        with db:
            cleanup(db,now)
    groups=defaultdict(list)
    for row in pending(db,now):
        groups[row["symbol"]].append(row)
    for symbol,group in groups.items():
        if stop.is_set():
            return
        try:
            missing=process(db,symbol,group,now)
            if missing:
                errors.append(f"{symbol}:missing={missing}")
        except Exception as exc:
            errors.append(symbol+":"+type(exc).__name__)
    summary=publish(db,folder,now,errors)
    print(os.environ["ACCOUNT"],summary["utc"],summary["estados"],
          "60m",summary["horizontes"][60]["individual"],errors,flush=True)


if __name__=="__main__":
    signal.signal(signal.SIGTERM,lambda *_:stop.set())
    folder=Path("/out")
    db=database(folder)
    failures=0
    while not stop.is_set():
        try:
            cycle(db,folder)
            failures=0
        except Exception as exc:
            failures+=1
            print("cycle error",type(exc).__name__,getattr(exc,"pgcode",None),flush=True)
            if failures>=5:
                raise SystemExit(1)
        stop.wait(60 if not failures else 20)
    db.close()
