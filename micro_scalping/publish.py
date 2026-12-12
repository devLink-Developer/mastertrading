"""Publish aggregate counts only. The live observer keeps exclusive write access to SQLite."""
import json
from pathlib import Path
import sqlite3
import time
from micro_scalping.benchmark import dashboard


def publish():
    now = int(time.time()*1000)
    with sqlite3.connect("file:/data/micro.sqlite?mode=ro",uri=True) as db:
        rows = db.execute("SELECT ts,payload FROM events WHERE ts>=? ORDER BY ts,rowid",
                          (now-86400000,)).fetchall()
    if not rows:
        return
    result = dashboard([json.loads(v) for t,v in rows])
    tmp = Path("/out/summary.tmp")
    tmp.write_text(json.dumps(dict(last_event=rows[-1][0],counts=result["counts"],
                                   filtered=result["filtered"],overall=result["overall"])))
    tmp.replace("/out/summary.json")


if __name__ == "__main__":
    while True:
        try:
            publish()
        except (sqlite3.Error, OSError, ValueError) as exc:
            print(type(exc).__name__)
        time.sleep(60)
