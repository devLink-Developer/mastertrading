"""Restricted PostgreSQL views, never application or broker credentials."""
import os
from pathlib import Path

from store import mark, marker, order, record


def ingest(db, now):
    import psycopg2
    conn = psycopg2.connect(host="postgres", user="replay_reader",
                            dbname=os.environ["SOURCE_DB"], application_name="rejected_simulator",
                            password=Path("/run/reader").read_text().strip(),
                            connect_timeout=5, options="-c statement_timeout=12000")
    try:
        conn.set_session(readonly=True, isolation_level="REPEATABLE READ")
        with conn.cursor() as cur, db:
            cur.execute("SELECT name,value FROM replay.profile")
            config = dict(cur.fetchall())
            cur.execute("SELECT equity FROM replay.equity LIMIT 1")
            equity = float(cur.fetchone()[0])
            limits = {s:(p,q,m) for s,p,q,m in db.execute("SELECT * FROM limits")}
            for table, floor, overlap in (("signals",int(os.environ["FIRST_ID"]),256),
                                           ("orders",0,256), ("blocks",0,128)):
                cursor = marker(db,table,floor)
                cur.execute(f"SELECT * FROM replay.{table} WHERE id>%s ORDER BY id LIMIT 16000",
                            (max(floor,cursor-overlap),))
                for row in cur:
                    cursor = max(cursor,row[0])
                    if table=="signals":
                        record(db,row,config,limits)
                    elif table=="orders":
                        order(db,row)
                    elif row[1] and str(row[1]).isdigit():
                        db.execute("INSERT OR REPLACE INTO evidence VALUES(?,?)",
                                   (int(row[1]),row[2]))
                mark(db,table,cursor)
            mark(db,"ingested",now)
            mark(db,"equity",round(equity*1e8))
    finally:
        conn.close()
