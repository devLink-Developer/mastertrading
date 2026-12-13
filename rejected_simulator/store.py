"""Persistent per-account ledger. A successful batch commits its cursor with its rows."""
import re
import sqlite3
from pathlib import Path

from engine import HORIZONS, next_open, profile_reason, simulate

START = 1797121020  # 2026-12-13 00:17 UTC
GRACE = 420  # 300s signal TTL plus two cycles
DAY = 86400


def database(folder):
    db = sqlite3.connect(Path(folder) / "ledger.sqlite", timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript("""
    PRAGMA journal_mode=WAL;
    PRAGMA foreign_keys=ON;
    CREATE TABLE IF NOT EXISTS cursor_state(name TEXT PRIMARY KEY, value INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS signals(
        id INTEGER PRIMARY KEY, ts INTEGER, entry INTEGER, symbol TEXT, strategy TEXT,
        side INTEGER, session TEXT, score REAL, modules TEXT, inferred TEXT, source TEXT,
        precision INTEGER, min_qty REAL, min_cost REAL);
    CREATE INDEX IF NOT EXISTS by_time ON signals(ts);
    CREATE INDEX IF NOT EXISTS by_symbol ON signals(symbol,ts);
    CREATE TABLE IF NOT EXISTS evidence(id INTEGER PRIMARY KEY, reason TEXT);
    CREATE TABLE IF NOT EXISTS orders(id INTEGER PRIMARY KEY, ts INTEGER, symbol TEXT,
        origin INTEGER, status TEXT, uncertain INTEGER);
    CREATE INDEX IF NOT EXISTS real_signal ON orders(origin);
    CREATE INDEX IF NOT EXISTS uncertain_time ON orders(symbol,ts) WHERE uncertain=1;
    CREATE TABLE IF NOT EXISTS todo(id INTEGER REFERENCES signals(id) ON DELETE CASCADE,
        minutes INTEGER, due INTEGER, PRIMARY KEY(id,minutes));
    CREATE INDEX IF NOT EXISTS by_due ON todo(due);
    CREATE TABLE IF NOT EXISTS outcomes(
        id INTEGER REFERENCES signals(id) ON DELETE CASCADE, minutes INTEGER,
        price REAL, exit_ts INTEGER, fill REAL, reason TEXT, gross REAL, carry REAL,
        costs REAL, net REAL, stress REAL, PRIMARY KEY(id,minutes));
    CREATE TABLE IF NOT EXISTS bars(symbol TEXT, ts INTEGER, o REAL, h REAL, l REAL, c REAL,
        PRIMARY KEY(symbol,ts));
    CREATE TABLE IF NOT EXISTS funding(symbol TEXT, ts INTEGER, rate REAL, mark REAL,
        PRIMARY KEY(symbol,ts));
    CREATE TABLE IF NOT EXISTS limits(symbol TEXT PRIMARY KEY, precision INTEGER,
        min_qty REAL, min_cost REAL);
    CREATE VIEW IF NOT EXISTS classified AS
    SELECT s.*,
      CASE WHEN EXISTS(SELECT 1 FROM orders o WHERE o.origin=s.id AND o.status!='rejected')
           THEN 'orden_real'
           WHEN EXISTS(SELECT 1 FROM orders o WHERE o.origin=s.id AND o.status='rejected')
           THEN 'rechazo_exchange'
           WHEN e.id IS NOT NULL THEN 'rechazo_registrado'
           WHEN s.source='modulo' THEN 'modulo'
           WHEN EXISTS(SELECT 1 FROM orders o WHERE o.symbol=s.symbol AND o.uncertain=1
                       AND o.ts BETWEEN s.ts AND s.ts+420) THEN 'incierta'
           ELSE 'sin_orden' END AS status, e.reason AS confirmed
    FROM signals s LEFT JOIN evidence e ON e.id=s.id;
    """)
    return db


def marker(db, key, default=0):
    r = db.execute("SELECT value FROM cursor_state WHERE name=?", (key,)).fetchone()
    return r[0] if r else default


def mark(db, key, value):
    db.execute("INSERT OR REPLACE INTO cursor_state VALUES(?,?)", (key, value))


def record(db, raw, config, limits):
    sid, ts, symbol, strategy, session, score, mods = raw
    if ts < START or not strategy.endswith(("_long", "_short")):
        return
    side = 1 if strategy.endswith("_long") else -1
    source = ("allocator" if strategy.startswith("alloc_") else
              "microvol" if strategy.startswith("mod_microvol_") else "modulo")
    modules = "+".join(sorted(set(mods))) or strategy.removeprefix("mod_").rsplit("_",1)[0]
    reason = profile_reason(symbol, strategy, session, score, modules, config)
    inserted = db.execute("INSERT OR IGNORE INTO signals VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (sid, ts, next_open(ts), symbol, strategy, side, session, score, modules,
                reason, source, *limits.get(symbol, (None, None, None))))
    if inserted.rowcount:
        db.executemany("INSERT INTO todo VALUES(?,?,?)",
                       [(sid,m,next_open(ts)+60*m+120) for m in HORIZONS])


def order(db, row):
    oid, ts, symbol, corr, status = row
    matched = re.fullmatch(r"(\d+)-" + re.escape(symbol), corr or "")
    db.execute("INSERT OR REPLACE INTO orders VALUES(?,?,?,?,?,?)",
               (oid, ts, symbol, int(matched[1]) if matched else None, status, int(not matched)))


def pending(db, now):
    # Settle each horizon independently. Late evidence also reclassifies completed outcomes.
    return db.execute("""
        SELECT s.id,s.symbol,s.entry,s.side,q.minutes FROM todo q
        JOIN classified s ON s.id=q.id WHERE q.due<=? AND s.ts<=?
        AND s.status NOT IN ('orden_real','incierta') ORDER BY q.due,s.id
    """, (now,now-GRACE)).fetchall()


def settle(db, requests, bars, funding):
    missing = 0
    for sid, _, entry, side, m in requests:
        try:
            result = simulate(bars, funding, entry, side, m)
        except KeyError:
            missing += 1
            continue
        db.execute("INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   (sid, m, *result))
        db.execute("DELETE FROM todo WHERE id=? AND minutes=?", (sid,m))
    return missing


def cleanup(db, now):
    for table in ("bars", "funding"):
        db.execute(f"DELETE FROM {table} WHERE ts<?", (now-3*DAY,))
    db.execute("DELETE FROM signals WHERE ts<?", (now-180*DAY,))
    db.execute("DELETE FROM orders WHERE ts<?", (now-181*DAY,))
    db.execute("DELETE FROM evidence WHERE id < (SELECT min(id) FROM signals)")
    mark(db, "cleanup", now)
