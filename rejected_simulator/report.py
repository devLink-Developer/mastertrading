import csv
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from engine import HORIZONS
from engine import portfolio, iso
from store import marker, DAY, GRACE


def metrics(group):
    return {"n":len(group),"positivas":sum(r["net"]>0 for r in group),
            "media_pb":round(10000*sum(r["net"] for r in group)/len(group),3) if group else None}


def report(db, now, hours=24):
    start=now-hours*3600
    rows=db.execute("""SELECT *,CASE WHEN ts>? THEN 'pendiente' ELSE status END AS estado
                      FROM classified WHERE ts>=? ORDER BY ts,id""",(now-GRACE,start)).fetchall()
    counts=Counter(r["estado"] for r in rows)
    reasons=Counter((r["confirmed"] or r["status"]) if r["status"]!="sin_orden"
                    else "estimado:"+r["inferred"] for r in rows
                    if r["estado"] in ("sin_orden","rechazo_registrado","rechazo_exchange"))
    equity=marker(db,"equity")/1e8
    summary=dict(cuenta=os.getenv("ACCOUNT"),utc=iso(now),horas=hours,
                 ultima_lectura=iso(marker(db,"ingested")),direccionales=len(rows),
                 estados=dict(counts),motivos=dict(reasons),horizontes={})
    for minutes in HORIZONS:
        done=db.execute("""SELECT s.*,o.* FROM classified s JOIN outcomes o ON o.id=s.id
                        WHERE s.ts>=? AND o.minutes=? AND s.status NOT IN ('orden_real','incierta')
                        ORDER BY s.entry,s.ts,s.id""",(start,minutes)).fetchall()
        grouped=defaultdict(list)
        for r in done:
            if r["status"]=="modulo":
                grouped["componente:"+r["strategy"]].append(r)
                continue
            for field in ("symbol","session","modules","status","strategy"):
                grouped[field+":"+str(r[field])].append(r)
            grouped["principales"].append(r)
        primary=grouped["principales"]
        eligible=sum(r["estado"] not in ("modulo","orden_real","incierta","pendiente")
                     for r in rows)
        summary["horizontes"][minutes]=dict(
            pendientes=eligible-len(primary),individual=metrics(primary),
            cartera=portfolio(primary,equity),
            carteras_por_origen={src:portfolio([r for r in primary if r["source"]==src],equity)
                                 for src in sorted({r["source"] for r in primary})},
            grupos={k:metrics(v) for k,v in grouped.items() if k!="principales"})
        if minutes == 60:
            mixes, modules = defaultdict(list), defaultdict(list)
            for r in done:
                if r["status"] == "modulo":
                    modules[r["modules"]].append(r)
                else:
                    key = "microvol" if r["source"] == "microvol" else r["modules"]
                    mixes[key].append(r)
            def scenarios(groups):
                return {key:dict(senales=len(items), **portfolio(items,equity))
                        for key,items in sorted(groups.items())}
            summary["estrategias_60m"] = dict(combinaciones=scenarios(mixes),
                                               componentes=scenarios(modules))
    return summary


def publish(db,folder,now,errors):
    summary=report(db,now)
    summary["errores"]=errors
    temp=folder/"status.tmp"
    temp.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    temp.replace(folder/"status.json")
    if os.getenv("REPORT_DIR"):
        path=Path(os.environ["REPORT_DIR"])
        snapshot={key:summary[key] for key in ("cuenta","utc","horas","estados",
                                               "estrategias_60m","errores")}
        snapshot["resumen"]={k:summary["horizontes"][60][k]
                             for k in ("pendientes","individual","cartera")}
        tmp=path/"summary.tmp"
        tmp.write_text(json.dumps(snapshot),encoding="utf-8")
        tmp.replace(path/"summary.json")
    return summary


def export(db,hours):
    # One row per signal/horizon. Never attribute a virtual return to a real order.
    query="""SELECT CASE WHEN s.ts>? THEN 'pendiente' ELSE s.status END AS estado_al_corte, s.*, o.minutes,o.price,o.exit_ts,o.fill,o.reason,o.gross,o.carry,
             o.costs,o.net,o.stress FROM classified s LEFT JOIN outcomes o ON o.id=s.id
             AND s.status NOT IN ('orden_real','incierta') WHERE ts>=? ORDER BY ts,s.id,minutes"""
    now=int(time.time())
    cur=db.execute(query,(now-GRACE,now-hours*3600))
    w=csv.writer(sys.stdout)
    w.writerow([c[0] for c in cur.description])
    w.writerows(cur)


if __name__=="__main__":
    db=sqlite3.connect("file:/out/ledger.sqlite?mode=ro",uri=True)
    db.row_factory=sqlite3.Row
    h=int(sys.argv[1]) if len(sys.argv)>1 else 24
    if "--csv" in sys.argv:
        export(db,h)
    else:
        print(json.dumps(report(db,int(time.time()),h),indent=2,ensure_ascii=False))
