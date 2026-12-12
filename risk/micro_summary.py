"""Read only the credential-free shadow aggregate, never mix its PnL with account results."""
import json
from pathlib import Path
import time

from django.conf import settings


def micro_summary(detail=False):
    if settings.MODE != "demo":
        return ""
    title = "🔬 <b>Micro · SIMULACIÓN · últimas 24 h</b>"
    try:
        data = json.loads((Path(settings.BASE_DIR)/"tmp"/"micro"/"summary.json").read_text())
        if not 0 <= time.time()*1000-data["last_event"] < 150000:
            return title+"\nDatos desactualizados"
        counts = data["counts"]
        lines = [title, f'{counts.get("signal",0)} barridos · {data["filtered"]} pasan filtros',
                 f'Maker {counts.get("maker_fills",0)} · Taker {counts.get("taker_fills",0)} · '
                 f'Sin ejecución maker {counts.get("expired",0)+counts.get("post_rejected",0)}']
        if detail:
            lines.append(f'Mínimos rechazados por método {counts.get("minimum",0)}')
            for row in data["overall"]:
                group = "Filtradas" if row["cohort"]=="filtered" else "Todas"
                horizon = {"10":"10 s","30":"30 s","60":"60 s","flow":"flujo"}[row["horizon"]]
                method = {"maker":"Maker","taker":"Taker"}[row["method"]]
                lines.append(f'{group} · {method} · {horizon} · n={int(row["n"])} · '
                             f'{float(row["avg_bp"]):+.2f} pb')
            lines.append("Media por operación con comisiones, antes de funding. Salidas alternativas.")
        else:
            lines.append("Detalle por plazo en /micro")
        return "\n".join(lines)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return title+"\nSin datos disponibles" if detail else ""
