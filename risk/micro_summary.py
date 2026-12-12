"""Read only the credential-free shadow aggregate, never mix its PnL with account results."""
import json
from pathlib import Path
import time

from django.conf import settings
from .alert_text import dot


def micro_summary(detail=False):
    if settings.MODE != "demo":
        return ""
    title = "🟣 <b>Micro · SIMULACIÓN</b> · 24 h"
    try:
        data = json.loads((Path(settings.BASE_DIR)/"tmp"/"micro"/"summary.json").read_text())
        if not 0 <= time.time()*1000-data["last_event"] < 150000:
            return title+"\n🟡 Datos desactualizados"
        counts = data["counts"]
        lines = [title,
                 f'Barridos <b>{counts.get("signal",0)}</b>  →  Filtrados <b>{data["filtered"]}</b>',
                 f'Maker {counts.get("maker_fills",0)}  ·  Taker {counts.get("taker_fills",0)}',
                 f'Maker sin ejecutar {counts.get("expired",0)+counts.get("post_rejected",0)}']
        if detail:
            lines.append(f'Rechazos por mínimo {counts.get("minimum",0)}')
            groups = {}
            for row in data["overall"]:
                group = {"filtered":"Filtradas", "all":"Todas"}[row["cohort"]]
                method = {"maker":"Maker","taker":"Taker"}[row["method"]]
                groups.setdefault((group,method),{})[row["horizon"]] = row
            for (group,method), batch in groups.items():
                lines.extend(["", f"🔹 <b>{group} · {method}</b>"])
                for key, name in (("10","10 s"), ("30","30 s"), ("60","60 s"), ("flow","Flujo")):
                    if key in batch:
                        row = batch[key]
                        value = float(row["avg_bp"])
                        lines.append(f'{dot(value)} {name}  ·  <code>{value:+.2f} pb</code>  ·  n={int(row["n"])}')
            if not groups:
                lines.append("⏳ Esperando cierres simulados")
            else:
                lines.extend(["", "<i>Promedio con comisiones, antes de funding. Cada plazo es una alternativa.</i>"])
        else:
            lines.append("Ver resultados por plazo → /micro")
        return "\n".join(lines)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return title+"\nSin datos disponibles" if detail else ""
