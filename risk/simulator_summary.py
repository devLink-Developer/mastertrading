"""Read only the local account's aggregate snapshot. No network access."""
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parents[1] / "reports/rejected/summary.json"
LABELS = {"carry":"Carry", "meanrev":"Reversión", "trend":"Tendencia",
          "smc":"SMC", "grid":"Grid", "microvol":"Microvolatilidad", "alloc":"Selector"}
TITLE = "🧪 <b>Simulación · 24 h · hasta 60 min</b>"


def result(row):
    if not row["operaciones"]:
        if row["descartes"].get("minimo",0):
            return "sin operar por mínimo"
        return "sin operaciones"
    value = row["neto_usdt"]
    icon = "🟢" if value > 0 else "🔴" if value < 0 else "⚪"
    return f'{icon} {value:+.6f} USDT · {row["operaciones"]} op.'


def render(data, alias, now):
    if not alias or data["cuenta"] != alias or data["horas"] != 24:
        raise ValueError("invalid account or window")
    stamp = datetime.fromisoformat(data["utc"])
    if not -30 <= (now-stamp).total_seconds() <= 300:
        return [TITLE, "🕓 Datos desactualizados. Se omiten importes."]
    states = data["estados"]
    confirmed = sum(states.get(k,0) for k in ("rechazo_registrado","rechazo_exchange"))
    summary = data["resumen"]
    lines = [TITLE,
             f'Rechazos confirmados {confirmed} · Sin orden {states.get("sin_orden",0)}',
             f'Evaluadas {summary["individual"]["n"]} · Pendientes {summary["pendientes"]}']
    if data["errores"]:
        lines.append("⚠️ Datos parciales. Hay consultas en reintento.")
    lines.append("Cartera conjunta · " + result(summary["cartera"]))
    for key, title in (("combinaciones","Descartadas y sin orden"),
                       ("componentes","Módulos aislados · solo referencia")):
        groups = data["estrategias_60m"][key]
        if not groups:
            continue
        lines.append("<b>"+title+"</b>")
        for group, row in sorted(groups.items(),key=lambda it:-it[1]["senales"]):
            name = " + ".join(escape(LABELS.get(k,k)) for k in group.split("+"))
            lines.append(f'{name} ({row["senales"]}) · {result(row)}')
    lines.append("<i>Señales entre paréntesis. Netos simulados independientes. No sumar.</i>")
    return lines


def append_simulation(message, alias, path=SNAPSHOT, now=None):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        lines = render(data, alias, now or datetime.now(timezone.utc))
    except (OSError,ValueError,KeyError,IndexError,TypeError,AttributeError,OverflowError,RecursionError):
        lines = [TITLE, "Resumen temporalmente no disponible."]
    block = message + "\n"
    for line in lines:
        if len((block+"\n"+line).encode("utf-16-le")) > 2*3950:
            break
        block += "\n" + line
    else:
        return block
    note = "\n… Resumen abreviado. Los escenarios no se suman."
    return block+note if len((block+note).encode("utf-16-le")) <= 2*4096 else message
