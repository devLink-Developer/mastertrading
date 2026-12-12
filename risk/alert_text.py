"""Small, HTML-safe labels shared by reports, alerts and the interactive bot."""
from html import escape
from django.conf import settings

NAMES = {
    "allocator": "Selector de estrategias", "trend": "Tendencia",
    "meanrev": "Reversión a la media", "carry": "Carry", "grid": "Grid",
    "smc": "SMC", "microvol": "Microvolatilidad", "micro_scalping": "Micro · simulación",
}


def family(strategy):
    name = str(strategy or "").strip().lower().removeprefix("mod_")
    for suffix in ("_long", "_short", "_flat"):
        name = name.removesuffix(suffix)
    if name == "alloc":
        return "allocator"
    return name


def label(strategy):
    key = family(strategy)
    return escape(NAMES.get(key, key or "Sin identificar"))


def direction(strategy):
    return {"long":"LONG", "short":"SHORT", "flat":"SIN ENTRADA"}.get(
        str(strategy).lower().split("_")[-1], "SIN DIRECCIÓN")


def account(ctx=None):
    mode = str(settings.MODE).upper()
    if mode == "DEMO":
        return "Main DEMO"
    from core.exchange_runtime import get_runtime_exchange_context
    try:
        alias = (ctx or get_runtime_exchange_context()).get("account_alias") or ""
    except Exception:
        alias = ""
    return escape(f"{str(alias).title()} {mode}".strip())


def strategy_block(strategy, modules=None):
    name = label(strategy)
    active = list(dict.fromkeys(label(m) for m in modules or [] if m and label(m)!=name))
    if active:
        name += " · " + " + ".join(active)
    return "<b>Estrategia</b> " + name


def activity(counts):
    groups = {}
    for strategy,n in counts.items():
        key = family(strategy)
        if key != "allocator":
            groups[key] = groups.get(key,0) + n
    return " · ".join(f"{label(k)} {n}" for k,n in sorted(groups.items()) if n) or "Sin señales de módulos"


def badge(name):
    return ("🔵" if settings.MODE == "demo" else "🟠") + f" <b>{name}</b>"


def dot(value):
    return "🟢" if value > 0 else "🔴" if value < 0 else "⚪"
