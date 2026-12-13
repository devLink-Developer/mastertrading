"""All times UTC seconds. No clients, models or execution code imported."""
import math
from collections import Counter
from datetime import datetime, timezone

HORIZONS = (15, 30, 60)
FEE = .0005
SLIP = .0002
STRESS = .001
STOP = .012
TARGET = .008


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def next_open(ts):
    return ts // 60 * 60 + 60


def profile_reason(symbol, strategy, session, score, modules, config):
    """Inference only. A scheduled cycle might never have seen this signal."""
    if not strategy.startswith(("alloc_", "mod_microvol_")):
        return "modulo"
    if not config.get("ENABLED"):
        return "sin_orden"
    if symbol.upper() not in {s.upper() for s in config.get("ALLOWED_SYMBOLS", [])}:
        return "simbolo"
    if not session:
        return "sin_orden"
    if session not in config.get("ALLOWED_SESSIONS", []):
        return "sesion"
    allowed = [set(m.lower().replace("|", "+").split("+"))
               for m in config.get("ALLOWED_MODULE_SETS", [])]
    if set(modules.split("+")) not in allowed:
        return "modulos"
    if abs(score) < float(config.get("MIN_NET_SCORE", 0)):
        return "puntuacion"
    return "sin_orden"


def simulate(bars, funding, entry, side, minutes):
    """Closed bars only. Require contiguous observations through exit."""
    if side not in (-1, 1) or minutes not in HORIZONS:
        raise ValueError("bad direction or horizon")
    price = bars[entry][0]
    stop = price * (1 - STOP * side)
    goal = price * (1 + TARGET * side)
    carry = 0.
    end = entry + minutes * 60
    for t in range(entry, end + 1, 60):
        o, h, l, c = bars[t]
        if not (0 < l <= min(o, c) <= max(o, c) <= h and math.isfinite(h)):
            raise ValueError("invalid OHLC")
        if t in funding:
            rate, mark = funding[t]
            value = side * rate * mark / price
            carry += max(0., value) if t == entry else value
        bad, good = (l, h) if side == 1 else (h, l)
        if side * (o - stop) <= 0:
            fill, reason = o, "stop"
        elif side * (o - goal) >= 0:
            fill, reason = goal, "objetivo"
        elif t == end:
            fill, reason = o, "tiempo"
        elif side * (bad - stop) <= 0:
            fill, reason = stop, "stop"
        elif side * (good - goal) >= 0:
            fill, reason = goal, "objetivo"
        else:
            continue
        ratio = fill / price
        gross = side * (ratio - 1)
        fees = (1 + ratio) * (FEE + SLIP)
        net = gross - carry - fees
        stress = gross - carry - (1 + ratio) * STRESS
        return price, t, fill, reason, gross, carry, fees, net, stress
    raise AssertionError("missing exit")


def quantity(contract, price, budget):
    precision, minimum, notional = contract
    scale = 10 ** precision
    qty = math.floor(budget * scale / price) / scale
    return qty if qty >= minimum and qty * price >= notional else 0.


def portfolio(rows, equity):
    """Chronological sample, fixed slots through maturity (even on early stop)."""
    cash = equity
    active = {}
    rejected = Counter()
    net = adverse = 0.
    count = wins = 0
    for r in rows:
        symbol, entry = r["symbol"], r["entry"]
        for s, (end, principal, pnl) in list(active.items()):
            if end <= entry:
                cash += principal + pnl
                del active[s]
        if symbol in active:
            rejected["repetidas"] += 1
            continue
        if r["precision"] is None:
            rejected["sin_contrato"] += 1
            continue
        qty = quantity((r["precision"], r["min_qty"], r["min_cost"]), r["price"], equity / 4)
        principal = qty * r["price"]
        if not qty:
            rejected["minimo"] += 1
            continue
        if len(active) >= 4 or principal * 1.001 > cash:
            rejected["saldo"] += 1
            continue
        cash -= principal
        pnl = principal * r["net"]
        net += pnl
        adverse += principal * r["stress"]
        active[symbol] = (entry + r["minutes"] * 60, principal, pnl)
        count += 1
        wins += int(pnl > 0)
    return dict(capital_usdt=equity, operaciones=count, positivas=wins,
                neto_usdt=round(net, 6), estres_usdt=round(adverse, 6),
                descartes=dict(rejected))
