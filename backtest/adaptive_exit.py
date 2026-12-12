"""Matched-entry exit research. Pure simulation, timestamps in UTC seconds."""
from collections import defaultdict
from math import floor
from random import Random
from statistics import mean


def trade(bars, settlements, entry, side, rule, step=900):
    """Bars keyed by open. Settlements map timestamps to (signed rate, mark)."""
    price = bars[entry][0]
    stop = price * (1 - side * .012)
    target = price * (1 + side * .018)
    funding = 0.
    stress_funding = 0.
    path = {}
    for elapsed in range(0, 10801, step):
        ts = entry + elapsed
        opening, high, low, _ = bars[ts]
        if ts in settlements:
            rate, mark = settlements[ts]
            if elapsed:
                funding += side * rate * mark / price
            stress_funding += max(.0004, abs(rate)) * mark / price
        timeout = rule == elapsed // 60 or elapsed == 10800
        if rule == 'adaptive' and elapsed in (900, 3600):
            move = side * (bars[ts-step][3] / price - 1)
            timeout = move <= (-.003 if elapsed == 900 else .0014)
        bad, good = (low, high) if side == 1 else (high, low)
        if side * (opening - stop) <= 0:
            fill, reason = opening, 'stop'
        elif side * (opening - target) >= 0:
            fill, reason = target, 'target'
        elif timeout:
            fill, reason = opening, str(elapsed // 60)
        elif side * (bad - stop) <= 0:
            fill, reason = stop, 'stop'
        elif side * (good - target) >= 0:
            fill, reason = target, 'target'
        else:
            ratio = bars[ts][3] / price
            path[ts+step] = side*(ratio-1) - .0007*(1+ratio) - funding
            continue
        ratio = fill / price
        gross = side * (ratio - 1)
        net = gross - .0007 * (1+ratio) - funding
        stress = gross - .001 * (1+ratio) - stress_funding
        # Book intrabar stops/targets at interval end, openings at their own time.
        when = ts if timeout or side*(opening-stop)<=0 or side*(opening-target)>=0 else ts+step
        path[when] = net
        return net, stress, reason, path


def exposure(price, contract, capital):
    """Current contract constraints, no upward rounding, one eighth of equity."""
    scale = 10 ** int(contract['quantityPrecision'])
    qty = floor(capital / 8 / price * scale) / scale
    if qty < float(contract['tradeMinQuantity']) or qty * price < float(contract['tradeMinUSDT']):
        return 0.
    return qty * price / capital


def report(samples):
    changes = defaultdict(float)
    net, stress = [], []
    for weight, (r, adverse, reason, path) in samples:
        net.append(r)
        stress.append(adverse)
        previous = 0.
        for time, mark in path.items():
            changes[time] += weight * (mark - previous)
            previous = mark
    balance = peak = 1.
    dd = 0.
    for time in sorted(changes):
        balance += changes[time]
        peak = max(peak, balance)
        dd = max(dd, 1-balance/peak)
    if not net:
        return {'n': 0}
    loss = -sum(x for x in net if x < 0)
    return dict(n=len(net), avg_bp=round(mean(net)*10000, 3),
                stress_bp=round(mean(stress)*10000, 3), pf=round(sum(x for x in net if x>0)/loss,3) if loss else None,
                net_pct=round(100*(balance-1),3), dd_pct=round(100*dd,3))


def bootstrap(daily, seed=1212):
    """Joint UTC days across all symbols, resample seven-day blocks."""
    rng = Random(seed)
    blocks = [sum(daily[i:i+7]) for i in range(0, len(daily), 7)]
    totals = sorted(sum(rng.choices(blocks, k=len(blocks))) for _ in range(5000))
    return [round(100*totals[i],3) for i in (125,4874)]
