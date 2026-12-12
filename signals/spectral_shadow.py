"""Read-only market regime experiment. No exchange or trading dependencies."""
import numpy as np

SYMBOLS = tuple(s + "USDT" for s in "BTC ETH SOL XRP DOGE ADA LINK ENA".split())
WINDOW = 144  # 12 hours of five-minute returns


def regime(prices):
    """Input rows are consecutive completed closes, oldest first."""
    prices = np.asarray(prices, dtype=float)
    if (prices.shape != (WINDOW + 1, len(SYMBOLS))
            or not np.isfinite(prices).all() or np.any(prices <= 0)):
        return None
    returns = np.diff(np.log(prices), axis=0)
    scale = returns.std(axis=0)
    if np.any(scale < 1e-12):
        return None
    normalized = returns / scale
    largest = np.linalg.eigvalsh(np.corrcoef(normalized.T))[-1]
    # Unit variance iid reference only. Crypto returns violate the iid assumption.
    edge = (1 + np.sqrt(len(SYMBOLS) / WINDOW)) ** 2
    market = normalized.mean(axis=1)
    power = np.abs(np.fft.rfft(market)[1:]) ** 2
    if power.sum() < 1e-12:
        return None
    p = power[power > 0] / power.sum()
    entropy = -np.dot(p, np.log(p)) / np.log(len(power))
    # A large eigenvalue alone says nothing about the direction of the move.
    direction = int(np.sign(market[-12:].sum()))
    return dict(largest=float(largest), edge=float(edge), entropy=float(entropy),
                direction=direction if largest > edge and entropy < 0.90 else 0)


def evaluate(events, bars):
    """UTC epoch seconds. bars[open][symbol] = (open price, close price)."""
    last_exit, states, rows = {}, {}, []
    missing = 0
    for ts, symbol, side in events:
        boundary = ts // 300 * 300
        entry = boundary + 300
        exit_at = entry + 3600
        if entry < last_exit.get(symbol, 0):
            continue
        last_exit[symbol] = exit_at  # identical opportunity set for both arms
        if boundary not in states:
            try:
                states[boundary] = regime([
                    [bars[t][s][1] for s in SYMBOLS]
                    for t in range(boundary - (WINDOW + 1) * 300, boundary, 300)
                ])
            except KeyError:
                states[boundary] = None
        state = states[boundary]
        try:
            a, b = bars[entry][symbol][0], bars[exit_at][symbol][0]
        except KeyError:
            missing += 1
            continue
        if state is None or min(a, b) <= 0 or not np.isfinite([a, b]).all():
            missing += 1
            continue
        ratio = b / a
        gross = side * (ratio - 1) * 10000
        rows.append((exit_at, state["direction"] == side,
                     gross - 7 * (1 + ratio), gross - 10 * (1 + ratio)))
    return rows, missing


def summary(rows):
    def stats(sample):
        if not sample:
            return {"n": 0}
        net = np.array([r[2] for r in sample])
        return dict(n=len(net), avg_bps=round(float(net.mean()), 2),
                    stress_avg_bps=round(float(np.mean([r[3] for r in sample])), 2),
                    sum_bps=round(float(net.sum()), 2))
    return dict(baseline=stats(rows), accepted=stats([r for r in rows if r[1]]),
                rejected=stats([r for r in rows if not r[1]]))
