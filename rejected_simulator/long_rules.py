"""Common LONG eligibility for research and bounded execution. No I/O."""
STEP = 900
SYMBOLS = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ENAUSDT", "ZECUSDT"}
TREND = {"carry+trend", "smc+trend", "carry+smc+trend"}
RULES = ("london_base", "london_adaptive", "ny_base", "ny_adaptive", "asia_meanrev", "asia_bounce")


def context(bars, ts):
    # The candle starting at the signal boundary is still forming.
    end = ts // STEP * STEP
    return [bars[t] for t in range(end - 24 * STEP, end, STEP)]


def rules(r, markets):
    symbol = r["symbol"]
    if symbol not in SYMBOLS or not 0 < r["score"] <= 1:
        return []
    score = r["score"]
    session = r["session"]
    if session in ("london", "ny") and r["modules"] in TREND:
        target = .40 if session == "london" else .30
        if score >= target:
            return [session+"_base", session+"_adaptive"]
        if score < target * .70 - 1e-10:
            return []
        asset, btc = (context(markets[s], r["ts"]) for s in (symbol, "BTCUSDT"))
        # Restore half the penalty at +0.5% and all at +1% over six hours.
        strength = min(v[-1][3] / v[0][0] - 1 for v in (asset, btc))
        factor = .70 + .30 * min(1., max(0., strength / .01))
        return [session+"_adaptive"] if score * factor / .70 >= target - 1e-10 else []
    if r["session"] != "asia" or r["modules"] != "meanrev+trend" or score < .20:
        return []
    asset = context(markets[symbol], r["ts"])
    btc = context(markets["BTCUSDT"], r["ts"])
    floor = min(v[2] for v in asset[:-1])
    high = max(v[1] for v in asset[:-1])
    o, _, low, close = asset[-1]
    result = ["asia_meanrev"]
    if (high > floor and abs(btc[-1][3]/btc[0][0]-1) <= .01
            and low <= floor * 1.002 and close > max(o, floor)
            and close <= floor + .35 * (high - floor)):
        result.append("asia_bounce")
    return result
