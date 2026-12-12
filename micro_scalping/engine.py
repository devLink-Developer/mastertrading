"""Public market data only. Each observation compares hypothetical executions."""
from collections import deque
from math import floor, isfinite

LIMITS = {"XRP": (0, 3), "DOGE": (0, 43), "LINK": (1, .3), "ADA": (0, 17),
          "SOL": (2, .04), "ENA": (2, 20.64)}
HORIZONS = (10, 30, 60, "flow")


def size(symbol, price):
    precision, minimum = LIMITS[symbol]
    scale = 10**precision
    qty = floor(2.5 / price * scale) / scale
    return qty if qty >= minimum and qty*price >= 2 else 0.


def features(ticks, now, imbalance, bid, ask):
    old = [p for t, p, q in ticks if now-360000 <= t < now-60000]
    recent = [(t,p,q) for t,p,q in ticks if now-60000 <= t <= now]
    if not old or not recent or recent[-1][0] < now-3000:
        return
    high, low = max(old), min(old)
    prices = [p for t,p,q in recent]
    up, down = max(prices)>high, min(prices)<low
    if up == down or not low < prices[-1] < high:
        return
    side = 1 if down else -1
    vwap = sum(p*abs(q) for t,p,q in recent)/sum(abs(q) for t,p,q in recent)
    flow = [q for t,p,q in recent if t >= now-10000]
    cvd = sum(flow)
    edge = side*((high+low)/2/(ask if side==1 else bid)-1)*10000
    passed = (side*imbalance >= .15 and side*cvd >= .15*sum(map(abs, flow))
              and side*(prices[-1]-vwap)>0 and edge>14)
    return dict(side=side, high=high, low=low, vwap=vwap, imbalance=imbalance,
                cvd=cvd, edge_bp=edge, filtered=passed)


class Trial:
    def __init__(self, symbol, now, bid, ask, signal, emit):
        self.symbol, self.start, self.signal = symbol, now, signal
        self.side = signal["side"]
        self.limit = bid if self.side == 1 else ask
        self.emit = emit
        self.waiting = True
        self.posted = None
        self.open = {}
        self.log("signal", bid=bid, ask=ask)

    def log(self, kind, **values):
        self.emit(dict(symbol=self.symbol, start=self.start, kind=kind,
                       **self.signal, **values))

    def fill(self, method, price, t):
        qty = size(self.symbol, price)
        if not qty:
            self.log("minimum", method=method)
            return
        self.log("fill", method=method, entry=price, qty=qty, delay_ms=t-self.start)
        self.open[method] = (price, qty, t, set(HORIZONS))

    def tick(self, t, price, signed_qty):
        # Mere touches do not imply a fill. Only accept a later opposing print through limit.
        if (self.posted is not None and self.posted < t < self.start+3000
                and self.side*signed_qty<0 and self.side*(price-self.limit)<0):
            self.posted = None
            self.fill("maker", self.limit, t)

    def book(self, t, bid, ask, imbalance, cvd):
        if self.waiting:
            if t < self.start+150:
                return
            self.waiting = False
            cross = ask if self.side == 1 else bid
            self.fill("taker", cross, t)
            if self.side*(cross-self.limit) <= 0:
                self.log("post_rejected", method="maker")
            elif not size(self.symbol, self.limit):
                self.log("minimum", method="maker")
            else:
                self.posted = t
        if self.posted is not None and t >= self.start+3000:
            self.posted = None
            self.log("expired", method="maker")
        for method, (entry, qty, at, pending) in list(self.open.items()):
            age = t-at
            flip = self.side*imbalance < -.15 and self.side*cvd < 0
            for horizon in list(pending):
                if horizon == "flow":
                    if age < 60000 and not (age >= 10000 and flip):
                        continue
                elif age < horizon*1000:
                    continue
                exit_price = bid if self.side == 1 else ask
                fee = (.0002 if method=="maker" else .0005)*entry + .0005*exit_price
                net = self.side*(exit_price-entry)-fee
                self.log("exit", method=method, horizon=str(horizon), age_ms=age,
                         entry=entry, exit=exit_price, qty=qty, net_bp=10000*net/entry,
                         net_usdt=qty*net, stress_bp=10000*net/entry-4)
                pending.remove(horizon)
            if not pending:
                del self.open[method]


class Market:
    def __init__(self, symbol, emit):
        self.symbol, self.emit = symbol, emit
        self.trades = deque()
        self.ids = set()
        self.trials = []
        self.first = self.last = self.bucket = 0

    def tick(self, row, now):
        t, key = int(row["T"]), str(row["t"])
        p, q = float(row["p"]), float(row["q"])
        if not (isfinite(p) and isfinite(q) and min(p,q)>0 and isinstance(row["m"], bool)):
            raise ValueError("invalid print")
        if key in self.ids or not -500 <= now-t <= 3000:
            return
        signed = -q if row["m"] else q
        self.ids.add(key)
        self.trades.append((t,p,signed,key))
        for trial in self.trials:
            trial.tick(t,p,signed)

    def book(self, data, t, now):
        if t <= self.last or not -500 <= now-t <= 2000:
            return
        if self.last and t-self.last>4000:
            raise ValueError("depth gap")
        bids, asks = [[(float(p),float(q)) for p,q in data[k]] for k in ("bids","asks")]
        if not bids or not asks or not all(0<x and isfinite(x) for pair in bids+asks for x in pair):
            raise ValueError("bad depth")
        bid, ask = bids[0][0], asks[0][0]
        if bid>=ask:
            return
        b,a = sum(q for p,q in bids), sum(q for p,q in asks)
        imbalance = (b-a)/(b+a)
        self.last = t
        self.first = self.first or t
        while self.trades and self.trades[0][0]<t-365000:
            self.ids.remove(self.trades.popleft()[3])
        cvd = sum(q for ts,p,q,key in self.trades if t-10000<=ts<=t)
        for trial in self.trials:
            trial.book(t,bid,ask,imbalance,cvd)
        self.trials = [x for x in self.trials if x.waiting or x.posted is not None or x.open]
        if self.bucket == t//60000 or t-self.first<360000:
            return
        self.bucket = t//60000
        cutoff = self.bucket*60000-1
        signal = features(sorted((ts,p,q) for ts,p,q,key in self.trades), cutoff, imbalance,bid,ask)
        if signal:
            self.trials.append(Trial(self.symbol, now, bid, ask, signal, self.emit))
