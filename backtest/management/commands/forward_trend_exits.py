"""Fixed 42-day prospective cohort. No order or account API."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from math import isfinite
from urllib.parse import urlencode
from urllib.request import urlopen

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from backtest.adaptive_exit import bootstrap, exposure, report, trade
from core.models import Instrument
from signals.models import Signal
from signals.spectral_shadow import SYMBOLS

START = int(datetime(2026, 12, 12, tzinfo=timezone.utc).timestamp())
END = START + 42 * 86400
STEP = 900
HOLD = 10800
# Freeze the public contract snapshot used to select the candidate.
LIMITS = dict(BTC=(4, .0001), ETH=(2, .01), LINK=(1, .3), ADA=(0, 17),
              XRP=(0, 3), SOL=(2, .04), DOGE=(0, 43), ENA=(2, 20.64))


def public(path, **params):
    url = "https://open-api.bingx.com/openApi/swap/" + path
    for attempt in range(3):
        try:
            with urlopen(url + "?" + urlencode(params), timeout=12) as response:
                obj = json.load(response)
            if obj["code"] == 0:
                return obj["data"]
        except (OSError, ValueError):
            if attempt == 2:
                raise
    raise CommandError("Public market history unavailable")


def history(s, end):
    bars, funding = {}, {}
    for a in range(START, end, 10 * 86400):
        b = min(end, a + 10 * 86400)
        params = dict(symbol=s+"-USDT", startTime=a*1000, endTime=b*1000-1, limit=1000)
        for row in public("v3/quote/klines", interval="15m", **params):
            t = int(row["time"]) // 1000
            o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
            if t in bars or not (0 < l <= min(o,c) <= max(o,c) <= h and isfinite(h)):
                raise CommandError(f"Invalid bar {s} {t}")
            bars[t] = o, h, l, c
        for row in public("v2/quote/fundingRate", **params):
            t = int(row["fundingTime"]) // 1000
            rate, mark = float(row["fundingRate"]), float(row["markPrice"])
            if t in funding or not (isfinite(rate) and 0 < mark and isfinite(mark)):
                raise CommandError(f"Invalid funding {s} {t}")
            funding[t] = rate, mark
    if set(bars) != set(range(START, end, STEP)):
        raise CommandError(f"Incomplete bars {s}")
    if set(funding) != set(range(START, end, 14400 if s == "ENA" else 28800)):
        raise CommandError(f"Verify settlement schedule or missing funding for {s}")
    return bars, funding


def events(end):
    for symbol in SYMBOLS:
        pk = Instrument.objects.get(symbol=symbol).pk
        rows = Signal.objects.filter(
            instrument_id=pk, strategy__in=("alloc_long", "alloc_short"),
            ts__gte=datetime.fromtimestamp(START, timezone.utc),
            ts__lt=datetime.fromtimestamp(end-HOLD-STEP, timezone.utc),
        ).order_by("ts", "id").values_list(
            "ts", "strategy", "payload_json__reasons__module_contributions")
        for ts, name, modules in rows.iterator():
            side = name.removeprefix("alloc_")
            if any(m.get("module") == "trend" and m.get("direction") == side
                   and abs(float(m.get("contribution") or 0)) > 0 for m in modules or []):
                yield int(ts.timestamp()), symbol[:-4], 1 if side == "long" else -1


def evaluate(rows, end, fetch=history, observer=None):
    data = {}
    free = defaultdict(int)
    slots = []
    counts = Counter()
    included = Counter()
    arms = {60: [], 180: []}
    daily = [0.] * 42
    for ts, s, side in sorted(rows):
        at = ts // STEP * STEP + STEP
        if ts < START or at + HOLD >= end or at < free[s]:
            continue
        free[s] = at + HOLD
        counts["candidates"] += 1
        slots = [t for t in slots if t > at]
        if len(slots) >= 4:
            counts["capacity"] += 1
            continue
        if s not in data:
            data[s] = fetch(s, end)
        bars, fund = data[s]
        precision, minimum = LIMITS[s]
        contract = dict(quantityPrecision=precision, tradeMinQuantity=minimum, tradeMinUSDT=2)
        # exposure() budgets 1/8 of capital. Here each slot is 2.50 of 10 USDT.
        weight = 2 * exposure(bars[at][0], contract, 20)
        if not weight:
            counts["minimum"] += 1
            continue
        slots.append(at + HOLD)
        included[s] += 1
        for rule in arms:
            result = trade(bars, fund, at, side, rule)
            arms[rule].append((weight, result))
            if rule == 180 and observer is not None:
                observer(s, ts, at, side, weight, result)
            daily[(at-START)//86400] += (1 if rule == 180 else -1)*weight*result[0]
    return dict(status="complete" if end == END else "preliminary",
                end_exclusive=datetime.fromtimestamp(end, timezone.utc).isoformat(),
                counts=counts, instruments=included,
                results={k: report(v) for k,v in arms.items()},
                delta_pp=round(sum(daily)*100, 4) if included else None,
                paired_interval_pp=bootstrap(daily) if end == END and included else None)


class Command(BaseCommand):
    help = "Read-only DEMO trend forward test, 2026-12-12 through 2027-01-22 UTC"

    def handle(self, **options):
        if settings.MODE != "demo":
            raise CommandError("DEMO only")
        end = min(END, int(datetime.now(timezone.utc).timestamp()) // STEP * STEP)
        if end <= START + HOLD + STEP:
            raise CommandError("No mature entries yet")
        self.stdout.write(json.dumps(evaluate(events(end), end), allow_nan=False))
