"""Read-only DEMO comparison of aligned trend allocations on a common entry grid."""
import json
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from backtest.adaptive_exit import report, trade
from core.models import Instrument
from marketdata.models import Candle
from signals.models import Signal
from signals.spectral_shadow import SYMBOLS


class Command(BaseCommand):
    help = "Compare exit rules using completed DEMO days. UTC end exclusive, no funding."

    def add_arguments(self, parser):
        parser.add_argument("--start", type=date.fromisoformat, required=True)
        parser.add_argument("--end", type=date.fromisoformat, required=True)

    def handle(self, start, end, **options):
        if settings.MODE != "demo":
            raise CommandError("Only available in DEMO")
        if end > datetime.now(timezone.utc).date() or not 1 <= (end-start).days <= 42:
            raise CommandError("Select 1 to 42 completed UTC days")
        begin, finish = [datetime.combine(d, time.min, timezone.utc) for d in (start, end)]
        arms = {rule: [] for rule in (15, 60, 180, "adaptive")}
        ids = dict(Instrument.objects.filter(symbol__in=SYMBOLS).values_list("symbol", "pk"))
        if set(ids) != set(SYMBOLS):
            raise CommandError("Missing instrument")
        missing = 0
        for symbol, pk in ids.items():
            candles = Candle.objects.filter(instrument_id=pk, timeframe="5m", ts__gte=begin,
                                            ts__lt=finish).order_by().values_list(
                                                "ts", "open", "high", "low", "close")
            bars = {}
            for ts, o, h, l, c in candles.iterator():
                if 0 < l <= min(o,c) <= max(o,c) <= h and isfinite(h):
                    bars[int(ts.timestamp())] = tuple(map(float, (o,h,l,c)))
            signals = Signal.objects.filter(
                instrument_id=pk, strategy__in=["alloc_long", "alloc_short"],
                ts__gte=begin-timedelta(minutes=15), ts__lt=finish-timedelta(hours=3),
            ).order_by("ts", "id").values_list(
                "ts", "strategy", "payload_json__reasons__module_contributions")
            free = 0
            for ts, strategy, modules in signals.iterator():
                at = int(ts.timestamp()) // 900 * 900 + 900
                if at < free or at + 10800 >= finish.timestamp():
                    continue
                direction = strategy.removeprefix("alloc_")
                if not any(m.get("module") == "trend" and m.get("direction") == direction
                           and abs(float(m.get("contribution") or 0)) > 0 for m in modules or []):
                    continue
                free = at + 10800
                if any(t not in bars for t in range(at, free + 1, 300)):
                    missing += 1
                    continue
                for rule, samples in arms.items():
                    samples.append((1 / len(ids), trade(
                        bars, {}, at, 1 if direction == "long" else -1, rule, 300)))
        self.stdout.write(json.dumps(dict(
            start=str(start), end_exclusive=str(end), missing=missing,
            assumptions="Next 15m open, 5m stops, 7/10 bps per side, no funding or lot limits",
            results={str(rule): report(samples) for rule, samples in arms.items()},
        ), allow_nan=False))
