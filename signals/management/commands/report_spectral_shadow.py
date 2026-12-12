"""Compare recorded trend-aligned allocations, never place or modify orders."""
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from marketdata.models import Candle
from signals.models import Signal
from signals.spectral_shadow import SYMBOLS, WINDOW, evaluate, summary


class Command(BaseCommand):
    help = "DEMO only. Compare trend allocations at next 5m open and 60m later."

    def add_arguments(self, parser):
        parser.add_argument("--start", type=datetime.fromisoformat)
        parser.add_argument("--end", type=datetime.fromisoformat)

    def handle(self, start, end, **kwargs):
        if settings.MODE != "demo":
            raise CommandError("Requires MODE=demo")
        today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        end = end.astimezone(timezone.utc) if end and end.tzinfo else (end or today).replace(tzinfo=timezone.utc)
        start = start or end - timedelta(days=42)
        start = start.replace(tzinfo=timezone.utc) if not start.tzinfo else start.astimezone(timezone.utc)
        if end > today or not timedelta(0) < end - start <= timedelta(days=60):
            raise CommandError("Use a completed UTC interval of at most 60 days")
        bars = defaultdict(dict)
        candles = Candle.objects.filter(
            instrument__symbol__in=SYMBOLS, timeframe="5m",
            ts__gte=start - timedelta(minutes=5 * (WINDOW + 2)), ts__lt=end,
        ).order_by().values_list("ts", "instrument__symbol", "open", "close")
        for ts, sym, opening, close in candles.iterator():
            bars[int(ts.timestamp())][sym] = float(opening), float(close)
        signals = Signal.objects.filter(
            instrument__symbol__in=SYMBOLS, strategy__in=["alloc_long", "alloc_short"],
            ts__gte=start, ts__lt=end - timedelta(minutes=65),
        ).order_by("ts", "id").values_list(
            "ts", "instrument__symbol", "strategy", "payload_json__reasons__module_contributions")
        count = 0

        def events():
            nonlocal count
            for ts, sym, strategy, modules in signals.iterator():
                direction = strategy.removeprefix("alloc_")
                if any(m.get("module") == "trend" and m.get("direction") == direction
                       and abs(float(m.get("contribution") or 0)) > 0 for m in modules or []):
                    count += 1
                    yield int(ts.timestamp()), sym, 1 if direction == "long" else -1

        rows, missing = evaluate(events(), bars)
        self.stdout.write(json.dumps(dict(
            start=start.isoformat(), end=end.isoformat(), aligned_signals=count,
            missing=missing, **summary(rows)), allow_nan=False))
