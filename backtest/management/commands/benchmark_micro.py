"""Read-only context: compare sample means, never combine portfolio PnL."""
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from execution.models import OperationReport
from micro_scalping.engine import LIMITS


class Command(BaseCommand):
    help = "Compare micro shadow report from stdin with accounted Main DEMO trades"

    def handle(self, **options):
        if settings.MODE != "demo":
            raise CommandError("DEMO only")
        payload = json.load(sys.stdin)
        if payload["end"]-payload["last_event"]>45000:
            raise CommandError("Stale feed")
        begin,end = [datetime.fromtimestamp(payload[k]/1000,timezone.utc) for k in ("begin","end")]
        samples = defaultdict(list)
        reports = OperationReport.objects.with_accounted_pnl().filter(
            mode="demo", instrument__symbol__in=[s+"USDT" for s in LIMITS],
            opened_at__gte=begin, closed_at__lte=end)
        for symbol,net in reports.values_list("instrument__symbol","pnl_pct"):
            samples[symbol].append(float(net)*10000)
        values = [v for batch in samples.values() for v in batch]
        payload["main_demo"] = dict(
            n=len(values), avg_bp=round(mean(values),3) if values else None,
            by_symbol={s:dict(n=len(a),avg_bp=round(mean(a),3)) for s,a in samples.items()})
        payload["utc"] = [begin.isoformat(),end.isoformat()]
        self.stdout.write(json.dumps(payload,allow_nan=False,indent=2))
