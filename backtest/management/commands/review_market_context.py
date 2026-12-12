"""DEMO replay of OI and combined filters on the frozen three-hour cohort."""
import json
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from backtest.context_review import Review, classify
from .forward_trend_exits import END, HOLD, STEP, evaluate, events


class Command(BaseCommand):
    help = "Compare shadow decisions for eligible 180m entries. No order submission."

    def handle(self, **options):
        if settings.MODE!="demo":
            raise CommandError("DEMO only")
        path = Path(settings.BASE_DIR)/"tmp"/"context"/"market.sqlite"
        if not path.is_file():
            raise CommandError("Missing context collector database")
        now = int(datetime.now(timezone.utc).timestamp())
        end = min(END,now//STEP*STEP)
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
            review = Review(db)
            if not review.first:
                raise CommandError("No snapshots received")
            current = min(now, END-HOLD-1)
            # Include immature signals for a coverage check, never for returns.
            rows = list(events(current+HOLD+STEP))
            coverage = dict(raw=0, oi=0, full=0)
            pending = {key: dict(accepted=0,rejected=0,missing=0) for key in ("oi","combined")}
            for ts,s,d in rows:
                if ts<=review.first:
                    continue
                at = ts//STEP*STEP+STEP
                if at+HOLD>=END:
                    continue
                context = classify(db,s,ts,at,d)
                coverage["raw"] += 1
                coverage["oi"] += "oi" in context
                coverage["full"] += "combined" in context
                if at+HOLD>=end:
                    for key, counts in pending.items():
                        verdict = "missing" if key not in context else (
                            "accepted" if context[key] else "rejected")
                        counts[verdict] += 1
            replay = evaluate(rows,end,observer=review.record)
            data = review.summary()
            data.update(status=replay["status"],end_exclusive=replay["end_exclusive"],
                        raw_signal_coverage=coverage, pending_raw_signals=pending,
                        feed_age_s=round(now-review.last),
                        original_180=replay["results"][180])
        self.stdout.write(json.dumps(data,allow_nan=False))
