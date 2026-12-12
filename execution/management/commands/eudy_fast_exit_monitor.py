"""Supervise new Eudy positions from public BingX order books."""
import asyncio
import logging
import time

from asgiref.sync import sync_to_async
import ccxt.pro as ccxtpro
from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections
from django.utils import timezone

from execution import eudy_fast_exit as exits

logger = logging.getLogger(__name__)


def load_watches():
    close_old_connections()
    return list(exits.active())


async def listen(client, market, quotes):
    delay = 1
    while True:
        try:
            book = await client.watch_order_book(market, 5)
            quotes[market] = {"timestamp": book.get("timestamp"),
                              "bids": list(book["bids"][:5]), "asks": list(book["asks"][:5])}
            delay = 1
        except Exception as exc:
            quotes.pop(market, None)
            logger.warning("Fast exit feed %s: %s", market, type(exc).__name__)
            await asyncio.sleep(delay)
            delay = min(10, delay * 2)


def process(watch_id, book):
    close_old_connections()
    try:
        exits.check_exit(watch_id, book)
    finally:
        close_old_connections()


async def supervise():
    if not await sync_to_async(exits.enabled)("eudy", "bingx"):
        raise CommandError("Monitor requires the Eudy live BingX namespace")
    client = ccxtpro.bingx({"options": {"defaultType": "swap"}})
    listeners, quotes, watches, retry_at, submissions = {}, {}, [], {}, {}
    refresh_at = 0
    logger.info("Eudy fast exit ready: positive estimated PnL after fees, max_age=%ss", int(exits.HOLD.total_seconds()))
    try:
        while True:
            clock = time.monotonic()
            if clock >= refresh_at:
                watches = await sync_to_async(load_watches)()
                markets = {market_name(w.entry.instrument.symbol) for w in watches}
                for market in set(listeners) - markets:
                    listeners.pop(market).cancel()
                    quotes.pop(market, None)
                for market in markets - set(listeners):
                    listeners[market] = asyncio.create_task(listen(client, market, quotes))
                if not markets and refresh_at and retry_at:
                    # Close idle network subscriptions. A new position opens a fresh connection.
                    await client.close()
                    client = ccxtpro.bingx({"options": {"defaultType": "swap"}})
                retry_at = {w.pk: retry_at.get(w.pk, 0) for w in watches}
                refresh_at = clock + 1
            for watch in watches:
                if watch.pk in submissions or clock < retry_at.get(watch.pk, 0):
                    continue
                market = market_name(watch.entry.instrument.symbol)
                book = quotes.get(market)
                if not (watch.reason or exits.exit_reason(watch, book, timezone.now())):
                    continue
                submissions[watch.pk] = asyncio.create_task(
                    sync_to_async(process, thread_sensitive=False)(watch.pk, book))
            for pk, job in list(submissions.items()):
                if job.done():
                    try:
                        job.result()
                    except Exception as exc:
                        logger.warning("Fast exit will retry watch %s: %s", pk, type(exc).__name__)
                    submissions.pop(pk)
                    retry_at[pk] = time.monotonic() + 1
            await asyncio.sleep(.1)
    finally:
        for listener in listeners.values():
            listener.cancel()
        await asyncio.gather(*listeners.values(), *submissions.values(), return_exceptions=True)
        await client.close()


def market_name(symbol):
    if not symbol.endswith("USDT"):
        raise ValueError("Expected a USDT perpetual")
    return symbol[:-4] + "/USDT:USDT"


class Command(BaseCommand):
    help = "Monitor Eudy's new live positions for rapid net-profit and timed exits."

    def handle(self, *args, **options):
        from core.eudy_runtime import wait_for_database
        wait_for_database()
        asyncio.run(supervise())
