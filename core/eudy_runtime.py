"""Bounded retries for Eudy's read-only BingX requests and database startup."""
import logging
import random
import re
import time

from django.conf import settings
from django.db import OperationalError, connection

logger = logging.getLogger(__name__)
NAMESPACE = "bingx:live:live:eudy"


def live_stack():
    # The data worker may predate the fast-exit monitor and only have the shadow flag.
    return settings.MODE == "live" and (
        getattr(settings, "EUDY_FAST_EXIT_ENABLED", False)
        or getattr(settings, "EUDY_AI_SHADOW_ENABLED", False)
    )


def wait_for_database():
    if not live_stack():
        return
    for attempt in range(31):
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
            return
        except OperationalError:
            if attempt == 30:
                raise
            if attempt == 0:
                logger.warning("Eudy waiting for PostgreSQL startup")
            time.sleep(2)
        finally:
            connection.close()


def read_with_retry(read, code, *args, **kwargs):
    """Retry only an explicit transient response on a read, never order submissions."""
    for attempt in range(3):
        try:
            value = read(*args, **kwargs)
        except Exception as exc:
            if attempt == 2 or not re.search(r"""["']?code["']?\s*:\s*["']?""" + code + r"\b", str(exc)):
                raise
            time.sleep(random.uniform(.4, .8) * (2 ** attempt))
        else:
            if attempt:
                logger.info("Eudy BingX read recovered code=%s retries=%d", code, attempt)
            return value
