import numpy as np
from django.test import SimpleTestCase

from backtest.engine import _closed_bar_position


class ClosedBarPositionTests(SimpleTestCase):
    def test_hourly_bar_is_unavailable_until_interval_end(self):
        starts = np.array(["2026-11-15T10:00", "2026-11-15T11:00", "2026-11-15T12:00"], dtype="datetime64[ns]")
        self.assertEqual(_closed_bar_position(starts, np.datetime64("2026-11-15T11:59"), "1h"), 1)
        self.assertEqual(_closed_bar_position(starts, np.datetime64("2026-11-15T12:00"), "1h"), 2)
        self.assertEqual(_closed_bar_position(starts, np.datetime64("2026-11-15T12:59"), "1h"), 2)
        self.assertEqual(_closed_bar_position(starts, np.datetime64("2026-11-15T13:00"), "1h"), 3)

    def test_four_hour_bar_is_unavailable_until_interval_end(self):
        starts = np.array(["2026-11-15T00:00", "2026-11-15T04:00", "2026-11-15T08:00"], dtype="datetime64[ns]")
        self.assertEqual(_closed_bar_position(starts, np.datetime64("2026-11-15T07:59"), "4h"), 1)
        self.assertEqual(_closed_bar_position(starts, np.datetime64("2026-11-15T08:00"), "4h"), 2)
