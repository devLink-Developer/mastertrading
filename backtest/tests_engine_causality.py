"""Causal timing checks for historical OHLCV replay."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from django.test import SimpleTestCase, override_settings

from backtest.engine import run_backtest


@override_settings(
    DAILY_DD_LIMIT=1.0,
    WEEKLY_DD_LIMIT=1.0,
    MARKET_REGIME_ADX_MIN=0.0,
    HMM_REGIME_ENABLED=False,
    GARCH_ENABLED=False,
    MODULE_GRID_ENABLED=False,
    SESSION_POLICY_ENABLED=False,
    EXECUTION_MIN_SIGNAL_SCORE=0.0,
    RISK_PER_TRADE_PCT=0.01,
    STOP_LOSS_PCT=0.1,
    TAKE_PROFIT_PCT=0.1,
    ATR_MULT_SL=0.0,
    ATR_MULT_TP=0.0,
    MIN_SL_PCT=0.1,
    MAX_EFF_LEVERAGE=3.0,
    MAX_EXPOSURE_PER_INSTRUMENT_PCT=1.0,
    PER_INSTRUMENT_COOLDOWN={},
    SIGNAL_COOLDOWN_MINUTES=0,
    SIGNAL_FLIP_MIN_AGE_ENABLED=False,
)
class CausalReplayTest(SimpleTestCase):
    def test_signals_see_closed_bars_and_fill_at_next_open(self):
        start = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)
        end = start + timedelta(minutes=3)

        def frame(index):
            return pd.DataFrame(
                {"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 10.0},
                index=index,
            )

        minute_index = pd.date_range(start - timedelta(minutes=40), end - timedelta(minutes=1), freq="1min")
        minute = frame(minute_index)
        # The signal is based on the 08:00 close of 100. The next tradable
        # price at 08:01 is 101, and the final 08:02 bar hits the stop.
        for ts in (start + timedelta(minutes=1), start + timedelta(minutes=2)):
            minute.loc[ts, ["open", "high", "low", "close"]] = [101.0, 101.1, 100.9, 101.0]
        minute.loc[start + timedelta(minutes=2), "low"] = 80.0

        hour = frame(pd.date_range(start - timedelta(hours=40), start, freq="1h"))
        four_hour = frame(pd.date_range(start - timedelta(hours=160), start, freq="4h"))
        frames = {"1m": minute, "1h": hour, "4h": four_hour}
        seen_ltf = []
        seen_hour = []
        seen_four_hour = []

        def trend_detector(ltf, htf, *args, **kwargs):
            seen_ltf.append(ltf.index[-1])
            seen_hour.append(htf.index[-1])
            if ltf.index[-1] == pd.Timestamp(start):
                return {"direction": "long", "confidence": 0.9, "raw_score": 0.9}
            return None

        def smc_detector(ltf, htf, *args, **kwargs):
            seen_four_hour.append(htf.index[-1])
            return False, None, {}, 0.0

        instrument = SimpleNamespace(id=1, symbol="BTCUSDT")
        with (
            patch("backtest.engine.load_candles", side_effect=lambda _inst, tf, *_: frames[tf]),
            patch("backtest.engine.load_funding_rates", return_value=pd.DataFrame()),
            patch("backtest.engine.trend_detect", side_effect=trend_detector),
            patch("backtest.engine.meanrev_detect", return_value=None),
            patch("backtest.engine.carry_detect", return_value=None),
            patch("backtest.engine._detect_signal", side_effect=smc_detector),
            patch("backtest.engine._resolve_backtest_symbol_allocation", return_value={"direction": "long", "confidence": 0.9}),
            patch("backtest.engine._max_daily_trades_for_adx", return_value=100),
            patch("backtest.engine._volatility_adjusted_risk", return_value=0.01),
            patch("backtest.engine.is_direction_allowed", return_value=True),
        ):
            trades, _metrics = run_backtest(
                [instrument], start, end, initial_equity=1000.0,
                ltf="1m", htf="4h", trailing_stop=False,
            )

        self.assertEqual(seen_ltf, [
            pd.Timestamp(start - timedelta(minutes=1)),
            pd.Timestamp(start),
            pd.Timestamp(start + timedelta(minutes=1)),
        ])
        self.assertEqual(seen_hour, [pd.Timestamp(start - timedelta(hours=1))] * 3)
        self.assertEqual(seen_four_hour, [pd.Timestamp(start - timedelta(hours=4))] * 3)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].entry_ts, pd.Timestamp(start + timedelta(minutes=1)))
        self.assertEqual(trades[0].entry_price, 101.0)
        self.assertEqual(trades[0].exit_ts, pd.Timestamp(end))
        self.assertEqual(trades[0].reason, "sl")
