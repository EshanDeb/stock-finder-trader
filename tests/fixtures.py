"""Synthetic market data fixtures for offline testing (§17)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def uptrend_breakout(n_trend: int = 280, n_base: int = 15, seed: int = 1) -> pd.DataFrame:
    """Linear 100->180 over 280 bars, 15-bar tight base, final +4% bar on 3x volume."""
    total = n_trend + n_base + 1
    dates = pd.bdate_range("2024-01-01", periods=total)

    trend = np.linspace(100.0, 180.0, n_trend)
    base = np.full(n_base, 180.0) + np.sin(np.linspace(0, 2 * np.pi, n_base)) * 0.4
    final_close = np.array([180.0 * 1.04])
    close = np.concatenate([trend, base, final_close])

    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.6
    low = np.minimum(open_, close) - 0.6
    high[-1] = close[-1] + 0.5
    low[-1] = open_[-1] - 0.2

    vol = np.full(total, 100_000.0)
    vol[-1] = 300_000.0

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def choppy_flat(n: int = 300, seed: int = 7) -> pd.DataFrame:
    """Sideways oscillating price around 100 with no sustained trend."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100.0 + np.sin(np.linspace(0, 20 * np.pi, n)) * 3.0 + rng.normal(0, 0.3, n)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.8
    low = np.minimum(open_, close) - 0.8
    vol = np.full(n, 100_000.0)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def downtrend(n: int = 300) -> pd.DataFrame:
    """Steady decline from 200 down to 100."""
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = np.linspace(200.0, 100.0, n)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.6
    low = np.minimum(open_, close) - 0.6
    vol = np.full(n, 100_000.0)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def rollover(n_up: int = 260, n_down: int = 12) -> pd.DataFrame:
    """Uptrend followed by a sharp 12-bar decline producing a fresh MACD bear cross."""
    total = n_up + n_down
    dates = pd.bdate_range("2024-01-01", periods=total)
    up = np.linspace(100.0, 190.0, n_up)
    down = np.linspace(188.0, 162.0, n_down)
    close = np.concatenate([up, down])
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.5
    low = np.minimum(open_, close) - 0.5
    vol = np.full(total, 120_000.0)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def planted_frames(n_stocks: int = 20, n_bars: int = 500, seed: int = 123) -> dict[str, pd.DataFrame]:
    """Noisy random walks (sigma=1.5%) where ~3% of bars are up days on 3x volume followed by +20% over 15 bars."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_bars)
    frames: dict[str, pd.DataFrame] = {}

    # Shared rising benchmark
    b_ret = rng.normal(0.0003, 0.008, size=n_bars)
    bench_close = 18000.0 * np.exp(np.cumsum(b_ret))

    for s in range(n_stocks):
        sym = f"SYN{s:02d}.NS"
        rets = rng.normal(0.0, 0.015, size=n_bars)
        vol = rng.uniform(90_000, 110_000, size=n_bars)

        # Plant clean +20% rallies after 3x volume up bars
        i = 60
        while i < n_bars - 80:
            if rng.random() < 0.03:
                rets[i] = 0.025  # up day
                vol[i] = 350_000.0  # > 3x volume
                # +20% over next 15 bars with minimal drawdown
                step_ret = np.log(1.22) / 15.0
                rets[i + 1 : i + 16] = step_ret
                i += 20
            else:
                i += 1

        close = 100.0 * np.exp(np.cumsum(rets))
        open_ = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_, close) * 1.004
        low = np.minimum(open_, close) * 0.996

        frames[sym] = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
                "bench_close": bench_close,
            },
            index=dates,
        )

    return frames
