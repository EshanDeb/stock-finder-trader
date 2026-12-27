"""The lab must trade exactly like the Paper Bot replay, or its comparisons mean nothing."""

import numpy as np
import pandas as pd
import pytest

from stock_analyzer.paper_bot import replay_paper_bot
from stock_analyzer.research.momentum_lab import Rules, build_panels, simulate


def test_lab_matches_paper_bot_replay():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2023-01-02", periods=600)

    def walk(drift):
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.025, len(idx))))
        open_ = close * (1 + rng.normal(0, 0.005, len(idx)))
        return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.01,
                             "low": np.minimum(open_, close) * 0.99, "close": close, "volume": 2e6}, index=idx)

    frames = {f"S{i}.NS": walk(rng.uniform(-0.001, 0.003)) for i in range(60)}
    nifty = walk(0.0003)
    replay = replay_paper_bot(months=12, price_frames=frames, nifty_df=nifty, bench_frames={})
    lab = simulate(build_panels(frames, nifty["close"]), Rules(universe_size=None),
                   start=replay["nav_history"][0]["date"])
    expected = [row["bot_equity"] for row in replay["nav_history"]]
    assert len(set(expected)) > 100  # it did trade
    assert lab["nav"].to_numpy() == pytest.approx(expected, abs=0.02)
