"""Research toolkit tests: labels, causal features, planted effect, reload roundtrip, loss taxonomy (§17)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_analyzer.config import Config
from stock_analyzer.indicators import add_indicators
from stock_analyzer.research import analysis
from stock_analyzer.research.dataset import build_dataset, load_dataset
from stock_analyzer.research.features import compute_features
from stock_analyzer.research.labels import compute_labels
from tests.fixtures import planted_frames, uptrend_breakout


def test_label_known_outcomes():
    dates = pd.bdate_range("2025-01-01", periods=80)
    # Bar 0: close 100 -> bar 5 hits 116 (+16%) before any -7% drop -> good_entry True
    close = np.full(80, 100.0)
    high = np.full(80, 101.0)
    low = np.full(80, 99.0)
    high[5] = 116.0
    close[5] = 115.0

    # Bar 10: close 100 -> bar 12 drops to 91 (-9%) before bar 15 hits 120 -> good_entry False
    low[12] = 91.0
    high[15] = 120.0

    df = pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": 1000.0}, index=dates)
    labs = compute_labels(df, horizon=60, target_pct=0.15, max_dd_pct=0.07)

    assert bool(labs["label_valid"].iloc[0]) is True
    assert bool(labs["good_entry"].iloc[0]) is True
    assert float(labs["bars_to_target"].iloc[0]) == 5.0

    assert bool(labs["label_valid"].iloc[10]) is True
    assert bool(labs["good_entry"].iloc[10]) is False

    # Last 60 bars cannot have full 60-bar forward window
    assert bool(labs["label_valid"].iloc[-1]) is False


def test_features_strictly_causal():
    cfg = Config()
    df = uptrend_breakout()
    df["bench_close"] = np.linspace(18000.0, 21000.0, len(df))
    cut = 240

    f_full = compute_features(add_indicators(df, cfg)).iloc[cut]
    f_trunc = compute_features(add_indicators(df.iloc[: cut + 1], cfg)).iloc[cut]

    for col in f_full.index:
        v1, v2 = f_full[col], f_trunc[col]
        if pd.isna(v1) and pd.isna(v2):
            continue
        if isinstance(v1, (bool, np.bool_)):
            assert bool(v1) == bool(v2), f"Feature {col} differed at cut"
        else:
            assert abs(float(v1) - float(v2)) < 1e-9, f"Feature {col} differed at cut: {v1} vs {v2}"


def test_dataset_build_split_planted_effect_and_roundtrip(tmp_path):
    frames = planted_frames(n_stocks=20, n_bars=460, seed=123)
    ds, meta = build_dataset(frames=frames, out_dir=tmp_path)

    assert len(ds) > 1000
    assert set(ds["split_stock"].unique()) == {"train", "test"}
    assert set(ds["split_time"].unique()) == {"train", "test"}

    # Reload roundtrip
    ds2, meta2 = load_dataset(tmp_path)
    assert len(ds2) == len(ds)
    assert meta2["rows"] == meta["rows"]

    # Planted effect: volume_surge 'yes' lift > 1.3 in both splits and stable
    cr = analysis.conditional_rates(ds, "volume_surge", split="stock", bucket_edges=meta["bucket_edges"], min_bucket=20)
    yes_bucket = next(b for b in cr["buckets"] if b["bucket"] == "yes")
    assert yes_bucket["train"]["lift"] > 1.3
    assert yes_bucket["test"]["lift"] > 1.3
    assert yes_bucket["stable"] is True

    # Rule "vol_ratio > 2.5" holds; "rsi > 50" does not hold
    r_hold = analysis.test_rule(ds, "vol_ratio > 2.5", why="planted surge", split="stock", log=False, min_n=15)
    assert r_hold["verdict"] == "holds"

    r_noise = analysis.test_rule(ds, "rsi > 50", why="random rsi", split="stock", log=False, min_n=15)
    assert r_noise["verdict"] != "holds"


def test_loss_taxonomy_categories():
    dates = pd.bdate_range("2025-01-01", periods=10)
    ds = pd.DataFrame(
        {
            "symbol": ["A.NS"] * 10,
            "date": dates,
            "ext_sma50_atr": [1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "rsi": [55.0, 80.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0],
            "fwd_ret_60": [0.02, -0.05, 0.02, 0.15, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            "market_above_200": [True, True, True, True, False, True, True, True, True, True],
        }
    )
    trades = pd.DataFrame(
        [
            {"symbol": "A.NS", "EntryTime": str(dates[0].date()), "ExitTime": str(dates[5].date()), "PnL": 5000.0, "BarsHeld": 10},
            {"symbol": "A.NS", "EntryTime": str(dates[1].date()), "ExitTime": str(dates[6].date()), "PnL": -2000.0, "BarsHeld": 12},
            {"symbol": "A.NS", "EntryTime": str(dates[2].date()), "ExitTime": str(dates[6].date()), "PnL": -1500.0, "BarsHeld": 3},
            {"symbol": "A.NS", "EntryTime": str(dates[0].date()), "ExitTime": str(dates[3].date()), "PnL": -1000.0, "BarsHeld": 12},
            {"symbol": "A.NS", "EntryTime": str(dates[0].date()), "ExitTime": str(dates[4].date()), "PnL": -1200.0, "BarsHeld": 12},
            {"symbol": "A.NS", "EntryTime": str(dates[0].date()), "ExitTime": str(dates[5].date()), "PnL": -800.0, "BarsHeld": 12},
        ]
    )
    tax = analysis.loss_taxonomy(trades, ds)
    counts = {c["category"]: c["count"] for c in tax["categories"]}
    assert counts["winner"] == 1
    assert counts["bought_extended"] == 1
    assert counts["false_breakout"] == 1
    assert counts["shaken_out"] == 1
    assert counts["market_drawdown"] == 1
    assert counts["other"] == 1
