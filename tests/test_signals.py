"""Core data, indicator, check, and signal unit tests (§17)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from stock_analyzer.config import Config
from stock_analyzer.data import _clean, normalize_symbol
from stock_analyzer.indicators import add_indicators, atr, rsi
from stock_analyzer.signals import evaluate
from tests.fixtures import choppy_flat, downtrend, rollover, uptrend_breakout


def test_normalize_symbol():
    assert normalize_symbol("sailife") == "SAILIFE.NS"
    assert normalize_symbol("RELIANCE.NS") == "RELIANCE.NS"
    assert normalize_symbol("^NSEI") == "^NSEI"


def test_clean_drops_phantom_rows_and_tz():
    dates = pd.date_range("2025-01-01", periods=4, tz="Asia/Kolkata")
    df = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0],
            "High": [102.0, 101.0, 104.0, 105.0],
            "Low": [99.0, 101.0, 101.0, 102.0],
            "Close": [101.0, 101.0, np.nan, 104.0],
            "Volume": [1000.0, 0.0, 500.0, 2000.0],
        },
        index=dates,
    )
    cleaned = _clean(df)
    assert cleaned.index.tz is None
    assert len(cleaned) == 2
    assert list(cleaned.columns) == ["open", "high", "low", "close", "volume"]


def test_indicator_sanity():
    df = uptrend_breakout()
    cfg = Config()
    ind = add_indicators(df, cfg)
    valid_rsi = ind["rsi"].dropna()
    assert (valid_rsi >= 0).all() and (valid_rsi <= 100).all()
    assert (ind["atr"].dropna() > 0).all()
    # prior_high excludes today
    assert ind["prior_high"].iloc[-1] < ind["high"].iloc[-1]
    # last `width` bars are never pivots
    assert not ind["pivot_high"].iloc[-cfg.pivot_width :].any()
    assert not ind["pivot_low"].iloc[-cfg.pivot_width :].any()


def test_rsi_extremes():
    up = pd.Series(np.linspace(10.0, 100.0, 40))
    dn = pd.Series(np.linspace(100.0, 10.0, 40))
    assert round(float(rsi(up, 14).iloc[-1]), 4) == 100.0
    assert round(float(rsi(dn, 14).iloc[-1]), 4) == 0.0


def test_atr_flat_series():
    n = 40
    df = pd.DataFrame(
        {
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [1000.0] * n,
        }
    )
    assert abs(float(atr(df, 14).iloc[-1]) - 2.0) < 1e-6


def test_breakout_fixture_buys_with_valid_plan():
    cfg = Config()
    ind = add_indicators(uptrend_breakout(), cfg)
    sig = evaluate(ind, cfg, symbol="TEST.NS")
    assert sig["signal"] == "BUY"
    tp = sig["trade_plan"]
    assert tp is not None
    assert tp["stop"] < tp["entry"] < tp["target"]
    assert tp["reward_risk"] >= 2.0


def test_choppy_and_downtrend_never_buy():
    cfg = Config()
    for df in (choppy_flat(), downtrend()):
        ind = add_indicators(df, cfg)
        sig = evaluate(ind, cfg, symbol="TEST.NS")
        assert sig["signal"] != "BUY"


def test_short_history_regime_na_and_notes():
    cfg = Config()
    df = uptrend_breakout().iloc[-120:]
    ind = add_indicators(df, cfg)
    sig = evaluate(ind, cfg, symbol="SHORT.NS")
    assert sig["signal"] != "BUY"
    ma_stack = next(c for c in sig["checks"] if c["name"] == "ma_stack")
    assert ma_stack["status"] == "NA"
    assert len(sig["notes"]) > 0


def test_shorter_long_ma_allows_buy_on_150_bars():
    cfg = Config(long_ma=100)
    df = uptrend_breakout(n_trend=134, n_base=15)
    assert len(df) == 150
    ind = add_indicators(df, cfg)
    sig = evaluate(ind, cfg, symbol="SHORT150.NS")
    assert sig["signal"] == "BUY"


def test_relative_strength_passes_vs_weak_benchmark():
    cfg = Config()
    df = uptrend_breakout()
    df["bench_close"] = np.linspace(20000.0, 17000.0, len(df))
    ind = add_indicators(df, cfg)
    sig = evaluate(ind, cfg, symbol="STRONG.NS")
    rs = next(c for c in sig["checks"] if c["name"] == "relative_strength")
    assert rs["status"] == "PASS"


def test_market_filter_blocks_falling_and_allows_rising():
    df = uptrend_breakout()
    cfg = Config(market_filter=True)

    df_fall = df.copy()
    df_fall["bench_close"] = np.linspace(22000.0, 17000.0, len(df))
    sig_fall = evaluate(add_indicators(df_fall, cfg), cfg, symbol="TEST.NS")
    assert sig_fall["signal"] != "BUY"

    df_rise = df.copy()
    df_rise["bench_close"] = np.linspace(17000.0, 22000.0, len(df))
    sig_rise = evaluate(add_indicators(df_rise, cfg), cfg, symbol="TEST.NS")
    assert sig_rise["signal"] == "BUY"


def test_default_config_and_rs_gate():
    cfg = Config()
    assert cfg.use_target is False
    assert cfg.market_filter is False
    assert "squeeze_release" not in cfg.enabled_triggers

    cfg_rs = Config(rs_as_gate=True)
    df = uptrend_breakout()
    df["bench_close"] = np.linspace(20000.0, 17000.0, len(df))
    sig = evaluate(add_indicators(df, cfg_rs), cfg_rs, symbol="TEST.NS")
    rs = next(c for c in sig["checks"] if c["name"] == "relative_strength")
    assert rs["group"] == "regime"


def test_rollover_json_serialisable_and_python_bool():
    cfg = Config()
    ind = add_indicators(rollover(), cfg)
    sig = evaluate(ind, cfg, symbol="ROLL.NS")
    bear = next(e for e in sig["exit_signals"] if e["name"] == "macd_bear_cross")
    assert type(bear["active"]) is bool
    encoded = json.dumps(sig)
    assert "NaN" not in encoded
