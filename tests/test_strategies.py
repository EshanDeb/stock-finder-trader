"""Strategy registry, behaviour, replay compatibility, and API tests (§17)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from stock_analyzer import api
from stock_analyzer.config import Config
from stock_analyzer.replay import simulate
from stock_analyzer.strategies import DEFAULT_STRATEGY, STRATEGIES, PositionView, get_strategy, list_strategies
from tests.fixtures import choppy_flat, downtrend, uptrend_breakout

REQUIRED_KEYS = {
    "symbol",
    "strategy",
    "as_of",
    "bars",
    "close",
    "signal",
    "reason",
    "confidence",
    "confluence_score",
    "layers",
    "checks",
    "exit_signals",
    "trade_plan",
    "notes",
    "config",
}


def test_strategy_registry():
    listed = list_strategies()
    keys = {s["key"] for s in listed if not s.get("custom")}
    assert keys == {"trend_breakout", "turtle", "connors_rsi2", "golden_cross", "weekly_fractals"}
    assert sum(1 for s in listed if s["default"]) == 1
    assert DEFAULT_STRATEGY == "trend_breakout"


def test_common_schema_for_all_strategies_on_three_fixtures():
    cfg = Config()
    fixtures = [uptrend_breakout(), choppy_flat(), downtrend()]
    for key in STRATEGIES:
        strat = get_strategy(key, cfg)
        for df in fixtures:
            ind = strat.indicators(df)
            sig = strat.evaluate(ind, symbol="TEST.NS")
            assert REQUIRED_KEYS.issubset(sig.keys())
            assert sig["strategy"]["key"] == key
            assert sig["signal"] in ("BUY", "WAIT", "SELL")


def test_turtle_buy_and_donchian_exit():
    cfg = Config()
    strat = get_strategy("turtle", cfg)
    ind = strat.indicators(uptrend_breakout())
    sig = strat.evaluate(ind, symbol="TURT.NS")
    assert sig["signal"] == "BUY"

    # Crash below 10-bar low
    crashed = ind.copy()
    crashed.iloc[-1, crashed.columns.get_loc("close")] = float(crashed["dc_exit_low"].iloc[-1]) - 5.0
    pv = PositionView(avg_entry=180.0, stop=170.0, entry_idx=280, bars_held=5, lots=1)
    _, ex_reason = strat.manage(crashed, pv, sig)
    assert ex_reason == "donchian_exit"


def test_connors_rsi2_buy_on_dip_and_exit_above_sma5():
    cfg = Config()
    strat = get_strategy("connors_rsi2", cfg)

    # Strong uptrend then sharp 3-day dip (still above SMA200)
    dates = pd.bdate_range("2024-01-01", periods=250)
    close = np.linspace(100.0, 200.0, 247)
    dip = np.array([196.0, 191.0, 185.0])
    c = np.concatenate([close, dip])
    df = pd.DataFrame(
        {"open": c, "high": c + 1.0, "low": c - 1.0, "close": c, "volume": np.full(250, 100_000.0)},
        index=dates,
    )
    ind = strat.indicators(df)
    sig = strat.evaluate(ind, symbol="CONN.NS")
    assert sig["signal"] == "BUY"

    # Bounce above SMA5 -> above_sma5 exit
    bounced = ind.copy()
    bounced.iloc[-1, bounced.columns.get_loc("close")] = float(bounced["sma_exit"].iloc[-1]) + 5.0
    pv = PositionView(avg_entry=185.0, stop=175.0, entry_idx=248, bars_held=2, lots=1)
    _, ex_reason = strat.manage(bounced, pv, sig)
    assert ex_reason == "above_sma5"


def test_golden_cross_buy_and_sell_states():
    cfg = Config()
    strat = get_strategy("golden_cross", cfg)
    assert strat.evaluate(strat.indicators(uptrend_breakout()), "UP.NS")["signal"] == "BUY"
    assert strat.evaluate(strat.indicators(downtrend()), "DN.NS")["signal"] == "SELL"


def test_replay_runs_every_strategy():
    cfg = Config()
    df = uptrend_breakout()
    for key in STRATEGIES:
        strat = get_strategy(key, cfg)
        ind = strat.indicators(df)
        res = simulate(ind, cfg, symbol="TEST.NS", start_idx=len(ind) - 25, strategy=strat)
        assert res["strategy"]["key"] == key
        assert len(res["steps"]) == 25


def test_api_strategy_param_and_422_on_unknown(monkeypatch):
    df = uptrend_breakout()
    monkeypatch.setattr(api, "fetch_ohlcv", lambda sym, years=2.0, refresh=False: df.copy())
    monkeypatch.setattr(api, "attach_benchmark", lambda d, b, years=2.0, refresh=False: d.copy())
    client = TestClient(api.app)

    r_ok = client.get("/analyze/TEST?strategy=turtle")
    assert r_ok.status_code == 200
    assert r_ok.json()["strategy"]["key"] == "turtle"

    r_bad = client.get("/analyze/TEST?strategy=nonexistent")
    assert r_bad.status_code == 422


def test_weekly_fractals_is_strictly_causal():
    from stock_analyzer.indicators import weekly_fractals

    dates = pd.bdate_range("2024-01-01", periods=150)
    wave = 100.0 + 15.0 * np.sin(np.linspace(0, 8 * np.pi, len(dates))) + np.linspace(0, 20.0, len(dates))
    base = pd.DataFrame(
        {
            "open": wave,
            "high": wave + 2.0,
            "low": wave - 2.0,
            "close": wave + 0.5,
            "volume": np.full(len(dates), 100_000.0),
        },
        index=dates,
    )
    fl_base, fh_base = weekly_fractals(base, width=2)
    assert fl_base.notna().any()
    assert fh_base.notna().any()

    # Mutate the last 10 business days (~2 weeks) dramatically — past values must not change
    mutated = base.copy()
    mutated.iloc[-10:, mutated.columns.get_loc("high")] *= 10.0
    mutated.iloc[-10:, mutated.columns.get_loc("low")] *= 0.1
    mutated.iloc[-10:, mutated.columns.get_loc("close")] *= 5.0
    fl_mut, fh_mut = weekly_fractals(mutated, width=2)

    cutoff = base.index[-10]
    pd.testing.assert_series_equal(fl_base.loc[:cutoff].iloc[:-1], fl_mut.loc[:cutoff].iloc[:-1])
    pd.testing.assert_series_equal(fh_base.loc[:cutoff].iloc[:-1], fh_mut.loc[:cutoff].iloc[:-1])

    # Extending with future crashing weeks must leave every earlier bar untouched
    extra_idx = pd.bdate_range(base.index[-1] + pd.Timedelta(days=1), periods=25)
    extra = pd.DataFrame(
        {
            "open": np.full(25, 1.0),
            "high": np.full(25, 1.5),
            "low": np.full(25, 0.5),
            "close": np.full(25, 0.8),
            "volume": np.full(25, 100_000.0),
        },
        index=extra_idx,
    )
    extended = pd.concat([base, extra])
    fl_ext, fh_ext = weekly_fractals(extended, width=2)
    pd.testing.assert_series_equal(fl_base, fl_ext.reindex(base.index))
    pd.testing.assert_series_equal(fh_base, fh_ext.reindex(base.index))


def test_weekly_fractals_evaluate_and_manage():
    cfg = Config()
    strat = get_strategy("weekly_fractals", cfg)
    ind = strat.indicators(uptrend_breakout())

    # Force a clean BUY setup: close > sma_long, near w_frac_low, >=8% room to w_frac_high
    buy_ind = ind.copy()
    last = buy_ind.index[-1]
    buy_ind.loc[last, "sma_long"] = 100.0
    buy_ind.loc[last, "w_frac_low"] = 150.0
    buy_ind.loc[last, "w_frac_high"] = 200.0
    buy_ind.loc[last, "low"] = 151.0
    buy_ind.loc[last, "high"] = 155.0
    buy_ind.loc[last, "close"] = 152.0
    sig_buy = strat.evaluate(buy_ind, symbol="WF.NS")
    assert sig_buy["signal"] == "BUY"
    assert sig_buy["trade_plan"] is not None
    assert sig_buy["trade_plan"]["target"] == 200.0
    assert sig_buy["trade_plan"]["target_basis"] == "weekly_fractal_high"

    # Force fractal_high exit and monotonic trailing stop ratchet
    ex_ind = buy_ind.copy()
    ex_ind.loc[last, "low"] = 195.0
    ex_ind.loc[last, "close"] = 201.0
    ex_ind.loc[last, "high"] = 205.0
    ex_ind.loc[last, "wf_trail"] = 165.0
    sig_sell = strat.evaluate(ex_ind, symbol="WF.NS")
    assert sig_sell["signal"] == "SELL"
    assert any(es["name"] == "fractal_high" and es["active"] for es in sig_sell["exit_signals"])

    pv = PositionView(avg_entry=152.0, stop=140.0, entry_idx=len(ex_ind) - 5, bars_held=5, lots=1)
    new_stop, ex_reason = strat.manage(ex_ind, pv, sig_sell)
    assert new_stop == 165.0
    assert ex_reason == "fractal_high"

    # Trail lower than current stop must NOT loosen stop
    pv_tight = PositionView(avg_entry=152.0, stop=170.0, entry_idx=len(ex_ind) - 5, bars_held=5, lots=1)
    ex_ind.loc[last, "high"] = 180.0
    new_stop_2, ex_reason_2 = strat.manage(ex_ind, pv_tight, sig_buy)
    assert new_stop_2 is None
    assert ex_reason_2 is None


def test_portfolio_backtest_runs_weekly_fractals():
    from stock_analyzer.portfolio_backtest import run_portfolio_backtest

    strat = get_strategy("weekly_fractals", Config())
    df_a = uptrend_breakout()
    df_b = choppy_flat()
    res = run_portfolio_backtest(
        {"AAA.NS": df_a, "BBB.NS": df_b},
        strategy_obj=strat,
        mode="fixed",
        initial_capital=1_000_000.0,
        n_slots=2,
    )
    assert res["strategy"] == "weekly_fractals"
    assert "total_return_pct" in res
    assert "max_drawdown_pct" in res
    assert "nav_end" in res


def test_frama_channel_is_strictly_causal_and_portfolio_preset_runs():
    from stock_analyzer.indicators import frama_channel
    from stock_analyzer.portfolio_backtest import PORTFOLIO_STRATEGIES, run_portfolio_backtest

    assert "momentum_12m_frama_half" in PORTFOLIO_STRATEGIES
    df = uptrend_breakout()
    full = frama_channel(df, N=26, distance=1.5)
    for col in ("frama_filt", "frama_upper", "frama_lower", "frama_break_up", "frama_break_dn", "frama_state"):
        assert col in full.columns

    cut = int(len(df) * 0.7)
    trunc = frama_channel(df.iloc[:cut], N=26, distance=1.5)
    pd.testing.assert_frame_equal(full.iloc[:cut], trunc, check_dtype=True)

    res = run_portfolio_backtest(
        {"AAA.NS": uptrend_breakout(), "BBB.NS": choppy_flat()},
        strategy="momentum_12m_frama_half",
        mode="fixed",
        initial_capital=1_000_000.0,
        n_slots=2,
    )
    assert res["strategy"] == "momentum_12m_frama_half"
    assert "total_return_pct" in res
    assert "max_drawdown_pct" in res
