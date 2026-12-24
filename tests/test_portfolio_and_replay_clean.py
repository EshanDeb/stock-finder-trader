"""Offline tests for clean half-sell / strict-exit replay and portfolio backtester."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stock_analyzer.config import Config
from stock_analyzer.portfolio_backtest import PORTFOLIO_STRATEGIES, run_portfolio_backtest
from stock_analyzer.replay import simulate
from stock_analyzer.strategies import CustomStrategy, CustomStrategySpec, get_strategy
from stock_analyzer.strategies.custom import RuleNode


def _synthetic_stock(seed: int, n_bars: int = 420, drift: float = 0.0008, vol: float = 0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_bars)
    rets = rng.normal(drift, vol, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0.0, 0.003, size=n_bars))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n_bars)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n_bars)))
    volume = rng.uniform(80_000, 200_000, size=n_bars)
    bench = 1000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, size=n_bars)))
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low, "close": close, "volume": volume, "bench_close": bench},
        index=dates,
    )


def test_investor_half_sell_and_strict_strategy_exit():
    # Construct deterministic series: 10 flat bars -> 15 rising bars (BUY) -> 10 falling bars (SELL) -> 5 flat bars -> 10 falling (SELL)
    n = 50
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = np.array(
        [100.0] * 10
        + [110.0] * 15
        + [90.0] * 10
        + [100.0] * 5
        + [90.0] * 10
    )
    df = pd.DataFrame(
        {"open": close, "high": close + 1.0, "low": close - 1.0, "close": close, "volume": np.full(n, 100_000.0)},
        index=dates,
    )
    spec = CustomStrategySpec(
        key="simple_thresh",
        name="Simple Threshold",
        entry=RuleNode(op=">", left="close", right=105.0),
        exit=RuleNode(op="<", left="close", right=95.0),
        stop_atr_mult=3.0,
    )
    strat = CustomStrategy(spec)
    cfg = Config()
    ind = strat.indicators(df)

    res = simulate(
        ind,
        cfg=cfg,
        symbol="TEST.NS",
        start_idx=5,
        cash=100_000.0,
        sizing="investor",
        trim_amount=0.0,
        sell_fraction=0.5,
        strict_strategy_exit=True,
        add_cooldown_bars=5,
        strategy=strat,
    )

    buy_actions = [a for s in res["steps"] for a in s["actions"] if a["type"] == "BUY"]
    trim_actions = [a for s in res["steps"] for a in s["actions"] if a["type"] == "TRIM"]
    sell_actions = [a for s in res["steps"] for a in s["actions"] if a["type"] == "SELL"]

    assert len(buy_actions) == 3
    # Each sell transition sells 50% of remaining shares (never spam-sells every day while < 95)
    assert len(trim_actions) == 2
    assert len(sell_actions) == 0
    # Second half-sell qty should be roughly half of the first half-sell qty
    ratio = trim_actions[1]["qty"] / trim_actions[0]["qty"]
    assert 0.48 <= ratio <= 0.52


def test_strict_strategy_exit_avoids_warning_whipsaw_on_golden_cross():
    df = _synthetic_stock(seed=7, n_bars=420, drift=0.0012, vol=0.012)
    cfg = Config()
    strat = get_strategy("golden_cross", cfg)
    ind = strat.indicators(df)

    res_strict = simulate(
        ind,
        cfg=cfg,
        symbol="UP.NS",
        start_idx=220,
        cash=100_000.0,
        sizing="investor",
        trim_amount=0.0,
        sell_fraction=1.0,
        strict_strategy_exit=True,
        add_cooldown_bars=5,
        strategy=strat,
    )
    # In a steady synthetic uptrend, strict golden_cross should have very few exits
    sells = [a for s in res_strict["steps"] for a in s["actions"] if a["type"] == "SELL"]
    assert len(sells) <= 3
    assert all("death_cross" in a["reason"] for a in sells)


@pytest.mark.parametrize("strategy", PORTFOLIO_STRATEGIES)
def test_portfolio_backtest_fixed_mode(strategy: str):
    universe = {f"STK{i}.NS": _synthetic_stock(seed=100 + i, drift=0.0005 + 0.0001 * i) for i in range(8)}
    res = run_portfolio_backtest(universe, strategy=strategy, mode="fixed", n_slots=4, exit_rank=6)
    assert res["strategy"] == strategy
    assert res["universe_size"] == 8
    assert res["slots_used"] == 4
    assert res["final_equity"] > 0
    assert res["cagr_pct"] is not None
    assert "survivorship_warning" in res


def test_portfolio_backtest_tranche_mode():
    universe = {f"STK{i}.NS": _synthetic_stock(seed=200 + i, drift=0.0007) for i in range(6)}
    res = run_portfolio_backtest(
        universe,
        strategy="momentum_12m_mkt",
        mode="tranche",
        tranche_amount=50_000.0,
        n_slots=4,
    )
    assert res["mode"] == "tranche"
    assert res["total_contributed"] > 0
    assert res["final_equity"] > 0
    assert res["xirr_pct"] is not None
