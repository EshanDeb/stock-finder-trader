"""Offline tests for unified monthly_deploy_plan, NAV units, cap trims, and rolling windows."""

from __future__ import annotations

from stock_analyzer.portfolio_backtest import (
    monthly_deploy_plan,
    run_portfolio_backtest,
    run_rolling_windows,
)
from tests.test_portfolio_and_replay_clean import _synthetic_stock


def test_monthly_deploy_plan_exact_rules():
    # Equity = 16L, 20 slots -> target = 80k
    # Cash = 150k -> fills 1 empty slot (80k), leaving 70k
    # Held winner A below target (50k -> gap 30k >= 20k) -> top up 30k
    # Held loser B below target (price <= avg_cost) -> NEVER top up!
    # Held winner C failing entry -> NEVER top up!
    held = [
        {"symbol": "A", "price": 120.0, "avg_cost": 100.0, "market_value": 50_000.0, "passes_entry": True},
        {"symbol": "B", "price": 90.0, "avg_cost": 100.0, "market_value": 50_000.0, "passes_entry": True},
        {"symbol": "C", "price": 130.0, "avg_cost": 100.0, "market_value": 50_000.0, "passes_entry": False},
    ]
    orders = monthly_deploy_plan(
        cash=150_000.0,
        equity=1_600_000.0,
        held_rows=held,
        candidates=["NEW1"],
        slots=20,
        top_up_winners=True,
    )
    assert orders == [("NEW1", 80_000.0, "buy"), ("A", 30_000.0, "top_up")]

    # When 2 candidates qualify and remaining 70k >= 0.5*target (40k), fills second slot first
    orders_two = monthly_deploy_plan(
        cash=150_000.0,
        equity=1_600_000.0,
        held_rows=held,
        candidates=["NEW1", "NEW2"],
        slots=20,
        top_up_winners=True,
    )
    assert orders_two == [("NEW1", 80_000.0, "buy"), ("NEW2", 70_000.0, "buy")]

    # Cash < 0.5 * target (30k < 40k) -> skips empty slot, still allows top-up >= 20k (0.25 * target)
    orders_small = monthly_deploy_plan(
        cash=30_000.0,
        equity=1_600_000.0,
        held_rows=held,
        candidates=["NEW1"],
        slots=20,
        top_up_winners=True,
    )
    assert orders_small == [("A", 30_000.0, "top_up")]


def test_unified_backtest_nav_and_cap_trim():
    universe = {f"STK{i}.NS": _synthetic_stock(seed=500 + i, n_bars=460, drift=0.0012) for i in range(6)}
    res = run_portfolio_backtest(
        universe,
        strategy="momentum_12m",
        mode="unified",
        initial_capital=1_000_000.0,
        monthly_addition=100_000.0,
        n_slots=4,
        trim_above_pct=0.10,
        trim_to_pct=0.07,
        top_up_winners=True,
        include_details=True,
    )
    assert res["mode"] == "unified"
    assert res["initial_capital"] == 1_000_000.0
    assert res["monthly_addition"] == 100_000.0
    assert res["total_contributed"] > 1_000_000.0
    assert res["nav_end"] > 0
    assert res["xirr_pct"] is not None
    assert res["max_drawdown_pct"] <= 0.0


def test_rolling_windows_summary():
    universe = {f"STK{i}.NS": _synthetic_stock(seed=600 + i, n_bars=900, drift=0.0008) for i in range(6)}
    out = run_rolling_windows(
        universe,
        strategy="momentum_12m",
        initial_capital=500_000.0,
        monthly_addition=50_000.0,
        n_slots=4,
        window_months=12,
        n_windows=5,
    )
    assert out["n_windows"] == 5
    s = out["summary"]
    assert s["worst_xirr_pct"] <= s["median_xirr_pct"] <= s["best_xirr_pct"]
    assert s["worst_nav_dd_pct"] <= s["median_nav_dd_pct"] <= s["best_nav_dd_pct"]
