"""Offline tests for Monthly Finder / Action Sheet."""

from __future__ import annotations

from stock_analyzer.finder import compute_finder, parse_chartink_symbols
from tests.test_portfolio_and_replay_clean import _synthetic_stock


def test_parse_chartink_symbols_filters_etfs_and_dedupes():
    raw = "SAILIFE, AZAD, LIQUIDBEES, LIQUIDCASE, BANKBEES, GOLDBEES, HDFCSML250, CASHIETF, SBILIQETF, SAILIFE.NS, DIVISLAB"
    clean, skipped = parse_chartink_symbols(raw)
    assert clean == ["SAILIFE.NS", "AZAD.NS", "BANKBEES.NS", "GOLDBEES.NS", "DIVISLAB.NS"]
    assert set(skipped) == {"LIQUIDBEES", "LIQUIDCASE", "HDFCSML250", "CASHIETF", "SBILIQETF"}


def test_finder_fresh_start_generates_ranked_buys():
    universe = {f"STK{i}.NS": _synthetic_stock(seed=700 + i, n_bars=400, drift=0.001 + 0.0002 * i) for i in range(8)}
    res = compute_finder(universe, strategy="momentum_12m", cash=400_000.0, holdings=[], n_slots=4)
    assert res["universe_size"] == 8
    assert res["target_per_slot"] == 100_000.0
    buys = [a for a in res["actions"] if a["action"] == "BUY"]
    assert 1 <= len(buys) <= 4
    assert all(a["stop_ref"] is not None for a in buys)
    assert len(res["ranked_top"]) > 0
    assert any("exit_rank" in w for w in res["warnings"])


def test_finder_handles_sell_trim_and_top_up():
    # Create one strong winner and one falling loser
    winner = _synthetic_stock(seed=801, n_bars=400, drift=0.0025, vol=0.01)
    loser = _synthetic_stock(seed=802, n_bars=400, drift=-0.0025, vol=0.01)
    mid = _synthetic_stock(seed=803, n_bars=400, drift=0.0015, vol=0.01)
    universe = {"WIN.NS": winner, "LOSE.NS": loser, "MID.NS": mid}

    win_px = float(winner["close"].iloc[-1])
    lose_px = float(loser["close"].iloc[-1])
    mid_px = float(mid["close"].iloc[-1])

    # Holdings: WIN > 10% cap -> TRIM; LOSE below SMA200 -> SELL; MID winner below target -> TOP_UP
    holdings = [
        {"symbol": "WIN", "qty": int(500_000 / win_px), "avg_cost": win_px * 0.7},
        {"symbol": "LOSE", "qty": int(100_000 / lose_px), "avg_cost": lose_px * 1.2},
        {"symbol": "MID", "qty": int(20_000 / mid_px), "avg_cost": mid_px * 0.8},
    ]
    res = compute_finder(
        universe,
        strategy="momentum_12m",
        cash=100_000.0,
        holdings=holdings,
        n_slots=20,
        trim_above_pct=0.10,
        trim_to_pct=0.07,
        top_up_winners=True,
    )
    by_sym = {a["symbol"]: a["action"] for a in res["actions"]}
    assert by_sym.get("LOSE.NS") == "SELL"
    assert by_sym.get("WIN.NS") == "TRIM"
    assert len(res["held_status"]) == 3
