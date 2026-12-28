"""Regression tests: corporate actions, stale/partial data, ledger corruption, tax set-off."""

from __future__ import annotations

import pandas as pd
import pytest

from stock_analyzer.paper_bot import _estimate_net_tax, init_state, run_daily
from tests.test_paper_bot import _extend_bar, _make_df

NIFTY = _make_df(drift=0.0005, start=20000.0, end_date="2026-12-23")


def _run(path, frames, day, nifty=None):
    nifty = NIFTY if nifty is None else nifty
    return run_daily(base_dir=path, price_frames=frames, nifty_df=nifty.loc[:day], bench_frames={"NIFTYBEES.NS": frames["AAA.NS"]})


def _next_day(df, date="2026-12-23"):
    c = float(df["close"].iloc[-1])
    return _extend_bar(df, date, c, c * 1.01, c * 0.99, c)


def _bought(path):
    """Queue on 22 Dec, fill on 23 Dec."""
    init_state(base_dir=path)
    d1 = _make_df(drift=0.004, end_date="2026-12-22")
    _run(path, {"AAA.NS": d1}, "2026-12-22")
    d2 = _next_day(d1)
    return d2, _run(path, {"AAA.NS": d2}, "2026-12-23")


def test_split_restates_holding_instead_of_stopping_out(tmp_path):
    d2, before = _bought(tmp_path)
    split = d2.copy()
    split[["open", "high", "low", "close"]] /= 2.0  # 1:1 bonus, whole history re-adjusted
    after = _run(tmp_path, {"AAA.NS": _next_day(split, "2026-12-24")}, "2026-12-24", _next_day(NIFTY, "2026-12-24"))

    old, new = before["holdings"][0], after["holdings"][0]
    assert new["qty"] == old["qty"] * 2
    assert new["avg_cost"] == pytest.approx(old["avg_cost"] / 2, abs=0.01)
    assert new["effective_stop"] < new["last_close"]
    assert not [o for o in after["pending_orders"] if o["action"] == "SELL"]
    assert after["equity"] == pytest.approx(before["equity"], rel=0.001)
    nifty_bees = next(b for b in after["benchmarks"] if b["symbol"] == "NIFTYBEES.NS")
    assert nifty_bees["return_pct"] > -5.0


def test_lagging_index_feed_does_not_misdate_the_run(tmp_path):
    init_state(base_dir=tmp_path)
    d1 = _make_df(drift=0.004, end_date="2026-12-22")
    snap = _run(tmp_path, {"AAA.NS": d1}, "2026-12-21")
    assert snap["last_run_date"] == "2026-12-22"


def test_stale_stock_never_fills_at_an_old_open(tmp_path):
    init_state(base_dir=tmp_path)
    stale = _make_df(drift=0.004, end_date="2026-12-22")
    others = {f"O{i}.NS": _make_df(drift=-0.001, end_date="2026-12-22") for i in range(9)}
    _run(tmp_path, {"AAA.NS": stale, **others}, "2026-12-22")
    frames = {"AAA.NS": stale, **{k: _next_day(v) for k, v in others.items()}}
    snap = _run(tmp_path, frames, "2026-12-23")
    assert snap["holdings"] == [] and snap["trades"] == [] and snap["pending_orders"] == []


def test_partial_or_older_data_leaves_ledger_untouched(tmp_path):
    d2, _ = _bought(tmp_path)
    ledger = (tmp_path / "state.json").read_text()
    with pytest.raises(RuntimeError, match="older than the last run"):
        _run(tmp_path, {"AAA.NS": d2.iloc[:-1]}, "2026-12-22")
    frames = {"AAA.NS": _next_day(d2, "2026-12-24"), "B.NS": d2, "C.NS": d2}
    frames["D.NS"] = _next_day(d2, "2026-12-24")
    with pytest.raises(RuntimeError, match="have a"):
        _run(tmp_path, frames, "2026-12-23")
    assert (tmp_path / "state.json").read_text() == ledger


def test_corrupt_trades_file_is_not_overwritten(tmp_path):
    init_state(base_dir=tmp_path)
    (tmp_path / "trades.json").write_text("<<<<<<< merge conflict")
    with pytest.raises(RuntimeError, match="Corrupt"):
        _run(tmp_path, {"AAA.NS": _make_df(end_date="2026-12-22")}, "2026-12-22")
    assert (tmp_path / "trades.json").read_text().startswith("<<<<<<<")


def test_short_term_loss_offsets_long_term_gain():
    trades = [
        {"action": "SELL", "pnl": 100_000.0, "hold_days": 400},
        {"action": "SELL", "pnl": -40_000.0, "hold_days": 30},
    ]
    assert _estimate_net_tax(trades) == 60_000.0 * 0.125


def test_monthly_sip_is_unitized_and_slot_scales_with_equity(tmp_path):
    init_state(base_dir=tmp_path)
    dec_df = _make_df(drift=0.004, end_date="2026-12-31")
    snap_dec = _run(tmp_path, {"AAA.NS": dec_df}, "2026-12-31")
    assert snap_dec["total_contributed"] == pytest.approx(1_000_000.0)
    assert snap_dec["effective_slot_size"] == pytest.approx(50_000.0)

    # First bar of January triggers exactly +50,000 SIP without changing NAV return
    jan_df = _next_day(dec_df, "2027-01-01")
    nifty_jan = _next_day(NIFTY, "2027-01-01")
    snap_jan = _run(tmp_path, {"AAA.NS": jan_df}, "2027-01-01", nifty_jan)
    assert snap_jan["total_contributed"] == pytest.approx(1_050_000.0)
    assert snap_jan["effective_slot_size"] == pytest.approx(snap_jan["equity"] / 20.0, abs=0.05)
    assert snap_jan["effective_slot_size"] > 50_000.0
    # Re-running the same January bar must NOT double-deposit the SIP
    snap_jan2 = _run(tmp_path, {"AAA.NS": jan_df}, "2027-01-01", nifty_jan)
    assert snap_jan2["total_contributed"] == pytest.approx(1_050_000.0)
    # Deposit itself must not fake profit (ETF and bot stay near 0% return on flat fill bar)
    etf = next(b for b in snap_jan["benchmarks"] if b["symbol"] == "NIFTYBEES.NS")
    assert etf["value"] == pytest.approx(1_050_000.0, rel=0.005)
    assert abs(etf["return_pct"]) < 1.0
