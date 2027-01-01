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


def test_limit_buy_misses_runaway_gap_and_fills_on_touch(tmp_path):
    init_state(base_dir=tmp_path)
    d1 = _make_df(drift=0.004, end_date="2026-12-22")
    s1 = _run(tmp_path, {"AAA.NS": d1}, "2026-12-22")
    lim = s1["pending_orders"][0]["limit_price"]
    assert lim == pytest.approx(float(d1["close"].iloc[-1]), abs=0.01)

    # Day 2 runs away above limit (low > limit) -> must NOT fill!
    gap_up = _extend_bar(d1, "2026-12-23", lim * 1.05, lim * 1.08, lim * 1.03, lim * 1.07)
    s2 = _run(tmp_path, {"AAA.NS": gap_up}, "2026-12-23")
    assert s2["holdings"] == []
    assert "limit missed" in s2["last_run_summary"]

    # Day 3 opens above new limit but dips down to touch it -> fills AT limit!
    new_lim = s2["pending_orders"][0]["limit_price"]
    touch = _extend_bar(gap_up, "2026-12-24", new_lim * 1.02, new_lim * 1.04, new_lim * 0.99, new_lim * 1.03)
    s3 = _run(tmp_path, {"AAA.NS": touch}, "2026-12-24", _next_day(NIFTY, "2026-12-24"))
    assert len(s3["holdings"]) == 1
    assert s3["trades"][0]["price"] == pytest.approx(new_lim, abs=0.02)


def test_manual_veto_skips_buy_and_logs_shadow_return(tmp_path):
    init_state(base_dir=tmp_path)
    d1 = _make_df(drift=0.004, end_date="2026-12-22")
    _run(tmp_path, {"AAA.NS": d1}, "2026-12-22")

    # Save veto directly to local vetoes.json before day-2 run (isolate from project .env)
    from stock_analyzer.paper_bot import add_veto
    add_veto("AAA.NS", reason="high pledge", days=90, base_dir=tmp_path, env_path=tmp_path / "no.env")

    d2 = _next_day(d1, "2026-12-23")
    s2 = _run(tmp_path, {"AAA.NS": d2}, "2026-12-23")
    assert s2["holdings"] == []
    assert s2["pending_orders"] == []
    assert len(s2["veto_log"]) == 1
    assert s2["veto_log"][0]["symbol"] == "AAA.NS"
    assert s2["veto_log"][0]["reason"] == "high pledge"
    assert len(s2["active_vetoes"]) == 1


def test_event_brief_detects_risk_flags_without_changing_orders(tmp_path):
    from stock_analyzer.event_brief import build_event_brief, detect_event_keywords

    headlines = [
        {"title": "Cupid enters NSE F&O segment; placed under ASM Stage I", "date": "2026-12-30", "source": "Livemint", "url": "https://example.com/1"},
        {"title": "Cupid shares plunge 23% on heavy short bets", "date": "2026-12-30", "source": "Upstox", "url": "https://example.com/2"},
    ]
    kw = detect_event_keywords(headlines)
    assert "F&O / derivatives event" in kw
    assert "Exchange surveillance (ASM/GSM/T2T)" in kw
    assert "Sharp selloff / circuit risk" in kw

    brief = build_event_brief(
        symbol="CUPID.NS",
        close=405.0,
        ext_sma200_pct=72.0,
        heavy_down_days_10d=2,
        stop_risk_pct=19.5,
        as_of="2026-12-24",
        use_llm=False,
        news_fn=lambda sym: headlines,
        earnings_fn=lambda sym, today=None: {"date": "2026-12-31", "days_away": 7},
    )
    assert brief["advisory_verdict"] == "REDUCE_SIZE"
    assert any("Earnings in 7d" in f for f in brief["risk_flags"])
    assert any("2 heavy down days" in f for f in brief["risk_flags"])
    assert any("+72%" in f for f in brief["risk_flags"])
    assert len(brief["headlines"]) == 2
