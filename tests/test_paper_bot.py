"""Offline unit tests for the autonomous Rs 10L Paper Bot & Total Market 751 universe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_analyzer.paper_bot import BENCHMARK_ETFS, init_state, load_bot_snapshot, run_daily
from stock_analyzer.universe import load_universe


def _make_df(n: int = 320, drift: float = 0.0025, start: float = 100.0, volume: float = 2_000_000.0, end_date: str = "2026-12-22") -> pd.DataFrame:
    idx = pd.bdate_range(end=end_date, periods=n)
    close = start * np.exp(np.cumsum(np.full(n, drift)))
    # Slight deterministic ripple so ATR > 0
    ripple = 1.0 + 0.008 * np.sin(np.arange(n) * 0.6)
    c = close * ripple
    o = c * 0.996
    h = c * 1.012
    l = c * 0.988
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": np.full(n, volume)}, index=idx)


def _extend_bar(df: pd.DataFrame, date_str: str, o: float, h: float, l: float, c: float, v: float = 2_000_000.0) -> pd.DataFrame:
    row = pd.DataFrame({"open": [o], "high": [h], "low": [l], "close": [c], "volume": [v]}, index=[pd.Timestamp(date_str)])
    return pd.concat([df, row])


def test_totalmarket_universe_includes_core_stocks():
    syms, src = load_universe("totalmarket")
    assert src == "universe_totalmarket.txt"
    assert len(syms) >= 750
    for expected in ("SWIGGY.NS", "ETERNAL.NS", "SAILIFE.NS", "AZAD.NS", "GVT&D.NS"):
        assert expected in syms


def test_paper_bot_full_lifecycle_and_gemini_sizing(tmp_path):
    init_state(base_dir=tmp_path, initial_capital=1_000_000.0, slot_size=50_000.0, max_slots=20)

    s1 = _make_df(drift=0.004, start=100.0)   # APPROVE -> 50k
    s2 = _make_df(drift=0.0035, start=100.0)  # REDUCE_SIZE -> 25k
    s3 = _make_df(drift=0.003, start=100.0)   # VETO -> 0
    s_lc = _make_df(drift=0.005, start=100.0)
    # Force locked lower-circuit bar on last session (must be excluded by no_lc_10d!)
    last_px = float(s_lc["close"].iloc[-1]) * 0.85
    s_lc.iloc[-1] = [last_px, last_px, last_px, last_px, 2_000_000.0]

    nifty = _make_df(drift=0.0005, start=20000.0)
    benches = {etf: _make_df(drift=0.0006, start=100.0) for etf in BENCHMARK_ETFS}

    verdicts = {
        "AAA.NS": {"symbol": "AAA.NS", "verdict": "APPROVE", "multiplier": 1.0, "confidence": "HIGH", "risk_flags": [], "earnings_backed": "yes", "summary": "ok", "llm_used": True},
        "BBB.NS": {"symbol": "BBB.NS", "verdict": "REDUCE_SIZE", "multiplier": 0.5, "confidence": "MEDIUM", "risk_flags": ["high_vol"], "earnings_backed": "unknown", "summary": "half", "llm_used": True},
        "CCC.NS": {"symbol": "CCC.NS", "verdict": "VETO", "multiplier": 0.0, "confidence": "HIGH", "risk_flags": ["asm"], "earnings_backed": "no", "summary": "skip", "llm_used": True},
    }

    # Day 1: queues BUY for AAA (50k) and BBB (25k); skips CCC (VETO) and LC (locked circuit)
    day1 = run_daily(
        base_dir=tmp_path,
        with_gemini=True,
        price_frames={"AAA.NS": s1, "BBB.NS": s2, "CCC.NS": s3, "LC.NS": s_lc},
        bench_frames=benches,
        nifty_df=nifty,
        veto_fn=lambda **kw: verdicts[kw["symbol"]],
        as_of_override="2026-12-22",
    )
    assert len(day1["holdings"]) == 0
    assert len(day1["nav_history"]) == 1
    assert len(day1["benchmarks"]) == 5
    p_by_sym = {o["symbol"]: o for o in day1["pending_orders"]}
    assert "LC.NS" not in p_by_sym
    assert "CCC.NS" not in p_by_sym
    assert p_by_sym["AAA.NS"]["budget"] == 50_000.0
    assert p_by_sym["BBB.NS"]["budget"] == 25_000.0

    # Re-running same date is idempotent (still 1 NAV row)
    day1_again = run_daily(
        base_dir=tmp_path,
        with_gemini=True,
        price_frames={"AAA.NS": s1, "BBB.NS": s2, "CCC.NS": s3, "LC.NS": s_lc},
        bench_frames=benches,
        nifty_df=nifty,
        veto_fn=lambda **kw: verdicts[kw["symbol"]],
        as_of_override="2026-12-22",
    )
    assert len(day1_again["nav_history"]) == 1
    assert len(day1_again["pending_orders"]) == len(day1["pending_orders"])

    # Day 2: fills AAA & BBB at real open; AAA crashes below SMA200 -> queues SELL
    a_c = float(s1["close"].iloc[-1])
    b_c = float(s2["close"].iloc[-1])
    s1_d2 = _extend_bar(s1, "2026-12-23", a_c, a_c * 1.01, a_c * 0.25, a_c * 0.30)
    s2_d2 = _extend_bar(s2, "2026-12-23", b_c, b_c * 1.05, b_c * 0.99, b_c * 1.04)
    nifty_d2 = _extend_bar(nifty, "2026-12-23", float(nifty["close"].iloc[-1]), float(nifty["close"].iloc[-1]) * 1.01, float(nifty["close"].iloc[-1]) * 0.99, float(nifty["close"].iloc[-1]) * 1.005)
    benches_d2 = {k: _extend_bar(v, "2026-12-23", float(v["close"].iloc[-1]), float(v["close"].iloc[-1]) * 1.01, float(v["close"].iloc[-1]) * 0.99, float(v["close"].iloc[-1]) * 1.005) for k, v in benches.items()}

    day2 = run_daily(
        base_dir=tmp_path,
        with_gemini=False,
        price_frames={"AAA.NS": s1_d2, "BBB.NS": s2_d2},
        bench_frames=benches_d2,
        nifty_df=nifty_d2,
        as_of_override="2026-12-23",
    )
    assert len(day2["holdings"]) == 2
    assert len(day2["nav_history"]) == 2
    assert any(o["action"] == "SELL" and o["symbol"] == "AAA.NS" for o in day2["pending_orders"])

    # Day 3: executes SELL on AAA at open -> realizes P&L and leaves BBB held
    s1_d3 = _extend_bar(s1_d2, "2026-12-24", a_c * 0.30, a_c * 0.32, a_c * 0.29, a_c * 0.31)
    s2_d3 = _extend_bar(s2_d2, "2026-12-24", b_c * 1.04, b_c * 1.07, b_c * 1.03, b_c * 1.06)
    nifty_d3 = _extend_bar(nifty_d2, "2026-12-24", float(nifty_d2["close"].iloc[-1]), float(nifty_d2["close"].iloc[-1]) * 1.01, float(nifty_d2["close"].iloc[-1]) * 0.99, float(nifty_d2["close"].iloc[-1]) * 1.005)
    benches_d3 = {k: _extend_bar(v, "2026-12-24", float(v["close"].iloc[-1]), float(v["close"].iloc[-1]) * 1.01, float(v["close"].iloc[-1]) * 0.99, float(v["close"].iloc[-1]) * 1.005) for k, v in benches_d2.items()}

    day3 = run_daily(
        base_dir=tmp_path,
        with_gemini=False,
        price_frames={"AAA.NS": s1_d3, "BBB.NS": s2_d3},
        bench_frames=benches_d3,
        nifty_df=nifty_d3,
        as_of_override="2026-12-24",
    )
    assert [h["symbol"] for h in day3["holdings"]] == ["BBB.NS"]
    assert day3["realized_pnl"] < 0
    assert day3["total_costs"] > 0
    sells = [t for t in day3["trades"] if t["action"] == "SELL"]
    assert len(sells) == 1 and sells[0]["symbol"] == "AAA.NS"

    snap = load_bot_snapshot(base_dir=tmp_path)
    assert snap["equity"] == day3["equity"]


def test_replay_paper_bot_is_causal_and_returns_benchmarks():
    from stock_analyzer.paper_bot import replay_paper_bot

    frames = {f"S{i}.NS": _make_df(n=340, drift=0.002 + 0.0005 * i, start=100.0) for i in range(6)}
    nifty = _make_df(n=340, drift=0.0005, start=20000.0)
    benches = {etf: _make_df(n=340, drift=0.0006, start=100.0) for etf in BENCHMARK_ETFS}

    res = replay_paper_bot(
        months=2,
        initial_capital=1_000_000.0,
        slot_size=50_000.0,
        max_slots=20,
        price_frames=frames,
        bench_frames=benches,
        nifty_df=nifty,
    )
    assert res["universe_size"] == 6
    assert res["trading_days"] >= 35
    assert res["buys"] >= 1
    assert len(res["benchmarks"]) == 5
    assert len(res["nav_history"]) == res["trading_days"]
    assert res["final_equity"] > 0


def test_estimate_net_tax_offsets_stcg_losses():
    from stock_analyzer.paper_bot import _estimate_net_tax

    trades = [
        {"action": "SELL", "pnl": 100_000.0, "hold_days": 90},
        {"action": "SELL", "pnl": -60_000.0, "hold_days": 45},
        {"action": "BUY", "pnl": 0.0, "hold_days": 0},
    ]
    # Net STCG gain = 40,000 -> 20% = 8,000 (NOT 20,000!)
    assert _estimate_net_tax(trades, stcg_rate=0.20, ltcg_rate=0.125) == 8_000.0
    # Net loss -> 0 tax
    assert _estimate_net_tax([{"action": "SELL", "pnl": -10_000.0, "hold_days": 30}]) == 0.0


def test_send_discord_notification_builds_valid_embed(tmp_path, monkeypatch):
    import json
    import urllib.request
    from stock_analyzer.paper_bot import send_discord_notification

    init_state(base_dir=tmp_path)
    snap = load_bot_snapshot(base_dir=tmp_path)
    snap["last_run_date"] = "2026-12-24"
    snap["pending_orders"] = [
        {"action": "BUY", "symbol": "CUPID.NS", "budget": 50_000.0, "est_qty": 124, "stop_ref": 323.85, "alloc_verdict": "APPROVE"}
    ]

    captured = {}

    class _FakeResp:
        status = 204
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def _fake_open(req, timeout=15):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_open)
    assert send_discord_notification(snap, webhook_url="https://discord.com/api/webhooks/test/abc") is True
    assert captured["url"] == "https://discord.com/api/webhooks/test/abc"
    embed = captured["body"]["embeds"][0]
    assert "2026-12-24" in embed["title"]
    assert all(len(f["value"]) <= 1024 for f in embed["fields"])
    assert any("CUPID" in f["value"] for f in embed["fields"])

    # Unconfigured webhook cleanly returns False without calling urlopen
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert send_discord_notification(snap, webhook_url="", env_path=tmp_path / "missing.env") is False
