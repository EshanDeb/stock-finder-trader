"""Replay simulator tests: queuing, fills, stop ratcheting, lots cooldown, sizing, causality, API 422 (§17)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_analyzer import api
from stock_analyzer.config import Config
from stock_analyzer.indicators import add_indicators, mask_unconfirmed_pivots
from stock_analyzer.replay import simulate, start_index_for
from stock_analyzer.signals import evaluate
from tests.fixtures import choppy_flat, uptrend_breakout


def _breakout_with_followup(extra_bars: int = 35) -> tuple[pd.DataFrame, int]:
    """uptrend_breakout() plus rising bars including two additional breakout bursts."""
    base = uptrend_breakout()
    breakout_idx = len(base) - 1
    last_close = float(base["close"].iloc[-1])
    last_dt = base.index[-1]

    extra_dates = pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=extra_bars)
    closes = []
    vols = []
    c = last_close
    for i in range(extra_bars):
        if i in (1, 15):
            c = c * 1.04
            vols.append(350_000.0)
        else:
            c = c * 1.005
            vols.append(100_000.0)
        closes.append(c)

    closes_arr = np.array(closes)
    opens_arr = np.concatenate([[last_close], closes_arr[:-1]])
    highs_arr = np.maximum(opens_arr, closes_arr) + 0.5
    lows_arr = np.minimum(opens_arr, closes_arr) - 0.5

    extra = pd.DataFrame(
        {"open": opens_arr, "high": highs_arr, "low": lows_arr, "close": closes_arr, "volume": vols},
        index=extra_dates,
    )
    return pd.concat([base, extra]), breakout_idx


def test_buy_queued_on_final_breakout_bar():
    cfg = Config()
    ind = add_indicators(uptrend_breakout(), cfg)
    res = simulate(ind, cfg, symbol="TEST.NS", start_idx=len(ind) - 10)
    last_actions = res["steps"][-1]["actions"]
    assert any(a["type"] == "SIGNAL" for a in last_actions)


def test_fill_at_next_open_and_stops_ratchet_monotonically():
    cfg = Config()
    df, b_idx = _breakout_with_followup(30)
    ind = add_indicators(df, cfg)
    res = simulate(ind, cfg, symbol="TEST.NS", start_idx=b_idx - 2, sizing="all_in")

    # Fill happens on bar after breakout
    buy_step = next(s for s in res["steps"] if any(a["type"] == "BUY" for a in s["actions"]))
    buy_act = next(a for a in buy_step["actions"] if a["type"] == "BUY")
    assert buy_act["price"] == round(float(ind["open"].iloc[b_idx + 1]), 4)

    # Stops never move down while position stays open
    stops = [s["position"]["stop"] for s in res["steps"] if s["position"] is not None]
    assert len(stops) > 5
    assert all(stops[i] <= stops[i + 1] + 1e-9 for i in range(len(stops) - 1))


def test_lots_mode_cooldown_and_second_lot():
    cfg = Config()
    df, b_idx = _breakout_with_followup(25)
    ind = add_indicators(df, cfg)
    res = simulate(
        ind,
        cfg,
        symbol="TEST.NS",
        start_idx=b_idx - 1,
        sizing="lots",
        max_lots=3,
        add_cooldown_bars=10,
    )
    all_actions = [a for s in res["steps"] for a in s["actions"]]
    buys = [a for a in all_actions if a["type"] == "BUY"]
    ignored = [a for a in all_actions if a["type"] == "IGNORED"]
    assert len(buys) >= 2
    assert any("cooldown" in str(a.get("reason", "")).lower() for a in ignored)


def test_sizing_modes_and_invalid_sizing():
    cfg = Config()
    df, b_idx = _breakout_with_followup(5)
    ind = add_indicators(df, cfg)

    res_all = simulate(ind, cfg, symbol="TEST.NS", start_idx=b_idx - 1, cash=100_000, sizing="all_in")
    buy_all = next(a for s in res_all["steps"] for a in s["actions"] if a["type"] == "BUY")
    expected_q = int(100_000 / (buy_all["price"] * 1.0012))
    assert buy_all["qty"] == expected_q

    res_risk = simulate(ind, cfg, symbol="TEST.NS", start_idx=b_idx - 1, cash=100_000, sizing="risk", risk_pct=0.02)
    buy_risk = next(a for s in res_risk["steps"] for a in s["actions"] if a["type"] == "BUY")
    assert buy_risk["qty"] < buy_all["qty"]
    at_risk = buy_risk["qty"] * (buy_risk["price"] - buy_risk["stop"])
    assert at_risk <= 100_000 * 0.025

    with pytest.raises(ValueError):
        simulate(ind, cfg, symbol="TEST.NS", start_idx=b_idx - 1, sizing="bogus")


def test_replay_causality_matches_direct_evaluate():
    cfg = Config()
    df, b_idx = _breakout_with_followup(10)
    ind = add_indicators(df, cfg)
    start = b_idx - 3
    res = simulate(ind, cfg, symbol="TEST.NS", start_idx=start)

    for offset, step in enumerate(res["steps"]):
        i = start + offset
        sub = mask_unconfirmed_pivots(ind.iloc[: i + 1], cfg.pivot_width)
        direct = evaluate(sub, cfg, symbol="TEST.NS")
        assert step["signal"] == direct["signal"]
        assert step["score"] == direct["confluence_score"]


def test_flat_market_no_trades():
    cfg = Config()
    ind = add_indicators(choppy_flat(), cfg)
    res = simulate(ind, cfg, symbol="FLAT.NS", start_idx=230)
    assert res["summary"]["trades"] == 0
    assert res["summary"]["open_position"] is None


def test_replay_endpoint_422_on_bad_start_and_sizing(monkeypatch):
    df = uptrend_breakout()
    monkeypatch.setattr(api, "fetch_ohlcv", lambda sym, years=3.0, refresh=False: df.copy())
    monkeypatch.setattr(api, "attach_benchmark", lambda d, b, years=3.0, refresh=False: d.copy())
    client = TestClient(api.app)

    r1 = client.get("/replay/TEST?start=not-a-date")
    assert r1.status_code == 422

    r2 = client.get("/replay/TEST?start=2099-01-01")
    assert r2.status_code == 422

    r3 = client.get(f"/replay/TEST?start={df.index[-5].date().isoformat()}&sizing=invalid")
    assert r3.status_code == 422
