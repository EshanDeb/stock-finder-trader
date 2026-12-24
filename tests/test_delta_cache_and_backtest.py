"""Offline tests for incremental delta OHLCV cache, per-stock attribution, and custom strategy backtest."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from stock_analyzer import data as data_mod
from stock_analyzer.portfolio_backtest import run_portfolio_backtest
from stock_analyzer.strategies import CustomStrategy, CustomStrategySpec
from stock_analyzer.strategies.custom import RuleNode
from tests.test_portfolio_and_replay_clean import _synthetic_stock


def _make_bars(start: str, periods: int, base: float = 100.0) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=periods)
    c = [base + i * 0.5 for i in range(periods)]
    return pd.DataFrame(
        {"open": c, "high": [x + 1 for x in c], "low": [x - 1 for x in c], "close": c, "volume": [10000.0] * periods},
        index=idx,
    )


def test_delta_cache_fetches_only_new_days(monkeypatch, tmp_path: Path):
    calls: list[tuple[str, str]] = []
    full_hist = _make_bars("2025-01-01", 60)
    newer = _make_bars((full_hist.index[-1] - pd.Timedelta(days=3)).strftime("%Y-%m-%d"), 6, base=float(full_hist["close"].iloc[-3]))

    def fake_yf(sym: str, start: date, end=None):
        calls.append((start.isoformat(), end.isoformat() if end else ""))
        if len(calls) == 1:
            return full_hist.copy()
        return newer.copy()

    monkeypatch.setattr(data_mod, "_yf_history", fake_yf)

    # 1. Initial load -> full fetch
    df1 = data_mod.fetch_ohlcv("TEST", years=1.0, data_dir=tmp_path)
    assert len(calls) == 1
    assert len(df1) == 60

    # 2. Same day -> 0 network calls
    df2 = data_mod.fetch_ohlcv("TEST", years=1.0, data_dir=tmp_path)
    assert len(calls) == 1
    assert len(df2) == 60

    # 3. Pretend cache was fetched yesterday -> should fetch ONLY delta starting near last date
    meta_path = tmp_path / "TEST_NS.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fetched_at"] = (datetime.now() - timedelta(days=1)).isoformat()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    df3 = data_mod.fetch_ohlcv("TEST", years=1.0, data_dir=tmp_path)
    assert len(calls) == 2
    delta_start = date.fromisoformat(calls[1][0])
    assert delta_start >= (full_hist.index[-1].date() - timedelta(days=5))
    assert len(df3) >= len(df1)


def test_delta_cache_refetches_on_split_drift(monkeypatch, tmp_path: Path):
    calls: list[date] = []
    hist = _make_bars("2025-01-01", 40, base=1000.0)
    split_delta = hist.iloc[-5:].copy()
    split_delta[["open", "high", "low", "close"]] = split_delta[["open", "high", "low", "close"]] / 2.0  # 2:1 split

    def fake_yf(sym: str, start: date, end=None):
        calls.append(start)
        if len(calls) == 1:
            return hist.copy()
        if len(calls) == 2:
            return split_delta.copy()
        out = hist.copy()
        out[["open", "high", "low", "close"]] = out[["open", "high", "low", "close"]] / 2.0
        return out

    monkeypatch.setattr(data_mod, "_yf_history", fake_yf)

    data_mod.fetch_ohlcv("SPLIT", years=1.0, data_dir=tmp_path)
    meta_path = tmp_path / "SPLIT_NS.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fetched_at"] = (datetime.now() - timedelta(days=1)).isoformat()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    df = data_mod.fetch_ohlcv("SPLIT", years=1.0, data_dir=tmp_path)
    # 1 initial + 1 delta (detects 50% drift!) + 1 full refetch
    assert len(calls) == 3
    assert df["close"].iloc[0] == hist["close"].iloc[0] / 2.0


def test_portfolio_backtest_with_custom_strategy_and_per_stock_details():
    universe = {f"STK{i}.NS": _synthetic_stock(seed=300 + i, drift=0.0009) for i in range(6)}
    spec = CustomStrategySpec(
        key="cust_mom",
        name="Custom Mom",
        entry=RuleNode(op=">", left="close", right="sma_200"),
        exit=RuleNode(op="<", left="close", right="sma_200"),
        stop_atr_mult=4.0,
        trailing_chandelier_mult=8.0,
    )
    strat = CustomStrategy(spec)
    res = run_portfolio_backtest(
        universe,
        strategy="cust_mom",
        strategy_obj=strat,
        mode="fixed",
        n_slots=4,
        include_details=True,
    )
    assert res["strategy"] == "cust_mom"
    assert "per_stock" in res
    assert "trades" in res
    assert "open_positions_detail" in res
    assert len(res["per_stock"]) > 0
