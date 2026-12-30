"""Causal cross-sectional portfolio backtester for ranked NSE strategies.

Implements the strategies discussed in research:
- momentum_12m         (#1) 12m return > 0, rs_252 > 0, close > SMA200, top N, exit rank > exit_rank / < SMA200
- momentum_12m_mkt     (#1 + #4) momentum_12m + Nifty 50 > SMA200 entry / < 0.97*SMA200 exit
- high_52w             (#2) near 52w high (>= 95%), rs_126 > 0, close > SMA200
- dual_momentum        (#4) Nifty > SMA200, ret_126 > 0, rs_126 > 0, close > SMA100
- vol_adj_momentum     (#5) ret_252 > 0, close > SMA200, rvol_20 < 0.45, rank by ret_252 / rvol_252
- low_vol_momentum     (#6) quarterly rebalance, lowest 30% rvol_252, ret_252 > 0, close > SMA200
- golden_cross_port    (Baseline) SMA50 > SMA200, rank by rs_126, exit SMA50 < SMA200

Conventions:
- Signals evaluated strictly on daily close of bar t; orders fill at open of bar t+1.
- Commission + slippage applied per side.
- Initial stop measured from entry price; Chandelier trail from highest close since entry.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import Config
from .data import ROOT_DIR, _cache_paths, attach_benchmark, fetch_ohlcv, normalize_symbol
from .indicators import atr, frama_channel, sma
from .replay import compute_xirr
from .strategies import CustomStrategy, Strategy, get_strategy
from .strategies.custom import eval_rule_series

PORTFOLIO_STRATEGIES: tuple[str, ...] = (
    "momentum_12m",
    "momentum_12m_frama_half",
    "momentum_12m_mkt",
    "momentum_12m_mkt_entry",
    "momentum_12m_mkt_entry_buf3",
    "high_52w",
    "dual_momentum",
    "vol_adj_momentum",
    "low_vol_momentum",
    "golden_cross_port",
)


@dataclass
class _Pos:
    symbol: str
    entry_date: str
    entry_idx: int
    entry_price: float
    qty: int
    cost: float
    highest_close: float
    initial_stop: float
    trail_stop: float


BENCHMARK_ETFS: tuple[str, ...] = (
    "MOM30IETF.NS",
    "NIFTYBEES.NS",
    "JUNIORBEES.NS",
    "MIDSMALL.NS",
    "ALPHAETF.NS",
)


def _load_cached_etf(symbol: str) -> Optional[pd.DataFrame]:
    pq, pkl, _ = _cache_paths(symbol)
    for path in (pq, pkl):
        if path.exists():
            try:
                return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_pickle(path)
            except Exception:
                continue
    return None


def _estimate_net_tax(trades: list[dict[str, Any]], stcg_rate: float = 0.20, ltcg_rate: float = 0.125) -> float:
    """Indian capital-gains tax with proper cross-bucket loss offsetting (net gains only)."""
    net_stcg = 0.0
    net_ltcg = 0.0
    for t in trades:
        pnl = float(t.get("pnl", 0.0))
        try:
            hd = (pd.Timestamp(t["exit_date"]) - pd.Timestamp(t["entry_date"])).days
        except Exception:
            hd = 0
        if hd >= 365:
            net_ltcg += pnl
        else:
            net_stcg += pnl
    if net_stcg < 0 < net_ltcg:
        net_ltcg = max(0.0, net_ltcg + net_stcg)
        net_stcg = 0.0
    return round(max(0.0, net_stcg) * stcg_rate + max(0.0, net_ltcg) * ltcg_rate, 2)


def _prep_stock_frame(df: pd.DataFrame, include_frama: bool = False) -> pd.DataFrame:
    """Compute strictly causal daily indicators needed by all portfolio strategies."""
    out = df.copy().sort_index()
    close = out["close"]
    high = out["high"]
    log_ret = np.log(close / close.shift(1))
    cols: dict[str, Any] = {}

    cols["sma_50"] = sma(close, 50)
    cols["sma_100"] = sma(close, 100)
    cols["sma_200"] = sma(close, 200)
    cols["atr_20"] = atr(out, 20)
    cols["ret_126"] = close.pct_change(126)
    cols["ret_252"] = close.pct_change(252)
    cols["high_252"] = high.shift(1).rolling(252, min_periods=200).max()
    cols["rvol_20"] = log_ret.rolling(20, min_periods=20).std() * np.sqrt(252.0)
    cols["rvol_252"] = log_ret.rolling(252, min_periods=200).std() * np.sqrt(252.0)
    cols["vol_adj_252"] = cols["ret_252"] / cols["rvol_252"].replace(0.0, np.nan)
    cols["prox_52w"] = close / cols["high_252"].replace(0.0, np.nan)
    ret1 = close / close.shift(1) - 1.0
    is_lc = ((high - out["low"]).abs() <= 1e-6 * close) & (ret1 <= -0.045)
    cols["lc_today"] = is_lc.fillna(False).astype(bool)
    cols["lc_10d"] = is_lc.rolling(10, min_periods=1).max().fillna(0).astype(bool)
    cols["avg_val_20_cr"] = (close * out["volume"]).rolling(20, min_periods=20).mean() / 1e7

    if "bench_close" in out.columns and out["bench_close"].notna().any():
        bc = out["bench_close"]
        cols["bench_sma_200"] = sma(bc, 200)
        cols["rs_126"] = cols["ret_126"] - bc.pct_change(126)
        cols["rs_252"] = cols["ret_252"] - bc.pct_change(252)
    else:
        cols["bench_sma_200"] = np.nan
        cols["rs_126"] = cols["ret_126"]
        cols["rs_252"] = cols["ret_252"]

    idx = out.index if isinstance(out.index, pd.DatetimeIndex) else pd.to_datetime(out.index)
    yr = pd.Series(idx.year, index=out.index)
    mon = pd.Series(idx.month, index=out.index)
    qtr = pd.Series(idx.quarter, index=out.index)
    cols["month_start"] = ((yr != yr.shift(1)) | (mon != mon.shift(1))).fillna(True).astype(bool)
    cols["quarter_start"] = ((yr != yr.shift(1)) | (qtr != qtr.shift(1))).fillna(True).astype(bool)
    if include_frama:
        fr = frama_channel(out, N=26, distance=1.5)
        cols["frama_green"] = (fr["frama_state"] == 1.0).to_numpy(dtype=bool)
    # Attach in one step: inserting columns one at a time dominated replay/screen runtime.
    return pd.concat([out.drop(columns=list(cols), errors="ignore"), pd.DataFrame(cols, index=out.index)], axis=1)


def _strategy_params(strategy: str) -> dict[str, Any]:
    if strategy == "momentum_12m":
        return {"rebal": "month", "rank_col": "ret_252", "init_atr": 4.0, "trail_atr": 8.0, "mkt_filter": False}
    if strategy == "momentum_12m_frama_half":
        return {"rebal": "month", "rank_col": "ret_252", "init_atr": 4.0, "trail_atr": 8.0, "mkt_filter": False, "frama_half": True}
    if strategy == "momentum_12m_mkt":
        return {"rebal": "month", "rank_col": "ret_252", "init_atr": 4.0, "trail_atr": 8.0, "mkt_filter": True, "mkt_exit": True}
    if strategy == "momentum_12m_mkt_entry":
        return {"rebal": "month", "rank_col": "ret_252", "init_atr": 4.0, "trail_atr": 8.0, "mkt_filter": True, "mkt_exit": False, "sma_exit_mult": 1.0}
    if strategy == "momentum_12m_mkt_entry_buf3":
        return {"rebal": "month", "rank_col": "ret_252", "init_atr": 4.0, "trail_atr": 8.0, "mkt_filter": True, "mkt_exit": False, "sma_exit_mult": 0.97}
    if strategy == "high_52w":
        return {"rebal": "month", "rank_col": "prox_52w", "init_atr": 3.0, "trail_atr": 7.0, "mkt_filter": False}
    if strategy == "dual_momentum":
        return {"rebal": "month", "rank_col": "rs_126", "init_atr": 3.0, "trail_atr": 7.0, "mkt_filter": True}
    if strategy == "vol_adj_momentum":
        return {"rebal": "month", "rank_col": "vol_adj_252", "init_atr": 3.0, "trail_atr": 7.0, "mkt_filter": False}
    if strategy == "low_vol_momentum":
        return {"rebal": "quarter", "rank_col": "ret_252", "init_atr": 4.0, "trail_atr": 8.0, "mkt_filter": False}
    if strategy == "golden_cross_port":
        return {"rebal": "month", "rank_col": "rs_126", "init_atr": 3.0, "trail_atr": None, "mkt_filter": False}
    raise ValueError(f"Unknown portfolio strategy '{strategy}'. Valid: {PORTFOLIO_STRATEGIES}")


def _valid(v: Any) -> bool:
    return v is not None and pd.notna(v) and np.isfinite(float(v))


def monthly_deploy_plan(
    cash: float,
    equity: float,
    held_rows: list[dict[str, Any]],
    candidates: list[str],
    slots: int = 20,
    top_up_winners: bool = True,
    fixed_target: Optional[float] = None,
    max_new_buys: Optional[int] = None,
) -> list[tuple[str, float, str]]:
    """Allocate cash dynamically from current equity (or fixed_target when slot_sizing='fixed').

    Returns list of (symbol, amount, action) where action is 'buy' or 'top_up'.
    1. Fill empty slots with ranked qualifying unheld stocks (skip if amt < 0.5 * target).
    2. Top up held winners that still pass entry and are above avg_cost (if amt >= 0.25 * target).
    3. Otherwise keep remaining cash.
    """
    if slots <= 0 or equity <= 0 or cash <= 0:
        return []
    target = float(fixed_target) if (fixed_target is not None and fixed_target > 0) else (equity / slots)
    rem = float(cash)
    free = max(0, slots - len(held_rows))
    orders: list[tuple[str, float, str]] = []
    buys_queued = 0

    for sym in candidates:
        amt = min(target, rem)
        if free == 0 or amt < 0.5 * target:
            break
        if max_new_buys is not None and buys_queued >= max_new_buys:
            break
        orders.append((sym, amt, "buy"))
        rem -= amt
        free -= 1
        buys_queued += 1

    if top_up_winners and rem >= 0.25 * target:
        for p in held_rows:
            if not p.get("passes_entry", False):
                continue
            if p.get("price", 0.0) <= p.get("avg_cost", float("inf")):
                continue
            gap = target - float(p.get("market_value", 0.0))
            amt = min(gap, rem)
            if amt >= 0.25 * target:
                orders.append((str(p["symbol"]), amt, "top_up"))
                rem -= amt

    return orders


def run_portfolio_backtest(
    universe_dfs: dict[str, pd.DataFrame],
    strategy: str = "momentum_12m",
    mode: str = "unified",
    initial_capital: float = 1_000_000.0,
    tranche_amount: float = 100_000.0,
    monthly_addition: Optional[float] = None,
    n_slots: int = 20,
    exit_rank: int = 40,
    commission: float = 0.0012,
    slippage: float = 0.0010,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    trim_above_pct: Optional[float] = 0.10,
    trim_to_pct: float = 0.07,
    top_up_winners: bool = True,
    slot_sizing: str = "compounding",
    paper_bot_rules: bool = False,
    min_avg_value_cr: float = 10.0,
    near_high_pct: float = 0.80,
    max_new_buys_per_day: int = 5,
    stcg_tax_rate: float = 0.20,
    ltcg_tax_rate: float = 0.125,
    include_etfs: bool = False,
    strategy_obj: Optional[Strategy] = None,
    include_details: bool = False,
    _prepped_override: Optional[dict[str, pd.DataFrame]] = None,
) -> dict[str, Any]:
    """Run a strictly causal cross-sectional portfolio backtest over `universe_dfs`.

    Money model:
    - 'unified' (recommended): both `initial_capital` (starting corpus) and `monthly_addition`
      feed cash, deployed dynamically as target = current_equity / n_slots.
    - 'fixed': `initial_capital` only (`monthly_addition = 0`).
    - 'tranche': `monthly_addition` only (`initial_capital = 0`).
    """
    is_custom_obj = strategy_obj is not None
    if not is_custom_obj and strategy not in PORTFOLIO_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Valid: {PORTFOLIO_STRATEGIES}")
    if mode not in ("unified", "fixed", "tranche"):
        raise ValueError("mode must be 'unified', 'fixed', or 'tranche'")
    if slot_sizing not in ("compounding", "fixed"):
        raise ValueError("slot_sizing must be 'compounding' or 'fixed'")
    if not universe_dfs:
        raise ValueError("universe_dfs cannot be empty")

    # Resolve starting corpus & monthly addition cleanly
    if mode == "fixed":
        eff_initial = float(initial_capital)
        eff_monthly = 0.0
    elif mode == "tranche":
        eff_initial = 0.0
        eff_monthly = float(monthly_addition if monthly_addition is not None else tranche_amount)
    else:
        eff_initial = max(0.0, float(initial_capital))
        eff_monthly = max(0.0, float(monthly_addition if monthly_addition is not None else tranche_amount))
    if eff_initial <= 0 and eff_monthly <= 0:
        raise ValueError("At least one of initial_capital or monthly_addition must be > 0")

    if is_custom_obj:
        assert strategy_obj is not None
        strategy_label = strategy_obj.key
        init_atr_mult = float(getattr(strategy_obj, "stop_atr_mult", 3.0))
        raw_trail = getattr(strategy_obj, "trail_atr_mult", None)
        trail_atr_mult = float(raw_trail) if raw_trail is not None else None
        params = {
            "rebal": "daily",
            "rank_col": "rs_252",
            "init_atr": init_atr_mult,
            "trail_atr": trail_atr_mult,
            "mkt_filter": False,
            "mkt_exit": False,
            "sma_exit_mult": 1.0,
        }
    else:
        strategy_label = strategy
        params = _strategy_params(strategy)

    use_frama_half = bool(params.get("frama_half", False))
    if _prepped_override is not None:
        if use_frama_half:
            prepped = {}
            for sym, p in _prepped_override.items():
                if "frama_green" in p.columns:
                    prepped[sym] = p
                else:
                    fr = frama_channel(p, N=26, distance=1.5)
                    cp = p.copy()
                    cp["frama_green"] = (fr["frama_state"] == 1.0).to_numpy(dtype=bool)
                    prepped[sym] = cp
        else:
            prepped = _prepped_override
    else:
        prepped = {}
        for sym, df in universe_dfs.items():
            if df is None or len(df) < 260:
                continue
            p = _prep_stock_frame(df, include_frama=use_frama_half)
            if is_custom_obj:
                assert strategy_obj is not None
                ind = strategy_obj.indicators(df)
                if isinstance(strategy_obj, CustomStrategy):
                    ent = eval_rule_series(ind, strategy_obj.spec.entry).reindex(p.index).fillna(False).astype(bool)
                    ex = (
                        eval_rule_series(ind, strategy_obj.spec.exit).reindex(p.index).fillna(False).astype(bool)
                        if strategy_obj.spec.exit is not None
                        else pd.Series(False, index=p.index, dtype=bool)
                    )
                elif strategy_obj.key == "golden_cross":
                    s50 = ind["sma_mid"]
                    s200 = ind["sma_long"]
                    ent = (s50 > s200).reindex(p.index).fillna(False).astype(bool)
                    ex = (s50 < s200).reindex(p.index).fillna(False).astype(bool)
                elif strategy_obj.key == "turtle":
                    ent = (ind["close"] > ind["dc_entry_high"]).reindex(p.index).fillna(False).astype(bool)
                    ex = (ind["close"] < ind["dc_exit_low"]).reindex(p.index).fillna(False).astype(bool)
                elif strategy_obj.key == "connors_rsi2":
                    ent = ((ind["close"] > ind["sma_long"]) & (ind["rsi2"] < 10.0)).reindex(p.index).fillna(False).astype(bool)
                    ex = (ind["close"] > ind["sma_exit"]).reindex(p.index).fillna(False).astype(bool)
                elif strategy_obj.key == "weekly_fractals":
                    fl = ind["w_frac_low"]
                    fh = ind["w_frac_high"]
                    ent = (
                        (ind["close"] > ind["sma_long"])
                        & (ind["low"] <= 1.02 * fl)
                        & (ind["close"] >= 0.97 * fl)
                        & (fh > 1.08 * ind["close"])
                    ).reindex(p.index).fillna(False).astype(bool)
                    ex = (ind["high"] >= fh).reindex(p.index).fillna(False).astype(bool)
                else:  # trend_breakout
                    ma_ok = (ind["close"] > ind["sma_short"]) & (ind["sma_short"] > ind["sma_mid"]) & (ind["sma_mid"] > ind["sma_long"])
                    brk = ind["close"] > ind["prior_high"]
                    ent = (ma_ok & brk).reindex(p.index).fillna(False).astype(bool)
                    ex = (ind["close"] < ind["chandelier"]).reindex(p.index).fillna(False).astype(bool)
                p["_strat_entry"] = ent
                p["_strat_exit"] = ex
            prepped[sym] = p

    if not prepped:
        raise ValueError("Need at least 260 bars per symbol for 252-day indicators.")
    eff_slots = min(n_slots, len(prepped))

    # Build sorted union calendar of dates
    all_dates = sorted({ts for df in prepped.values() for ts in df.index})
    if start_date:
        start_ts = pd.Timestamp(start_date)
        all_dates = [d for d in all_dates if d >= start_ts]
    else:
        # Start after 255 bars so 252d indicators are warm
        all_dates = all_dates[255:] if len(all_dates) > 260 else all_dates
    if end_date:
        end_ts = pd.Timestamp(end_date)
        all_dates = [d for d in all_dates if d <= end_ts]
    if len(all_dates) < 5:
        raise ValueError("Insufficient overlapping date range after warmup.")

    # Quick lookup maps
    date_pos = {d: i for i, d in enumerate(all_dates)}
    # Pre-index rows by date using reindex on union dates
    aligned = {sym: df.reindex(all_dates) for sym, df in prepped.items()}

    # Benchmark series (pick the symbol with the MOST non-null bench_close bars so recent IPOs
    # like 360ONE.NS never truncate the Nifty 50 history!)
    bench_close = None
    bench_sma = None
    best_bench_count = 0
    for df in aligned.values():
        if "bench_close" in df.columns:
            cnt = int(df["bench_close"].notna().sum())
            if cnt > best_bench_count:
                best_bench_count = cnt
                bench_close = df["bench_close"].ffill()
                bench_sma = df["bench_sma_200"].ffill()

    cash = eff_initial
    total_contributed = eff_initial
    total_costs = 0.0
    peak_net_invested = total_contributed
    positions: dict[str, _Pos] = {}
    pending_sells: dict[str, str] = {}
    pending_trims: dict[str, tuple[float, str]] = {}  # sym -> (target_value_rupees, reason)
    pending_buys: list[tuple[str, float, float, str]] = []  # (sym, budget, init_atr_mult, action)
    trades: list[dict[str, Any]] = []
    equity_curve: list[tuple[str, float]] = []
    # Mutual-fund NAV per unit (deposit-proof drawdown & Sharpe!)
    nav_units = (eff_initial / 100.0) if eff_initial > 0 else 0.0
    nav_curve: list[float] = []
    nav_daily_rets: list[float] = []
    cash_fracs: list[float] = []
    cashflows: list[tuple[str, float]] = []
    bench_cfs: list[tuple[str, float]] = []
    bench_units = 0.0
    if eff_initial > 0:
        d0 = all_dates[0].date().isoformat()
        cashflows.append((d0, -eff_initial))
        if bench_close is not None and _valid(bench_close.iloc[0]):
            bench_cfs.append((d0, -eff_initial))
            bench_units = eff_initial / float(bench_close.iloc[0])

    def _sell_pos(sym: str, price: float, idx: int, d_str: str, reason: str) -> None:
        nonlocal cash, total_costs
        pos = positions.pop(sym)
        fill_p = price * (1.0 - slippage)
        gross = pos.qty * fill_p
        fee = gross * commission
        net = gross - fee
        total_costs += fee + (pos.qty * price * slippage)
        cash += net
        pnl = net - pos.cost
        pnl_pct = (pnl / pos.cost * 100.0) if pos.cost > 0 else 0.0
        trades.append(
            {
                "symbol": sym,
                "entry_date": pos.entry_date,
                "exit_date": d_str,
                "entry_price": round(pos.entry_price, 4),
                "exit_price": round(fill_p, 4),
                "qty": pos.qty,
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2),
                "bars_held": idx - pos.entry_idx,
                "reason": reason,
            }
        )

    def _trim_pos(sym: str, price: float, target_val: float, idx: int, d_str: str, reason: str) -> None:
        nonlocal cash, total_costs
        pos = positions.get(sym)
        if pos is None or price <= 0:
            return
        cur_val = pos.qty * price
        excess = cur_val - target_val
        if excess <= 0:
            return
        qty_sell = min(pos.qty, max(1, int(excess / price)))
        if qty_sell >= pos.qty:
            _sell_pos(sym, price, idx, d_str, reason)
            return
        fill_p = price * (1.0 - slippage)
        gross = qty_sell * fill_p
        fee = gross * commission
        net = gross - fee
        part_cost = pos.cost * (qty_sell / pos.qty)
        total_costs += fee + (qty_sell * price * slippage)
        cash += net
        pos.qty -= qty_sell
        pos.cost -= part_cost
        pnl = net - part_cost
        pnl_pct = (pnl / part_cost * 100.0) if part_cost > 0 else 0.0
        trades.append(
            {
                "symbol": sym,
                "entry_date": pos.entry_date,
                "exit_date": d_str,
                "entry_price": round(pos.entry_price, 4),
                "exit_price": round(fill_p, 4),
                "qty": qty_sell,
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2),
                "bars_held": idx - pos.entry_idx,
                "reason": reason,
            }
        )

    def _buy_pos(
        sym: str,
        price: float,
        budget: float,
        idx: int,
        d_str: str,
        atr_val: float,
        init_atr: float,
        action: str = "buy",
    ) -> None:
        nonlocal cash, total_costs
        if budget <= 0 or price <= 0:
            return
        fill_p = price * (1.0 + slippage)
        qty = int(budget / (fill_p * (1.0 + commission)))
        if qty < 1:
            return
        gross = qty * fill_p
        fee = gross * commission
        cost = gross + fee
        if cost > cash + 1e-6:
            return
        if sym in positions and action == "top_up":
            pos = positions[sym]
            cash -= cost
            total_costs += fee + (qty * price * slippage)
            new_qty = pos.qty + qty
            pos.entry_price = (pos.cost + cost) / new_qty
            pos.qty = new_qty
            pos.cost += cost
            return
        if sym in positions:
            return
        cash -= cost
        total_costs += fee + (qty * price * slippage)
        init_stop = (
            (max(0.01, fill_p - init_atr * atr_val) if _valid(atr_val) else fill_p * 0.85)
            if init_atr > 0
            else 0.0
        )
        positions[sym] = _Pos(
            symbol=sym,
            entry_date=d_str,
            entry_idx=idx,
            entry_price=fill_p,
            qty=qty,
            cost=cost,
            highest_close=fill_p,
            initial_stop=init_stop,
            trail_stop=init_stop,
        )

    # Pre-extract C-speed numpy arrays for each symbol (50-100x faster than df.iloc[idx] in the loop)
    _num_cols = ("open", "close", "atr_20", "sma_50", "sma_100", "sma_200", "ret_126", "ret_252", "rs_126", "rs_252", "high_252", "rvol_20", "rvol_252", "vol_adj_252", "prox_52w", "avg_val_20_cr")
    sym_list = list(aligned.keys())
    n_days = len(all_dates)
    arr: dict[str, dict[str, np.ndarray]] = {col: {} for col in _num_cols}
    arr_ent: dict[str, np.ndarray] = {}
    arr_ex: dict[str, np.ndarray] = {}
    arr_lc10: dict[str, np.ndarray] = {}
    arr_lct: dict[str, np.ndarray] = {}
    arr_fg: dict[str, np.ndarray] = {}
    nan_arr = np.full(n_days, np.nan, dtype=float)
    false_arr = np.zeros(n_days, dtype=bool)
    for sym, df in aligned.items():
        for col in _num_cols:
            arr[col][sym] = df[col].to_numpy(dtype=float, na_value=np.nan) if col in df.columns else nan_arr
        arr_ent[sym] = df["_strat_entry"].to_numpy(dtype=bool, na_value=False) if "_strat_entry" in df.columns else false_arr
        arr_ex[sym] = df["_strat_exit"].to_numpy(dtype=bool, na_value=False) if "_strat_exit" in df.columns else false_arr
        arr_lc10[sym] = df["lc_10d"].fillna(False).to_numpy(dtype=bool) if "lc_10d" in df.columns else false_arr
        arr_lct[sym] = df["lc_today"].fillna(False).to_numpy(dtype=bool) if "lc_today" in df.columns else false_arr
        arr_fg[sym] = df["frama_green"].fillna(False).to_numpy(dtype=bool) if "frama_green" in df.columns else false_arr
    arr_open = arr["open"]
    arr_close = arr["close"]
    arr_atr = arr["atr_20"]
    arr_s50 = arr["sma_50"]
    arr_s100 = arr["sma_100"]
    arr_s200 = arr["sma_200"]
    arr_r126 = arr["ret_126"]
    arr_r252 = arr["ret_252"]
    arr_rs126 = arr["rs_126"]
    arr_rs252 = arr["rs_252"]
    arr_h252 = arr["high_252"]
    arr_rv20 = arr["rvol_20"]
    arr_rv252 = arr["rvol_252"]
    arr_val = arr["avg_val_20_cr"]
    bc_arr = bench_close.to_numpy(dtype=float, na_value=np.nan) if bench_close is not None else None
    bs_arr = bench_sma.to_numpy(dtype=float, na_value=np.nan) if bench_sma is not None else None
    date_strs = [ts.date().isoformat() for ts in all_dates]

    # Track equal-weight buy-and-hold reference
    ew_rets = []
    for sym in sym_list:
        c_a = arr_close[sym]
        valid_i = np.flatnonzero(np.isfinite(c_a))
        if len(valid_i) >= 2 and c_a[valid_i[0]] > 0:
            ew_rets.append((c_a[valid_i[-1]] / c_a[valid_i[0]] - 1.0) * 100.0)
    ew_bh_ret = float(np.mean(ew_rets)) if ew_rets else 0.0

    _isf = np.isfinite
    for idx, ts in enumerate(all_dates):
        d_str = date_strs[idx]

        # 1. Execute pending full sells & cap trims at today's open
        for sym, reason in list(pending_sells.items()):
            if sym not in positions:
                continue
            op = arr_open[sym][idx]
            if _isf(op) and op > 0:
                _sell_pos(sym, float(op), idx, d_str, reason)
        pending_sells.clear()

        for sym, (tgt_val, reason) in list(pending_trims.items()):
            if sym not in positions:
                continue
            op = arr_open[sym][idx]
            if _isf(op) and op > 0:
                _trim_pos(sym, float(op), tgt_val, idx, d_str, reason)
        pending_trims.clear()

        # 2. Execute pending buys / top-ups at today's open
        for sym, budget, init_atr, action in pending_buys:
            if action == "buy" and sym in positions:
                continue
            if action == "top_up" and sym not in positions:
                continue
            if paper_bot_rules and action == "buy" and arr_lct[sym][idx]:
                continue
            op = arr_open[sym][idx]
            if _isf(op) and op > 0:
                av = arr_atr[sym][idx]
                _buy_pos(
                    sym,
                    float(op),
                    min(budget, cash),
                    idx,
                    d_str,
                    float(av) if _isf(av) else float("nan"),
                    init_atr,
                    action=action,
                )
        pending_buys.clear()

        # 3. Determine calendar rebalance flags
        is_month_start = (idx == 0) or (ts.year != all_dates[idx - 1].year) or (ts.month != all_dates[idx - 1].month)
        is_quarter_start = (idx == 0) or (ts.year != all_dates[idx - 1].year) or (ts.quarter != all_dates[idx - 1].quarter)
        if paper_bot_rules or params["rebal"] == "daily":
            is_rebal = True
        elif params["rebal"] == "month":
            is_rebal = is_month_start
        else:
            is_rebal = is_quarter_start
        is_rank_rebal = is_month_start if params["rebal"] in ("daily", "month") else is_quarter_start

        # Market filter check
        bc_val = float(bc_arr[idx]) if (bc_arr is not None and _isf(bc_arr[idx])) else None
        bs_val = float(bs_arr[idx]) if (bs_arr is not None and _isf(bs_arr[idx])) else None
        mkt_ok = True if (bc_val is None or bs_val is None) else (bc_val > bs_val)
        mkt_exit = False if (bc_val is None or bs_val is None) else (bc_val < 0.97 * bs_val)

        # Monthly cash addition (independent of quarterly rebalance) + issue NAV units at prior close NAV
        # When starting with an initial corpus, monthly additions begin at the next month_start (idx > 0).
        if eff_monthly > 0 and is_month_start and (idx > 0 or eff_initial <= 0):
            prev_nav = nav_curve[-1] if nav_curve else 100.0
            cash += eff_monthly
            nav_units += eff_monthly / prev_nav
            total_contributed += eff_monthly
            peak_net_invested = max(peak_net_invested, total_contributed)
            cashflows.append((d_str, -eff_monthly))
            if bc_val is not None and bc_val > 0:
                bench_cfs.append((d_str, -eff_monthly))
                bench_units += eff_monthly / bc_val

        # 4. Daily stop / chandelier updates on held positions (close-based)
        for sym, pos in list(positions.items()):
            cp = arr_close[sym][idx]
            if not _isf(cp):
                continue
            c = float(cp)
            av = arr_atr[sym][idx]
            if c > pos.highest_close:
                pos.highest_close = c
            if params["trail_atr"] is not None and _isf(av):
                cand_trail = pos.highest_close - float(params["trail_atr"]) * float(av)
                if cand_trail > pos.trail_stop:
                    pos.trail_stop = cand_trail

            if c < pos.initial_stop:
                pending_sells[sym] = "initial_stop"
            elif params["trail_atr"] is not None and c < pos.trail_stop:
                pending_sells[sym] = "chandelier_trail"
            elif is_custom_obj:
                if arr_ex[sym][idx]:
                    pending_sells[sym] = "strategy_exit"
            elif strategy == "golden_cross_port":
                s50, s200 = arr_s50[sym][idx], arr_s200[sym][idx]
                if _isf(s50) and _isf(s200) and s50 < s200:
                    pending_sells[sym] = "death_cross"

        # 5. Cross-sectional ranking on rebalance dates
        if is_rebal:
            rank_dict = arr[params["rank_col"]]
            rvol_vals = []
            if strategy == "low_vol_momentum":
                for sym in sym_list:
                    rv = arr_rv252[sym][idx]
                    if _isf(rv):
                        rvol_vals.append(float(rv))
            rvol_p30 = float(np.quantile(rvol_vals, 0.30)) if len(rvol_vals) >= 5 else np.inf
            rvol_p50 = float(np.quantile(rvol_vals, 0.50)) if len(rvol_vals) >= 5 else np.inf

            # Score all valid stocks
            scores: dict[str, float] = {}
            for sym in sym_list:
                v = rank_dict[sym][idx]
                if _isf(v):
                    scores[sym] = float(v)
            ranked = sorted(scores.keys(), key=lambda s: scores[s], reverse=True)
            rank_map = {s: r + 1 for r, s in enumerate(ranked)}

            # Check rebalance exits
            for sym in list(positions.keys()):
                if sym in pending_sells:
                    continue
                c = arr_close[sym][idx]
                s200 = arr_s200[sym][idx]
                rk = rank_map.get(sym, 10_000)

                if strategy in ("momentum_12m", "momentum_12m_frama_half", "momentum_12m_mkt", "momentum_12m_mkt_entry", "momentum_12m_mkt_entry_buf3"):
                    exit_mult = float(params.get("sma_exit_mult", 1.0))
                    below_sma = _isf(c) and _isf(s200) and c < exit_mult * s200
                    rank_fail = is_rank_rebal and rk > exit_rank
                    if rank_fail or below_sma:
                        pending_sells[sym] = "below_sma200" if below_sma else f"rank_exit (#{rk})"
                    elif params.get("mkt_exit", False) and mkt_exit:
                        pending_sells[sym] = "market_filter"
                elif strategy == "high_52w":
                    h252 = arr_h252[sym][idx]
                    rs126 = arr_rs126[sym][idx]
                    if (_isf(c) and _isf(h252) and c < 0.80 * h252) or (_isf(rs126) and rs126 < 0):
                        pending_sells[sym] = "off_high_or_rs"
                elif strategy == "dual_momentum":
                    rs126 = arr_rs126[sym][idx]
                    if (_isf(rs126) and rs126 < 0) or mkt_exit:
                        pending_sells[sym] = "rs_or_market_filter"
                elif strategy == "vol_adj_momentum":
                    below_sma = _isf(c) and _isf(s200) and c < s200
                    if (is_rank_rebal and rk > exit_rank) or below_sma:
                        pending_sells[sym] = "below_sma200" if below_sma else f"rank_exit (#{rk})"
                elif strategy == "low_vol_momentum":
                    rv = arr_rv252[sym][idx]
                    if (_isf(rv) and rv > rvol_p50) or (_isf(c) and _isf(s200) and c < s200):
                        pending_sells[sym] = "vol_or_sma200"

            def _passes_entry(sym: str) -> bool:
                if paper_bot_rules:
                    av20 = arr_val[sym][idx]
                    if arr_lc10[sym][idx] or (not _isf(av20)) or av20 < min_avg_value_cr:
                        return False
                if is_custom_obj:
                    return bool(arr_ent[sym][idx]) and not bool(arr_ex[sym][idx])
                c = arr_close[sym][idx]
                s200 = arr_s200[sym][idx]
                if strategy in ("momentum_12m", "momentum_12m_frama_half", "momentum_12m_mkt", "momentum_12m_mkt_entry", "momentum_12m_mkt_entry_buf3"):
                    r252 = arr_r252[sym][idx]
                    rs252 = arr_rs252[sym][idx]
                    base_ok = bool(_isf(r252) and r252 > 0 and _isf(rs252) and rs252 > 0 and _isf(c) and _isf(s200) and c > s200)
                    if not base_ok:
                        return False
                    if paper_bot_rules:
                        h252 = arr_h252[sym][idx]
                        r126 = arr_r126[sym][idx]
                        return bool(_isf(h252) and c >= near_high_pct * h252 and _isf(r126) and r126 > 0)
                    return True
                if strategy == "high_52w":
                    h252 = arr_h252[sym][idx]
                    rs126 = arr_rs126[sym][idx]
                    return bool(_isf(c) and _isf(h252) and c >= 0.95 * h252 and _isf(rs126) and rs126 > 0 and _isf(s200) and c > s200)
                if strategy == "dual_momentum":
                    r126 = arr_r126[sym][idx]
                    rs126 = arr_rs126[sym][idx]
                    s100 = arr_s100[sym][idx]
                    return bool(_isf(r126) and r126 > 0 and _isf(rs126) and rs126 > 0 and _isf(c) and _isf(s100) and c > s100)
                if strategy == "vol_adj_momentum":
                    r252 = arr_r252[sym][idx]
                    rv20 = arr_rv20[sym][idx]
                    return bool(_isf(r252) and r252 > 0 and _isf(c) and _isf(s200) and c > s200 and _isf(rv20) and rv20 < 0.45)
                if strategy == "low_vol_momentum":
                    rv252 = arr_rv252[sym][idx]
                    r252 = arr_r252[sym][idx]
                    return bool(_isf(rv252) and rv252 <= rvol_p30 and _isf(r252) and r252 > 0 and _isf(c) and _isf(s200) and c > s200)
                if strategy == "golden_cross_port":
                    s50 = arr_s50[sym][idx]
                    return bool(_isf(s50) and _isf(s200) and s50 > s200)
                return False

            # Current portfolio equity for dynamic target = equity / n_slots and cap trims
            est_mkt = 0.0
            for s, pos in positions.items():
                if s in pending_sells:
                    continue
                cp = arr_close[s][idx]
                est_mkt += pos.qty * (float(cp) if _isf(cp) else pos.entry_price)
            est_eq = cash + est_mkt

            # Concentration cap trim: position > trim_above_pct (10%) -> trim to trim_to_pct (7%)
            if trim_above_pct is not None and trim_above_pct > 0 and est_eq > 0:
                for s, pos in positions.items():
                    if s in pending_sells:
                        continue
                    cp = arr_close[s][idx]
                    c_now = float(cp) if _isf(cp) else pos.entry_price
                    if pos.qty * c_now > trim_above_pct * est_eq:
                        pending_trims[s] = (trim_to_pct * est_eq, "position_cap_trim")

            # Qualifying entries & held winners eligible for top-up (only when market filter allows)
            allow_entries = True if not params["mkt_filter"] else mkt_ok
            if allow_entries and cash > 0:
                candidates = [sym for sym in ranked if sym not in positions and _passes_entry(sym)]
                held_rows = []
                for sym in ranked:
                    if sym not in positions or sym in pending_sells or sym in pending_trims:
                        continue
                    pos = positions[sym]
                    cp = arr_close[sym][idx]
                    c_now = float(cp) if _isf(cp) else pos.entry_price
                    held_rows.append(
                        {
                            "symbol": sym,
                            "price": c_now,
                            "avg_cost": pos.entry_price,
                            "market_value": pos.qty * c_now,
                            "passes_entry": _passes_entry(sym),
                        }
                    )
                fixed_tgt = (eff_initial / eff_slots) if (slot_sizing == "fixed" and eff_initial > 0 and eff_slots > 0) else None
                orders = monthly_deploy_plan(
                    cash=cash,
                    equity=est_eq,
                    held_rows=held_rows,
                    candidates=candidates,
                    slots=eff_slots,
                    top_up_winners=top_up_winners,
                    fixed_target=fixed_tgt,
                    max_new_buys=(max_new_buys_per_day if paper_bot_rules else None),
                )
                for sym, amt, action in orders:
                    if use_frama_half and action == "buy" and not arr_fg[sym][idx]:
                        amt = amt * 0.5
                    pending_buys.append((sym, amt, float(params["init_atr"]), action))

        # 6. Mark-to-market equity & mutual-fund NAV per unit
        mkt_val = 0.0
        for sym, pos in positions.items():
            cp = arr_close[sym][idx]
            mkt_val += pos.qty * (float(cp) if _isf(cp) else pos.entry_price)
        eq_now = cash + mkt_val
        if eq_now > 0:
            cash_fracs.append(cash / eq_now)
        nav_now = (eq_now / nav_units) if nav_units > 0 else 100.0
        if nav_curve:
            prev_nav = nav_curve[-1]
            if prev_nav > 0:
                nav_daily_rets.append(nav_now / prev_nav - 1.0)
        nav_curve.append(nav_now)
        equity_curve.append((d_str, eq_now))

    # Performance metrics
    eq_vals = np.array([e for _, e in equity_curve], dtype=float)
    final_eq = float(eq_vals[-1])
    base = total_contributed if total_contributed > 0 else eff_initial
    total_ret_pct = (final_eq / base - 1.0) * 100.0
    n_years = max(0.05, (all_dates[-1] - all_dates[0]).days / 365.25)
    cagr_pct = ((final_eq / base) ** (1.0 / n_years) - 1.0) * 100.0 if (eff_monthly == 0 and final_eq > 0 and base > 0) else None

    # XIRR
    end_d = all_dates[-1].date().isoformat()
    xirr_pct = compute_xirr(cashflows + [(end_d, final_eq)])
    bench_xirr_pct = None
    bench_ret_pct = None
    bench_cagr_pct = None
    if bench_close is not None and bench_close.notna().sum() >= 2:
        b_start = float(bench_close.dropna().iloc[0])
        b_end = float(bench_close.dropna().iloc[-1])
        bench_ret_pct = (b_end / b_start - 1.0) * 100.0
        bench_cagr_pct = ((b_end / b_start) ** (1.0 / n_years) - 1.0) * 100.0 if b_start > 0 else None
        if bench_units > 0:
            bench_xirr_pct = compute_xirr(bench_cfs + [(end_d, bench_units * b_end)])

    # Mutual-fund NAV-based Max drawdown & Sharpe (100% deposit-proof!)
    nav_vals = np.array(nav_curve, dtype=float)
    nav_end = float(nav_vals[-1]) if len(nav_vals) else 100.0
    peaks = np.maximum.accumulate(nav_vals)
    dd = np.where(peaks > 0, (nav_vals - peaks) / peaks * 100.0, 0.0)
    max_dd = float(dd.min()) if len(dd) else 0.0
    daily_rets = np.array(nav_daily_rets, dtype=float)
    daily_rets = daily_rets[np.isfinite(daily_rets)]
    sharpe = (
        float(np.mean(daily_rets) / np.std(daily_rets) * np.sqrt(252.0))
        if (len(daily_rets) > 10 and np.std(daily_rets) > 0)
        else None
    )
    avg_cash_pct = float(np.mean(cash_fracs) * 100.0) if cash_fracs else 0.0

    n_trades = len(trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    gross_win = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = sum(-t["pnl"] for t in trades if t["pnl"] <= 0)
    pf = (gross_win / gross_loss) if gross_loss > 0 else (None if gross_win == 0 else 999.0)
    avg_bars = float(np.mean([t["bars_held"] for t in trades])) if n_trades else 0.0

    # Per-stock attribution (combines realized trades + open positions)
    per_stock_map: dict[str, dict[str, Any]] = {}
    for t in trades:
        sym = t["symbol"]
        rec = per_stock_map.setdefault(
            sym,
            {
                "symbol": sym,
                "trades": 0,
                "wins": 0,
                "realized_pnl": 0.0,
                "unrealized_pnl": 0.0,
                "pnl_pcts": [],
                "bars_list": [],
                "open_qty": 0,
                "last_close": None,
                "status": "closed",
            },
        )
        rec["trades"] += 1
        if t["pnl"] > 0:
            rec["wins"] += 1
        rec["realized_pnl"] += float(t["pnl"])
        rec["pnl_pcts"].append(float(t["pnl_pct"]))
        rec["bars_list"].append(int(t["bars_held"]))

    open_positions_detail: list[dict[str, Any]] = []
    for sym, pos in positions.items():
        s_close = aligned[sym]["close"].dropna()
        last_c = float(s_close.iloc[-1]) if len(s_close) else pos.entry_price
        unreal = pos.qty * last_c - pos.cost
        unreal_pct = (unreal / pos.cost * 100.0) if pos.cost > 0 else 0.0
        open_positions_detail.append(
            {
                "symbol": sym,
                "entry_date": pos.entry_date,
                "entry_price": round(pos.entry_price, 4),
                "qty": pos.qty,
                "cost": round(pos.cost, 2),
                "last_close": round(last_c, 4),
                "unrealized_pnl": round(unreal, 2),
                "unrealized_pnl_pct": round(unreal_pct, 2),
            }
        )
        rec = per_stock_map.setdefault(
            sym,
            {
                "symbol": sym,
                "trades": 0,
                "wins": 0,
                "realized_pnl": 0.0,
                "unrealized_pnl": 0.0,
                "pnl_pcts": [],
                "bars_list": [],
                "open_qty": 0,
                "last_close": None,
                "status": "open",
            },
        )
        rec["unrealized_pnl"] += unreal
        rec["open_qty"] += pos.qty
        rec["last_close"] = round(last_c, 2)
        rec["status"] = "open"

    per_stock: list[dict[str, Any]] = []
    for rec in per_stock_map.values():
        tot_pnl = rec["realized_pnl"] + rec["unrealized_pnl"]
        tr_n = rec["trades"]
        per_stock.append(
            {
                "symbol": rec["symbol"],
                "trades": tr_n,
                "wins": rec["wins"],
                "win_rate": round((rec["wins"] / tr_n * 100.0) if tr_n else 0.0, 1),
                "realized_pnl": round(rec["realized_pnl"], 2),
                "unrealized_pnl": round(rec["unrealized_pnl"], 2),
                "total_pnl": round(tot_pnl, 2),
                "avg_pnl_pct": round(float(np.mean(rec["pnl_pcts"])), 2) if rec["pnl_pcts"] else 0.0,
                "avg_bars_held": round(float(np.mean(rec["bars_list"])), 1) if rec["bars_list"] else 0.0,
                "open_qty": rec["open_qty"],
                "last_close": rec["last_close"],
                "status": rec["status"],
            }
        )
    per_stock.sort(key=lambda r: r["total_pnl"], reverse=True)

    est_tax_total = _estimate_net_tax(trades, stcg_tax_rate, ltcg_tax_rate)
    after_tax_eq = final_eq - est_tax_total
    after_tax_ret_pct = ((after_tax_eq / base) - 1.0) * 100.0 if base > 0 else 0.0
    net_gain = final_eq - base
    top5_sum = sum(r["total_pnl"] for r in per_stock[:5])
    top5_share_pct = round((top5_sum / net_gain) * 100.0, 1) if net_gain > 0 else None

    result = {
        "strategy": strategy_label,
        "mode": mode,
        "slot_sizing": slot_sizing,
        "paper_bot_rules": bool(paper_bot_rules),
        "universe_size": len(prepped),
        "slots_used": eff_slots,
        "start_date": all_dates[0].date().isoformat(),
        "end_date": end_d,
        "years": round(n_years, 2),
        "total_contributed": round(base, 2),
        "initial_capital": round(eff_initial, 2),
        "monthly_addition": round(eff_monthly, 2),
        "final_equity": round(final_eq, 2),
        "after_tax_equity": round(after_tax_eq, 2),
        "after_tax_return_pct": round(after_tax_ret_pct, 2),
        "est_tax_total": round(est_tax_total, 2),
        "top5_share_pct": top5_share_pct,
        "nav_end": round(nav_end, 2),
        "total_return_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2) if cagr_pct is not None else None,
        "xirr_pct": xirr_pct,
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "round_trips": n_trades,
        "win_rate": round((wins / n_trades * 100.0) if n_trades else 0.0, 1),
        "profit_factor": round(pf, 2) if pf is not None else None,
        "avg_bars_held": round(avg_bars, 1),
        "open_positions": len(positions),
        "avg_cash_pct": round(avg_cash_pct, 1),
        "total_costs": round(total_costs, 2),
        "benchmark_return_pct": round(bench_ret_pct, 2) if bench_ret_pct is not None else None,
        "benchmark_cagr_pct": round(bench_cagr_pct, 2) if bench_cagr_pct is not None else None,
        "benchmark_xirr_pct": bench_xirr_pct,
        "ew_bh_return_pct": round(ew_bh_ret, 2),
        "survivorship_warning": (
            f"Backtested on current {len(prepped)}-stock list. "
            "Use historical Nifty 200/500 constituents before trusting headline CAGR (survivorship bias can add +10-13%/yr)."
        ),
    }
    if include_etfs:
        etf_series: dict[str, np.ndarray] = {}
        etf_starts: dict[str, int] = {}
        for etf in BENCHMARK_ETFS:
            edf = _load_cached_etf(etf)
            if edf is None or edf.empty or "close" not in edf.columns:
                continue
            aligned_c = edf["close"].sort_index().reindex(all_dates).ffill().to_numpy(dtype=float, na_value=np.nan)
            valid = np.flatnonzero(np.isfinite(aligned_c))
            if len(valid) < 2:
                continue
            etf_series[etf] = aligned_c
            etf_starts[etf] = int(valid[0])

        # Track each ETF's value using identical deposit schedule (normalized from eff_initial at start_idx if partial)
        etf_units: dict[str, float] = {etf: 0.0 for etf in etf_series}
        etf_contrib: dict[str, float] = {etf: 0.0 for etf in etf_series}
        nav_history: list[dict[str, Any]] = []
        for idx, (d_str, eq_v) in enumerate(equity_curve):
            ts = all_dates[idx]
            is_m = (idx == 0) or (ts.year != all_dates[idx - 1].year) or (ts.month != all_dates[idx - 1].month)
            b_row: dict[str, float] = {}
            for etf, arr_e in etf_series.items():
                px = arr_e[idx]
                if not np.isfinite(px) or px <= 0:
                    continue
                if etf_units[etf] == 0.0:
                    seed = eff_initial if eff_initial > 0 else eff_monthly
                    etf_units[etf] = seed / float(px)
                    etf_contrib[etf] = seed
                elif eff_monthly > 0 and is_m and idx > etf_starts[etf]:
                    etf_units[etf] += eff_monthly / float(px)
                    etf_contrib[etf] += eff_monthly
                b_row[etf] = round(etf_units[etf] * float(px), 2)
            nav_history.append({"date": d_str, "bot_equity": round(eq_v, 2), "benchmarks": b_row})

        benchmarks_summary: list[dict[str, Any]] = []
        for etf, arr_e in etf_series.items():
            si = etf_starts[etf]
            s_px = float(arr_e[si])
            e_px = float(arr_e[np.flatnonzero(np.isfinite(arr_e))[-1]])
            val = etf_units[etf] * e_px
            c_base = etf_contrib[etf] if etf_contrib[etf] > 0 else 1.0
            benchmarks_summary.append(
                {
                    "symbol": etf,
                    "start_date": all_dates[si].date().isoformat(),
                    "start_price": round(s_px, 2),
                    "last_price": round(e_px, 2),
                    "value": round(val, 2),
                    "return_pct": round((val / c_base - 1.0) * 100.0, 2),
                    "partial_history": si > 5,
                }
            )
        result["nav_history"] = nav_history
        result["benchmarks_summary"] = benchmarks_summary

    if include_details:
        result["per_stock"] = per_stock
        result["trades"] = trades
        result["open_positions_detail"] = open_positions_detail
    return result


def load_universe_dfs(
    symbols: list[str],
    years: float,
    batch_size: int = 10,
    batch_sleep: float = 1.5,
) -> dict[str, pd.DataFrame]:
    """Load daily OHLCV for `symbols` using incremental delta cache; fetch benchmark once.

    Sleeps `batch_sleep` seconds after every `batch_size` actual yfinance network fetches
    (never sleeps on local cache hits).
    """
    cfg = Config()
    try:
        bench_df = fetch_ohlcv(cfg.benchmark, years=years)
    except Exception:
        bench_df = None
    out: dict[str, pd.DataFrame] = {}
    network_fetches = 0
    for sym in symbols:
        norm = normalize_symbol(sym)
        _, _, meta_path = _cache_paths(norm)
        mtime_before = meta_path.stat().st_mtime if meta_path.exists() else None
        try:
            df = fetch_ohlcv(norm, years=years)
            if df is not None and not df.empty:
                out[norm] = attach_benchmark(df, cfg.benchmark, years=years, bench_df=bench_df)
        except Exception as exc:
            print(f"[warn] skipping {norm}: {exc}")
        mtime_after = meta_path.stat().st_mtime if meta_path.exists() else None
        if mtime_after is not None and mtime_after != mtime_before:
            network_fetches += 1
            if batch_size > 0 and batch_sleep > 0 and network_fetches % batch_size == 0:
                print(f"[rate-limit] {network_fetches} fetched; sleeping {batch_sleep:.1f}s...")
                time.sleep(batch_sleep)
    return out


def _load_universe(universe_path: Path, years: float) -> dict[str, pd.DataFrame]:
    syms = []
    for line in universe_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            syms.append(normalize_symbol(s))
    return load_universe_dfs(syms, years=years)


def run_rolling_windows(
    universe_dfs: dict[str, pd.DataFrame],
    strategy: str = "momentum_12m",
    initial_capital: float = 1_000_000.0,
    monthly_addition: float = 100_000.0,
    n_slots: int = 20,
    window_months: int = 36,
    n_windows: int = 24,
    trim_above_pct: Optional[float] = 0.10,
    trim_to_pct: float = 0.07,
    top_up_winners: bool = True,
    slot_sizing: str = "compounding",
    paper_bot_rules: bool = False,
    commission: float = 0.0012,
    slippage: float = 0.0010,
    strategy_obj: Optional[Strategy] = None,
) -> dict[str, Any]:
    """Run rolling 1-month-shifted windows of equal length to measure variance vs Nifty SIP."""
    all_dates = sorted({ts for df in universe_dfs.values() if df is not None for ts in df.index})
    if len(all_dates) < 300:
        raise ValueError("Need more historical bars for rolling window analysis.")
    min_start = all_dates[255]
    max_end = all_dates[-1]

    # Build monthly start dates going backward from max_end - window_months
    last_start = max_end - pd.DateOffset(months=window_months)
    if last_start <= min_start:
        raise ValueError(f"Insufficient history for a {window_months}-month rolling window after 255-bar warmup.")

    candidates: list[tuple[str, str]] = []
    cur = pd.Timestamp(year=last_start.year, month=last_start.month, day=1)
    while cur >= min_start and len(candidates) < n_windows:
        end_dt = cur + pd.DateOffset(months=window_months)
        if end_dt <= max_end:
            candidates.append((cur.date().isoformat(), end_dt.date().isoformat()))
        cur = cur - pd.DateOffset(months=1)
    candidates.reverse()

    # Pre-compute indicators once across the universe (huge speedup for 24 rolling windows!)
    prepped_cache: dict[str, pd.DataFrame] = {}
    for sym, df in universe_dfs.items():
        if df is None or len(df) < 260:
            continue
        p = _prep_stock_frame(df)
        if strategy_obj is not None:
            ind = strategy_obj.indicators(df)
            if isinstance(strategy_obj, CustomStrategy):
                ent = eval_rule_series(ind, strategy_obj.spec.entry).reindex(p.index).fillna(False).astype(bool)
                ex = (
                    eval_rule_series(ind, strategy_obj.spec.exit).reindex(p.index).fillna(False).astype(bool)
                    if strategy_obj.spec.exit is not None
                    else pd.Series(False, index=p.index, dtype=bool)
                )
                p["_strat_entry"] = ent
                p["_strat_exit"] = ex
        prepped_cache[sym] = p

    windows: list[dict[str, Any]] = []
    for sd, ed in candidates:
        r = run_portfolio_backtest(
            universe_dfs,
            strategy=strategy,
            mode="unified",
            initial_capital=initial_capital,
            monthly_addition=monthly_addition,
            n_slots=n_slots,
            start_date=sd,
            end_date=ed,
            trim_above_pct=trim_above_pct,
            trim_to_pct=trim_to_pct,
            top_up_winners=top_up_winners,
            slot_sizing=slot_sizing,
            paper_bot_rules=paper_bot_rules,
            commission=commission,
            slippage=slippage,
            strategy_obj=strategy_obj,
            _prepped_override=prepped_cache if (strategy_obj is None or isinstance(strategy_obj, CustomStrategy)) else None,
        )
        x = r["xirr_pct"]
        bx = r["benchmark_xirr_pct"]
        windows.append(
            {
                "start_date": r["start_date"],
                "end_date": r["end_date"],
                "xirr_pct": x,
                "nifty_sip_xirr_pct": bx,
                "nav_max_dd_pct": r["max_drawdown_pct"],
                "nav_end": r["nav_end"],
                "sharpe": r["sharpe"],
                "avg_cash_pct": r["avg_cash_pct"],
                "beats_nifty": (x > bx) if (x is not None and bx is not None) else None,
            }
        )

    xs = [w["xirr_pct"] for w in windows if w["xirr_pct"] is not None]
    bxs = [w["nifty_sip_xirr_pct"] for w in windows if w["nifty_sip_xirr_pct"] is not None]
    dds = [w["nav_max_dd_pct"] for w in windows if w["nav_max_dd_pct"] is not None]
    beats = sum(1 for w in windows if w["beats_nifty"] is True)

    return {
        "strategy": strategy_obj.key if strategy_obj is not None else strategy,
        "window_months": window_months,
        "n_windows": len(windows),
        "n_slots": n_slots,
        "initial_capital": initial_capital,
        "monthly_addition": monthly_addition,
        "summary": {
            "median_xirr_pct": round(float(np.median(xs)), 2) if xs else None,
            "worst_xirr_pct": round(float(np.min(xs)), 2) if xs else None,
            "best_xirr_pct": round(float(np.max(xs)), 2) if xs else None,
            "median_nav_dd_pct": round(float(np.median(dds)), 2) if dds else None,
            "worst_nav_dd_pct": round(float(np.min(dds)), 2) if dds else None,
            "best_nav_dd_pct": round(float(np.max(dds)), 2) if dds else None,
            "median_nifty_xirr_pct": round(float(np.median(bxs)), 2) if bxs else None,
            "worst_nifty_xirr_pct": round(float(np.min(bxs)), 2) if bxs else None,
            "best_nifty_xirr_pct": round(float(np.max(bxs)), 2) if bxs else None,
            "beats_nifty": beats,
            "total_windows": len(windows),
        },
        "windows": windows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run cross-sectional portfolio backtests across an NSE universe.")
    parser.add_argument("--universe", default="nifty200", help="'nifty200', 'default30', or path to symbol list")
    parser.add_argument("--years", type=float, default=10.0, help="History length in years")
    parser.add_argument("--mode", choices=("unified", "fixed", "tranche"), default="unified")
    parser.add_argument("--n-slots", type=int, default=20, help="Max equal-weight slots (auto-capped to universe)")
    parser.add_argument("--slots", default=None, help="Comma-separated slot counts for --rolling (e.g. 10,20,30)")
    parser.add_argument("--exit-rank", type=int, default=40)
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="Starting corpus")
    parser.add_argument("--tranche", "--monthly", dest="monthly", type=float, default=100_000.0, help="Monthly addition")
    parser.add_argument("--commission", type=float, default=0.0012)
    parser.add_argument("--slippage", type=float, default=0.0010)
    parser.add_argument("--no-cap-trim", action="store_true", help="Disable 10%% -> 7%% position cap trim")
    parser.add_argument("--no-top-up", action="store_true", help="Disable topping up winners below target")
    parser.add_argument("--rolling", action="store_true", help="Run rolling monthly start-date variance test")
    parser.add_argument("--windows", type=int, default=24, help="Number of rolling monthly windows")
    parser.add_argument("--window-months", type=int, default=36, help="Holding period per rolling window (months)")
    parser.add_argument("--strategies", default="momentum_12m,momentum_12m_mkt_entry,high_52w")
    args = parser.parse_args(argv)

    if args.universe in ("nifty200", "default30"):
        from .universe import load_universe

        syms, src = load_universe(args.universe, include_extras=True)
        dfs = load_universe_dfs(syms, years=args.years)
    else:
        u_path = Path(args.universe)
        if not u_path.exists():
            u_path = ROOT_DIR / args.universe
        src = u_path.name
        dfs = _load_universe(u_path, years=args.years)

    chosen = [s.strip() for s in args.strategies.split(",") if s.strip()]
    trim_above = None if args.no_cap_trim else 0.10
    top_up = not args.no_top_up

    if args.rolling:
        slot_list = [int(x.strip()) for x in args.slots.split(",") if x.strip()] if args.slots else [args.n_slots]
        print(
            f"Loaded {len(dfs)} symbols from {src} | {args.windows} rolling {args.window_months}m windows | "
            f"start=₹{args.capital:,.0f} + monthly=₹{args.monthly:,.0f}\n"
        )
        for s in chosen:
            print(f"=== {s} ===")
            for n_sl in slot_list:
                res = run_rolling_windows(
                    dfs,
                    strategy=s,
                    initial_capital=args.capital,
                    monthly_addition=args.monthly,
                    n_slots=n_sl,
                    window_months=args.window_months,
                    n_windows=args.windows,
                    trim_above_pct=trim_above,
                    trim_to_pct=0.07,
                    top_up_winners=top_up,
                    commission=args.commission,
                    slippage=args.slippage,
                )
                sm = res["summary"]
                print(
                    f"  slots={n_sl:<2} | XIRR worst/med/best: {sm['worst_xirr_pct']:>5.1f}% / {sm['median_xirr_pct']:>5.1f}% / {sm['best_xirr_pct']:>5.1f}% "
                    f"| Nifty: {sm['worst_nifty_xirr_pct']:>5.1f}% / {sm['median_nifty_xirr_pct']:>5.1f}% / {sm['best_nifty_xirr_pct']:>5.1f}% "
                    f"| NAV DD worst/med: {sm['worst_nav_dd_pct']:>6.1f}% / {sm['median_nav_dd_pct']:>6.1f}% "
                    f"| Beat Nifty: {sm['beats_nifty']}/{sm['total_windows']}"
                )
            print("")
        return 0

    print(f"Loaded {len(dfs)} symbols from {src} ({args.mode} mode, slots={min(args.n_slots, len(dfs))})\n")
    rows = []
    for s in chosen:
        res = run_portfolio_backtest(
            dfs,
            strategy=s,
            mode=args.mode,
            initial_capital=args.capital,
            monthly_addition=args.monthly,
            n_slots=args.n_slots,
            exit_rank=args.exit_rank,
            trim_above_pct=trim_above,
            trim_to_pct=0.07,
            top_up_winners=top_up,
            commission=args.commission,
            slippage=args.slippage,
        )
        rows.append(res)

    header = f"{'Strategy':<24} {'Ret%':>7} {'XIRR/CAGR':>10} {'NAV':>7} {'MaxDD%':>8} {'Sharpe':>7} {'Cash%':>6} {'Trips':>6} {'Win%':>6} {'PF':>6} {'AvgB':>6} {'Costs':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        cx = r["cagr_pct"] if args.mode == "fixed" else r["xirr_pct"]
        cx_s = f"{cx:.1f}%" if cx is not None else "—"
        sh_s = f"{r['sharpe']:.2f}" if r["sharpe"] is not None else "—"
        pf_s = f"{r['profit_factor']:.2f}" if r["profit_factor"] is not None else "—"
        print(
            f"{r['strategy']:<24} {r['total_return_pct']:>6.1f}% {cx_s:>10} {r['nav_end']:>7.1f} {r['max_drawdown_pct']:>7.1f}% "
            f"{sh_s:>7} {r['avg_cash_pct']:>5.1f}% {r['round_trips']:>6} {r['win_rate']:>5.1f}% {pf_s:>6} {r['avg_bars_held']:>6.1f} {r['total_costs']:>9.0f}"
        )

    if rows:
        r0 = rows[0]
        print(f"\nBenchmarks ({r0['start_date']} -> {r0['end_date']}):")
        print(f"  Nifty 50 return: {r0['benchmark_return_pct']}% | CAGR: {r0['benchmark_cagr_pct']}% | Matched XIRR: {r0['benchmark_xirr_pct']}%")
        print(f"  Equal-weight B&H return: {r0['ew_bh_return_pct']}%")
        print(f"\n[!] {r0['survivorship_warning']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
