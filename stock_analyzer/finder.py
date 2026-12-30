"""Monthly rebalance Finder / Action Sheet reusing portfolio_backtest rules & delta cache."""

from __future__ import annotations

import argparse
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from .portfolio_backtest import (
    PORTFOLIO_STRATEGIES,
    _prep_stock_frame,
    _strategy_params,
    _valid,
    load_universe_dfs,
    monthly_deploy_plan,
)
from .strategies import CustomStrategy, Strategy
from .strategies.custom import eval_rule_series

# Common NSE ETF / liquid / index fund patterns that sneak in from Chartink "cash segment"
_SKIP_EXACT = frozenset(
    {
        "HDFCSML250",
        "SBIBANKNIF",
        "ICICINIFTY",
        "MODEFENCE",
        "MON100",
        "MAFANG",
        "MOM30IETF",
        "MID150BEES",
        "NIFTYIETF",
        "SENSEXIETF",
        "ALPHAETF",
        "LIQUID1",
    }
)
_SKIP_PATTERNS = (
    re.compile(r"IETF$"),
    re.compile(r"ETF$"),
    re.compile(r"^LIQUID"),
    re.compile(r"^CASHI"),
    re.compile(r"^SBILIQ"),
    re.compile(r"GOLDCASE|SILVERCASE"),
    re.compile(r"GILT|SDL|GSEC"),
)


def parse_chartink_symbols(raw: str) -> tuple[list[str], list[str]]:
    """Parse pasted Chartink comma/newline-separated tickers into (clean_ns_symbols, skipped_etfs)."""
    tokens = [t.strip().upper() for t in re.split(r"[\s,;]+", raw or "") if t.strip()]
    clean: list[str] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        # Remove leading/trailing punctuation just in case
        tok = tok.strip("`'\"()[]{}")
        if not tok or tok == "DUMMY":
            continue
        bare = tok[:-3] if tok.endswith(".NS") else tok
        if bare in seen:
            continue
        seen.add(bare)
        if bare in _SKIP_EXACT or any(p.search(bare) for p in _SKIP_PATTERNS):
            skipped.append(bare)
            continue
        ns_sym = tok if (tok.startswith("^") or "." in tok) else f"{bare}.NS"
        clean.append(ns_sym)
    return clean, skipped


def _latest_valid(series: pd.Series) -> Optional[float]:
    if series is None or series.empty:
        return None
    s = series.dropna()
    if s.empty:
        return None
    v = float(s.iloc[-1])
    return v if np.isfinite(v) else None


def compute_finder(
    universe_dfs: dict[str, pd.DataFrame],
    strategy: str = "momentum_12m",
    cash: float = 100_000.0,
    holdings: Optional[list[dict[str, Any]]] = None,
    n_slots: int = 20,
    exit_rank: int = 40,
    trim_above_pct: Optional[float] = 0.10,
    trim_to_pct: float = 0.07,
    top_up_winners: bool = True,
    top_n_display: int = 25,
    strategy_obj: Optional[Strategy] = None,
) -> dict[str, Any]:
    """Compute today's ranked shortlist and exact SELL / TRIM / BUY / TOP_UP action sheet."""
    use_obj = strategy_obj is not None and strategy not in PORTFOLIO_STRATEGIES
    if not use_obj and strategy not in PORTFOLIO_STRATEGIES:
        raise ValueError(f"Unknown finder strategy '{strategy}'. Valid: {PORTFOLIO_STRATEGIES}")
    if cash < 0:
        raise ValueError("cash must be >= 0")

    if use_obj:
        assert strategy_obj is not None
        init_atr = float(strategy_obj.spec.stop_atr_mult) if isinstance(strategy_obj, CustomStrategy) else 4.0
        params = {"rebal": "month", "rank_col": "ret_252", "init_atr": init_atr, "trail_atr": 8.0, "mkt_filter": False}
    else:
        params = _strategy_params(strategy)
    holdings_list = holdings or []

    # Prepare latest causal snapshot for every symbol with >= 260 bars
    snaps: dict[str, dict[str, Any]] = {}
    bench_close_val: Optional[float] = None
    bench_sma_val: Optional[float] = None
    best_bench_len = 0
    latest_date: Optional[pd.Timestamp] = None

    for sym, df in universe_dfs.items():
        if df is None or len(df) < 260:
            continue
        p = _prep_stock_frame(df, include_frama=(strategy == "momentum_12m_frama_half"))
        row = p.iloc[-1]
        ts = p.index[-1]
        if latest_date is None or ts > latest_date:
            latest_date = ts

        if "bench_close" in p.columns:
            bc_n = int(p["bench_close"].notna().sum())
            if bc_n > best_bench_len:
                best_bench_len = bc_n
                bench_close_val = _latest_valid(p["bench_close"])
                bench_sma_val = _latest_valid(p["bench_sma_200"])

        # Causal lower-circuit lock flag in last 10 sessions (O=H=L=C & down >= 4.5%)
        prev_c = p["close"].shift(1)
        ret1 = p["close"] / prev_c - 1.0
        span = (p["high"] - p["low"]).abs()
        lc_10d = bool(((span <= 1e-6 * p["close"]) & (ret1 <= -0.045)).tail(10).any())
        traded_val = p["close"] * p["volume"]
        avg_val_20_cr = float(traded_val.tail(20).mean() / 1e7) if len(traded_val) >= 20 else 0.0

        # Optional custom/built-in strategy evaluation
        strat_entry_val = False
        strat_exit_val = False
        if use_obj and strategy_obj is not None:
            try:
                ind = strategy_obj.indicators(df)
                if isinstance(strategy_obj, CustomStrategy):
                    strat_entry_val = bool(eval_rule_series(ind, strategy_obj.spec.entry).iloc[-1])
                    strat_exit_val = (
                        bool(eval_rule_series(ind, strategy_obj.spec.exit).iloc[-1])
                        if strategy_obj.spec.exit is not None
                        else False
                    )
                else:
                    sig = strategy_obj.evaluate(ind, symbol=sym)
                    strat_entry_val = sig.get("signal") == "BUY"
                    strat_exit_val = sig.get("signal") == "SELL"
            except Exception:
                strat_entry_val = False
                strat_exit_val = False

        snaps[sym] = {
            "symbol": sym,
            "date": ts.date().isoformat(),
            "close": _latest_valid(p["close"]),
            "sma_50": _latest_valid(p["sma_50"]),
            "sma_100": _latest_valid(p["sma_100"]),
            "sma_200": _latest_valid(p["sma_200"]),
            "atr_20": _latest_valid(p["atr_20"]),
            "ret_126": _latest_valid(p["ret_126"]),
            "ret_252": _latest_valid(p["ret_252"]),
            "rs_126": _latest_valid(p["rs_126"]),
            "rs_252": _latest_valid(p["rs_252"]),
            "high_252": _latest_valid(p["high_252"]),
            "rvol_20": _latest_valid(p["rvol_20"]),
            "rvol_252": _latest_valid(p["rvol_252"]),
            "vol_adj_252": _latest_valid(p["vol_adj_252"]),
            "prox_52w": _latest_valid(p["prox_52w"]),
            "avg_val_20_cr": avg_val_20_cr,
            "lc_10d": lc_10d,
            "frama_green": bool(row["frama_green"]) if "frama_green" in p.columns else True,
            "strat_entry": strat_entry_val,
            "strat_exit": strat_exit_val,
        }

    if not snaps:
        raise ValueError("No symbols with >= 260 bars available for ranking.")

    # Market regime info
    mkt_ok = True if (bench_close_val is None or bench_sma_val is None) else (bench_close_val > bench_sma_val)
    mkt_exit = False if (bench_close_val is None or bench_sma_val is None) else (bench_close_val < 0.97 * bench_sma_val)

    # Universe rvol percentiles (for low_vol_momentum)
    rvol_vals = [s["rvol_252"] for s in snaps.values() if s["rvol_252"] is not None]
    rvol_p30 = float(np.quantile(rvol_vals, 0.30)) if len(rvol_vals) >= 5 else np.inf
    rvol_p50 = float(np.quantile(rvol_vals, 0.50)) if len(rvol_vals) >= 5 else np.inf

    rank_col = params["rank_col"]
    scores = {sym: s[rank_col] for sym, s in snaps.items() if s.get(rank_col) is not None}
    ranked = sorted(scores.keys(), key=lambda sym: float(scores[sym]), reverse=True)
    rank_map = {sym: r + 1 for r, sym in enumerate(ranked)}

    def _passes_entry(sym: str) -> bool:
        s = snaps[sym]
        if use_obj:
            return bool(s.get("strat_entry", False)) and not bool(s.get("strat_exit", False))
        c, s50, s100, s200 = s["close"], s["sma_50"], s["sma_100"], s["sma_200"]
        r126, r252, rs126, rs252 = s["ret_126"], s["ret_252"], s["rs_126"], s["rs_252"]
        h252, rv20, rv252 = s["high_252"], s["rvol_20"], s["rvol_252"]
        if strategy in ("momentum_12m", "momentum_12m_frama_half", "momentum_12m_mkt", "momentum_12m_mkt_entry", "momentum_12m_mkt_entry_buf3"):
            return bool(_valid(r252) and r252 > 0 and _valid(rs252) and rs252 > 0 and _valid(c) and _valid(s200) and c > s200)
        if strategy == "high_52w":
            return bool(_valid(c) and _valid(h252) and c >= 0.95 * h252 and _valid(rs126) and rs126 > 0 and _valid(s200) and c > s200)
        if strategy == "dual_momentum":
            return bool(_valid(r126) and r126 > 0 and _valid(rs126) and rs126 > 0 and _valid(c) and _valid(s100) and c > s100)
        if strategy == "vol_adj_momentum":
            return bool(_valid(r252) and r252 > 0 and _valid(c) and _valid(s200) and c > s200 and _valid(rv20) and rv20 < 0.45)
        if strategy == "low_vol_momentum":
            return bool(_valid(rv252) and rv252 <= rvol_p30 and _valid(r252) and r252 > 0 and _valid(c) and _valid(s200) and c > s200)
        if strategy == "golden_cross_port":
            return bool(_valid(s50) and _valid(s200) and s50 > s200)
        return False

    def _exit_reason(sym: str) -> Optional[str]:
        s = snaps[sym]
        if use_obj:
            return "strategy_exit" if s.get("strat_exit", False) else None
        c, s50, s200 = s["close"], s["sma_50"], s["sma_200"]
        rk = rank_map.get(sym, 10_000)
        if strategy in ("momentum_12m", "momentum_12m_frama_half", "momentum_12m_mkt", "momentum_12m_mkt_entry", "momentum_12m_mkt_entry_buf3"):
            exit_mult = float(params.get("sma_exit_mult", 1.0))
            if rk > exit_rank:
                return f"rank {rk} > {exit_rank}"
            if _valid(c) and _valid(s200) and c < exit_mult * s200:
                return f"close {c:.1f} < {exit_mult:g}*SMA200 ({s200:.1f})"
            if params.get("mkt_exit", False) and mkt_exit:
                return "market_filter (Nifty < 0.97*SMA200)"
        elif strategy == "high_52w":
            if _valid(c) and _valid(s["high_252"]) and c < 0.80 * s["high_252"]:
                return "20% below 52W high"
            if _valid(s["rs_126"]) and s["rs_126"] < 0:
                return "6M RS < 0"
        elif strategy == "dual_momentum":
            if _valid(s["rs_126"]) and s["rs_126"] < 0:
                return "6M RS < 0"
            if mkt_exit:
                return "market_filter (Nifty < 0.97*SMA200)"
        elif strategy == "vol_adj_momentum":
            if rk > exit_rank or (_valid(c) and _valid(s200) and c < s200):
                return "rank or < SMA200"
        elif strategy == "low_vol_momentum":
            if (_valid(s["rvol_252"]) and s["rvol_252"] > rvol_p50) or (_valid(c) and _valid(s200) and c < s200):
                return "vol > median or < SMA200"
        elif strategy == "golden_cross_port":
            if _valid(s50) and _valid(s200) and s50 < s200:
                return "death_cross (SMA50 < SMA200)"
        return None

    # Normalize holdings
    held_map: dict[str, dict[str, Any]] = {}
    for h in holdings_list:
        raw_sym = str(h.get("symbol", "")).strip().upper()
        if not raw_sym:
            continue
        sym = raw_sym if (raw_sym.startswith("^") or "." in raw_sym) else f"{raw_sym}.NS"
        qty = float(h.get("qty", 0) or 0)
        avg_cost = float(h.get("avg_cost", 0) or 0)
        if qty <= 0:
            continue
        held_map[sym] = {"symbol": sym, "qty": qty, "avg_cost": avg_cost}

    # Compute equity (cash + market value of holdings)
    held_mkt_val = 0.0
    for sym, h in held_map.items():
        snap = snaps.get(sym)
        price = float(snap["close"]) if (snap and snap["close"] is not None) else h["avg_cost"]
        held_mkt_val += h["qty"] * price
    total_equity = float(cash) + held_mkt_val
    target_per_slot = (total_equity / n_slots) if n_slots > 0 else 0.0

    # Actions: SELL / TRIM / BUY / TOP_UP
    actions: list[dict[str, Any]] = []
    held_status: list[dict[str, Any]] = []
    exited_syms: set[str] = set()
    trimmed_syms: set[str] = set()
    rem_cash = float(cash)

    for sym, h in held_map.items():
        snap = snaps.get(sym)
        price = float(snap["close"]) if (snap and snap["close"] is not None) else h["avg_cost"]
        mv = h["qty"] * price
        wt_pct = (mv / total_equity * 100.0) if total_equity > 0 else 0.0
        cost_basis = h["qty"] * h["avg_cost"]
        unreal = mv - cost_basis
        unreal_pct = (unreal / cost_basis * 100.0) if cost_basis > 0 else 0.0
        rk = rank_map.get(sym)
        pe = _passes_entry(sym) if snap else False
        er = _exit_reason(sym) if snap else "not in universe"

        status = "HOLD"
        if er is not None:
            status = "SELL"
            exited_syms.add(sym)
            rem_cash += mv  # note: assumes proceeds available for planning preview (flag clearly)
            actions.append(
                {
                    "action": "SELL",
                    "symbol": sym,
                    "qty": int(round(h["qty"])),
                    "price": round(price, 2),
                    "amount": round(mv, 2),
                    "rank": rk,
                    "reason": er,
                    "stop_ref": None,
                }
            )
        elif trim_above_pct is not None and total_equity > 0 and mv > trim_above_pct * total_equity:
            status = "TRIM"
            trimmed_syms.add(sym)
            tgt_val = trim_to_pct * total_equity
            excess = mv - tgt_val
            qty_trim = max(1, int(excess / price)) if price > 0 else 0
            actions.append(
                {
                    "action": "TRIM",
                    "symbol": sym,
                    "qty": qty_trim,
                    "price": round(price, 2),
                    "amount": round(qty_trim * price, 2),
                    "rank": rk,
                    "reason": f"weight {wt_pct:.1f}% > {trim_above_pct * 100:.0f}% (trim to {trim_to_pct * 100:.0f}%)",
                    "stop_ref": None,
                }
            )

        held_status.append(
            {
                "symbol": sym,
                "qty": int(round(h["qty"])),
                "avg_cost": round(h["avg_cost"], 2),
                "close": round(price, 2),
                "market_value": round(mv, 2),
                "weight_pct": round(wt_pct, 1),
                "unrealized_pnl": round(unreal, 2),
                "pnl_pct": round(unreal_pct, 1),
                "rank": rk,
                "passes_entry": pe,
                "status": status,
                "reason": er or ("above cap" if sym in trimmed_syms else "in trend"),
            }
        )

    # Buy / Top-up orders using the exact same monthly_deploy_plan() as the backtester!
    # Use ONLY actual current cash (don't spend unexecuted sell proceeds before they settle)
    allow_entries = True if not params["mkt_filter"] else mkt_ok
    init_atr_mult = float(params["init_atr"])
    if allow_entries and cash > 0:
        candidates = [sym for sym in ranked if sym not in held_map and _passes_entry(sym)]
        held_rows_for_plan = []
        for sym in ranked:
            if sym not in held_map or sym in exited_syms or sym in trimmed_syms:
                continue
            h = held_map[sym]
            snap = snaps[sym]
            price = float(snap["close"])
            held_rows_for_plan.append(
                {
                    "symbol": sym,
                    "price": price,
                    "avg_cost": h["avg_cost"],
                    "market_value": h["qty"] * price,
                    "passes_entry": _passes_entry(sym),
                }
            )
        # Active held count excludes positions flagged SELL
        active_held_count = len([s for s in held_map if s not in exited_syms])
        free_rows = held_rows_for_plan
        if len(free_rows) < active_held_count:
            # Pad count representation for positions without rank score so slot count stays exact
            for _ in range(active_held_count - len(free_rows)):
                free_rows.append({"symbol": "", "price": 0.0, "avg_cost": 1.0, "market_value": 0.0, "passes_entry": False})

        orders = monthly_deploy_plan(
            cash=float(cash),
            equity=total_equity,
            held_rows=free_rows,
            candidates=candidates,
            slots=n_slots,
            top_up_winners=top_up_winners,
        )
        for sym, amt, act in orders:
            snap = snaps[sym]
            price = float(snap["close"])
            qty = int(amt / price) if price > 0 else 0
            if qty < 1:
                continue
            atr_v = snap["atr_20"]
            stop_ref = round(max(0.01, price - init_atr_mult * atr_v), 2) if atr_v is not None else None
            rk = rank_map.get(sym)
            ret_str = f"{snap['ret_252'] * 100:.1f}%" if snap["ret_252"] is not None else "—"
            rs_str = f"{snap['rs_252'] * 100:.1f}%" if snap["rs_252"] is not None else "—"
            actions.append(
                {
                    "action": "BUY" if act == "buy" else "TOP_UP",
                    "symbol": sym,
                    "qty": qty,
                    "price": round(price, 2),
                    "amount": round(qty * price, 2),
                    "rank": rk,
                    "reason": (
                        f"rank #{rk} (12M ret {ret_str}, RS {rs_str})"
                        + (
                            " · half-size (FRAMA neutral/down)"
                            if (strategy == "momentum_12m_frama_half" and not snap.get("frama_green", True))
                            else ""
                        )
                        if act == "buy"
                        else f"top-up winner below target (rank #{rk})"
                    ),
                    "stop_ref": stop_ref,
                }
            )
            if act == "top_up":
                for hs in held_status:
                    if hs["symbol"] == sym:
                        hs["status"] = "TOP_UP"

    # Build top-N ranked leaderboard — always include passing stocks even beyond top_n_display
    # (so event-based custom strategies like weekly_fractals_pure aren't hidden below rank #50).
    ranked_top: list[dict[str, Any]] = []
    passing_cap = max(top_n_display, 200)
    for sym in ranked:
        s = snaps[sym]
        pe = _passes_entry(sym)
        if not pe and len(ranked_top) >= top_n_display:
            continue
        if pe and len(ranked_top) >= passing_cap:
            break
        price = s["close"]
        h252 = s["high_252"]
        pct_from_high = ((price / h252) - 1.0) * 100.0 if (price and h252 and h252 > 0) else None
        stop_ref = (
            (price - init_atr_mult * s["atr_20"])
            if (init_atr_mult > 0 and price and s["atr_20"])
            else None
        )
        stop_risk_pct = ((price - max(0.01, stop_ref)) / price * 100.0) if (price and stop_ref is not None and price > 0) else None
        ranked_top.append(
            {
                "rank": rank_map[sym],
                "symbol": sym,
                "close": round(price, 2) if price is not None else None,
                "ret_252_pct": round(s["ret_252"] * 100.0, 1) if s["ret_252"] is not None else None,
                "rs_252_pct": round(s["rs_252"] * 100.0, 1) if s["rs_252"] is not None else None,
                "ret_126_pct": round(s["ret_126"] * 100.0, 1) if s["ret_126"] is not None else None,
                "sma_200": round(s["sma_200"], 2) if s["sma_200"] is not None else None,
                "pct_from_52w_high": round(pct_from_high, 1) if pct_from_high is not None else None,
                "avg_val_20_cr": round(float(s.get("avg_val_20_cr", 0.0)), 1),
                "lc_10d": bool(s.get("lc_10d", False)),
                "stop_ref": round(max(0.01, stop_ref), 2) if stop_ref is not None else None,
                "stop_risk_pct": round(stop_risk_pct, 1) if stop_risk_pct is not None else None,
                "passes_entry": pe,
                "held": sym in held_map,
            }
        )

    warnings: list[str] = []
    if len(snaps) <= exit_rank:
        warnings.append(
            f"Narrow universe ({len(snaps)} valid stocks <= exit_rank {exit_rank}): "
            f"rank > {exit_rank} exits cannot trigger. Paste a broader All-NSE Liquid Momentum list (ideally 100-400 stocks)."
        )
    elif len(snaps) < exit_rank * 2:
        warnings.append(
            f"Small universe ({len(snaps)} valid stocks vs exit_rank {exit_rank}): "
            "ranking is compressed (top 40 covers over half the list). Consider unioning with the All-NSE Liquid Momentum preset."
        )

    return {
        "as_of": latest_date.date().isoformat() if latest_date is not None else None,
        "strategy": strategy,
        "universe_size": len(snaps),
        "n_slots": n_slots,
        "exit_rank": exit_rank,
        "warnings": warnings,
        "cash": round(float(cash), 2),
        "holdings_value": round(held_mkt_val, 2),
        "total_equity": round(total_equity, 2),
        "target_per_slot": round(target_per_slot, 2),
        "init_atr_mult": init_atr_mult,
        "market_filter_used": bool(params["mkt_filter"]),
        "market_above_200": mkt_ok,
        "nifty_close": round(bench_close_val, 2) if bench_close_val is not None else None,
        "nifty_sma_200": round(bench_sma_val, 2) if bench_sma_val is not None else None,
        "entries_allowed": allow_entries,
        "actions": actions,
        "held_status": held_status,
        "ranked_top": ranked_top,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monthly rebalance Finder / Action Sheet from pasted Chartink symbols.")
    parser.add_argument("--symbols", required=True, help="Comma-separated Chartink symbol list")
    parser.add_argument("--strategy", default="momentum_12m", choices=PORTFOLIO_STRATEGIES)
    parser.add_argument("--cash", type=float, default=1_000_000.0)
    parser.add_argument("--n-slots", type=int, default=20)
    parser.add_argument("--years", type=float, default=2.0)
    args = parser.parse_args(argv)

    syms, skipped = parse_chartink_symbols(args.symbols)
    if skipped:
        print(f"Auto-skipped {len(skipped)} ETF/liquid symbol(s): {', '.join(skipped)}")
    dfs = load_universe_dfs(syms, years=args.years)
    res = compute_finder(dfs, strategy=args.strategy, cash=args.cash, n_slots=args.n_slots)

    print(f"Finder: {res['strategy']} | as of {res['as_of']} | {res['universe_size']} stocks (Chartink)")
    print(f"Equity: ₹{res['total_equity']:,.0f} | Cash: ₹{res['cash']:,.0f} | Target/slot: ₹{res['target_per_slot']:,.0f}")
    print(f"Nifty 50: {res['nifty_close']} vs SMA200 {res['nifty_sma_200']} (above={res['market_above_200']})\n")
    for w in res.get("warnings", []):
        print(f"[!] {w}")
    if res.get("warnings"):
        print()
    print(f"=== ACTION SHEET ({len(res['actions'])} orders) ===")
    for a in res["actions"]:
        print(f"  {a['action']:<6} {a['symbol']:<14} qty={a['qty']:<5} @ ₹{a['price']:<9.2f} ≈ ₹{a['amount']:>10,.0f} | {a['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
