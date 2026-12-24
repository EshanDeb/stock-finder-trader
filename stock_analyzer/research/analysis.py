"""Conditional rates, feature ranking, loss taxonomy, and hypothesis rule testing per §16."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..checks import _clean_scalar
from .dataset import RESEARCH_DIR
from .features import ALL_FEATURES, FEATURE_DESCRIPTIONS, bucketize_series

MIN_BUCKET = 80
STABLE_DEV = 0.15
LOG_PATH = RESEARCH_DIR / "research_log.jsonl"


def _split_col(split: str) -> str:
    if split == "stock":
        return "split_stock"
    if split == "time":
        return "split_time"
    raise ValueError(f"Invalid split '{split}'. Expected 'stock' or 'time'.")


def conditional_rates(
    ds: pd.DataFrame,
    feature: str,
    split: str = "stock",
    bucket_edges: Optional[dict[str, list[float]]] = None,
    min_bucket: int = MIN_BUCKET,
) -> dict[str, Any]:
    """Compute per-bucket good_rate, lift, fwd60, mae across train and test splits."""
    scol = _split_col(split)
    if feature not in ds.columns:
        raise ValueError(f"Unknown feature '{feature}'")

    buckets = bucketize_series(ds[feature], feature, edges=bucket_edges)
    work = pd.DataFrame(
        {
            "bucket": buckets,
            "split": ds[scol],
            "good_entry": ds["good_entry"].astype(float),
            "fwd_ret_60": ds["fwd_ret_60"].astype(float),
            "mae": ds["mae"].astype(float),
        }
    )

    train_df = work.loc[work["split"] == "train"]
    test_df = work.loc[work["split"] == "test"]
    base_train = float(train_df["good_entry"].mean()) if len(train_df) else 0.0
    base_test = float(test_df["good_entry"].mean()) if len(test_df) else 0.0

    def _agg(sub: pd.DataFrame, base: float) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}
        for b, g in sub.groupby("bucket", observed=True):
            n = int(len(g))
            gr = float(g["good_entry"].mean()) if n else 0.0
            lift = (gr / base) if (n >= min_bucket and base > 0) else None
            fwd60 = float(g["fwd_ret_60"].mean()) if g["fwd_ret_60"].notna().any() else None
            mae_v = float(g["mae"].mean()) if g["mae"].notna().any() else None
            res[str(b)] = {
                "n": n,
                "good_rate": round(gr, 4),
                "lift": round(lift, 3) if lift is not None else None,
                "fwd60": round(fwd60, 4) if fwd60 is not None else None,
                "mae": round(mae_v, 4) if mae_v is not None else None,
            }
        return res

    tr_map = _agg(train_df, base_train)
    te_map = _agg(test_df, base_test)

    # Preserve bucket order
    if isinstance(buckets.dtype, pd.CategoricalDtype):
        order = [str(c) for c in buckets.cat.categories]
    else:
        order = ["yes", "no"] if set(tr_map.keys()) | set(te_map.keys()) <= {"yes", "no"} else sorted(set(tr_map) | set(te_map))

    rows: list[dict[str, Any]] = []
    for b in order:
        tr = tr_map.get(b, {"n": 0, "good_rate": None, "lift": None, "fwd60": None, "mae": None})
        te = te_map.get(b, {"n": 0, "good_rate": None, "lift": None, "fwd60": None, "mae": None})
        tl, el = tr["lift"], te["lift"]
        stable = False
        if tl is not None and el is not None:
            d_tr = tl - 1.0
            d_te = el - 1.0
            if (d_tr >= STABLE_DEV and d_te >= STABLE_DEV) or (d_tr <= -STABLE_DEV and d_te <= -STABLE_DEV):
                stable = True
        rows.append(
            {
                "bucket": b,
                "train": tr,
                "test": te,
                "stable": bool(stable),
            }
        )

    return _clean_scalar(
        {
            "feature": feature,
            "description": FEATURE_DESCRIPTIONS.get(feature, ""),
            "split": split,
            "base_train": round(base_train, 4),
            "base_test": round(base_test, 4),
            "buckets": rows,
        }
    )


def feature_summary(
    ds: pd.DataFrame,
    split: str = "stock",
    bucket_edges: Optional[dict[str, list[float]]] = None,
    min_bucket: int = MIN_BUCKET,
) -> list[dict[str, Any]]:
    """Rank all available features by test-split lift spread."""
    out: list[dict[str, Any]] = []
    for feat in ALL_FEATURES:
        if feat not in ds.columns:
            continue
        cr = conditional_rates(ds, feat, split=split, bucket_edges=bucket_edges, min_bucket=min_bucket)
        tr_lifts = [b["train"]["lift"] for b in cr["buckets"] if b["train"]["lift"] is not None]
        te_lifts = [b["test"]["lift"] for b in cr["buckets"] if b["test"]["lift"] is not None]
        tr_spread = round(max(tr_lifts) - min(tr_lifts), 3) if len(tr_lifts) >= 2 else 0.0
        te_spread = round(max(te_lifts) - min(te_lifts), 3) if len(te_lifts) >= 2 else 0.0
        stable_buckets = [b["bucket"] for b in cr["buckets"] if b["stable"]]
        best_test = max(cr["buckets"], key=lambda b: b["test"]["lift"] or -1.0) if te_lifts else None

        out.append(
            {
                "feature": feat,
                "description": FEATURE_DESCRIPTIONS.get(feat, ""),
                "train_spread": tr_spread,
                "test_spread": te_spread,
                "stable_count": len(stable_buckets),
                "stable_buckets": stable_buckets,
                "best_test_bucket": best_test["bucket"] if best_test else None,
                "best_test_lift": best_test["test"]["lift"] if best_test else None,
            }
        )

    out.sort(key=lambda r: (r["test_spread"], r["stable_count"]), reverse=True)
    return _clean_scalar(out)


def loss_taxonomy(trades: pd.DataFrame, ds: pd.DataFrame) -> dict[str, Any]:
    """Classify each backtest trade into winner / bought_extended / false_breakout / shaken_out / market_drawdown / other."""
    if trades is None or trades.empty:
        return {"total_trades": 0, "categories": [], "trades": []}

    ds_copy = ds.copy()
    ds_copy["date_str"] = pd.to_datetime(ds_copy["date"]).dt.strftime("%Y-%m-%d")
    lookup = ds_copy.set_index(["symbol", "date_str"])

    def _find_row(sym: str, dt_str: str) -> Optional[pd.Series]:
        key = (sym, dt_str)
        if key in lookup.index:
            val = lookup.loc[key]
            return val.iloc[0] if isinstance(val, pd.DataFrame) else val
        sub = ds_copy.loc[(ds_copy["symbol"] == sym) & (ds_copy["date_str"] <= dt_str)]
        if not sub.empty:
            return sub.iloc[-1]
        return None

    rows: list[dict[str, Any]] = []
    for _, tr in trades.iterrows():
        sym = str(tr.get("symbol", ""))
        pnl = float(tr.get("PnL", tr.get("pnl", 0.0)))
        bars_held = int(tr.get("BarsHeld", tr.get("bars_held", 0)))
        entry_dt = str(tr.get("EntryTime", tr.get("entry_time", "")))[:10]
        exit_dt = str(tr.get("ExitTime", tr.get("exit_time", "")))[:10]

        entry_row = _find_row(sym, entry_dt)
        exit_row = _find_row(sym, exit_dt)

        if pnl > 0:
            cat = "winner"
        else:
            cat = "other"
            if entry_row is not None:
                ext = entry_row.get("ext_sma50_atr", np.nan)
                rsi_v = entry_row.get("rsi", np.nan)
                if (pd.notna(ext) and float(ext) > 4.0) or (pd.notna(rsi_v) and float(rsi_v) > 75.0):
                    cat = "bought_extended"
            if cat == "other" and bars_held <= 5:
                cat = "false_breakout"
            if cat == "other" and exit_row is not None:
                fwd60 = exit_row.get("fwd_ret_60", np.nan)
                if pd.notna(fwd60) and float(fwd60) >= 0.10:
                    cat = "shaken_out"
            if cat == "other" and exit_row is not None:
                mkt = exit_row.get("market_above_200", True)
                if pd.notna(mkt) and not bool(mkt):
                    cat = "market_drawdown"

        rows.append(
            {
                "symbol": sym,
                "entry_time": entry_dt,
                "exit_time": exit_dt,
                "pnl": round(pnl, 2),
                "bars_held": bars_held,
                "exit_reason": str(tr.get("exit_reason", "")),
                "category": cat,
            }
        )

    out_df = pd.DataFrame(rows)
    meanings = {
        "winner": "Closed with positive PnL",
        "bought_extended": "Entered > 4 ATR above SMA50 or RSI > 75",
        "false_breakout": "Stopped out within 5 bars",
        "shaken_out": "Stock rallied >= +10% in the 60 bars after exit",
        "market_drawdown": "Benchmark (Nifty) was below its 200-day SMA at exit",
        "other": "Standard trend loss not matching the above",
    }

    cats = []
    for c_name in ["winner", "bought_extended", "false_breakout", "shaken_out", "market_drawdown", "other"]:
        sub = out_df.loc[out_df["category"] == c_name]
        cats.append(
            {
                "category": c_name,
                "meaning": meanings[c_name],
                "count": int(len(sub)),
                "total_pnl": round(float(sub["pnl"].sum()), 2) if len(sub) else 0.0,
                "avg_bars": round(float(sub["bars_held"].mean()), 1) if len(sub) else 0.0,
            }
        )

    rows.sort(key=lambda r: r["pnl"])
    return _clean_scalar(
        {
            "total_trades": int(len(rows)),
            "categories": cats,
            "trades": rows,
        }
    )


def test_rule(
    ds: pd.DataFrame,
    expr: str,
    why: str = "",
    split: str = "stock",
    log: bool = False,
    log_path: Path = LOG_PATH,
    min_n: int = 20,
) -> dict[str, Any]:
    """Evaluate a pandas query rule on train and test splits and optionally log to research_log.jsonl."""
    scol = _split_col(split)
    expr_clean = (expr or "").strip()
    if not expr_clean:
        raise ValueError("Rule expression cannot be empty")

    try:
        matched = ds.query(expr_clean)
    except Exception as exc:
        raise ValueError(f"Invalid rule expression '{expr_clean}': {exc}") from exc

    def _stats(split_val: str) -> dict[str, Any]:
        sub_all = ds.loc[ds[scol] == split_val]
        sub_m = matched.loc[matched[scol] == split_val]
        n_all = len(sub_all)
        n = len(sub_m)
        base_rate = float(sub_all["good_entry"].mean()) if n_all else 0.0
        good_rate = float(sub_m["good_entry"].mean()) if n else 0.0
        lift = (good_rate / base_rate) if (n >= min_n and base_rate > 0) else None
        fwd60 = float(sub_m["fwd_ret_60"].mean()) if (n and sub_m["fwd_ret_60"].notna().any()) else None
        base_fwd60 = float(sub_all["fwd_ret_60"].mean()) if (n_all and sub_all["fwd_ret_60"].notna().any()) else None
        mae_v = float(sub_m["mae"].mean()) if (n and sub_m["mae"].notna().any()) else None
        return {
            "n": int(n),
            "coverage": round(n / n_all, 4) if n_all else 0.0,
            "base_rate": round(base_rate, 4),
            "good_rate": round(good_rate, 4),
            "lift": round(lift, 3) if lift is not None else None,
            "fwd_ret_60": round(fwd60, 4) if fwd60 is not None else None,
            "base_fwd_ret_60": round(base_fwd60, 4) if base_fwd60 is not None else None,
            "mae": round(mae_v, 4) if mae_v is not None else None,
        }

    tr = _stats("train")
    te = _stats("test")

    tl, el = tr["lift"], te["lift"]
    if tl is None or el is None:
        verdict = "insufficient"
    elif tl >= 1.15 and el >= 1.15:
        verdict = "holds"
    elif tl <= 0.85 and el <= 0.85:
        verdict = "negative_holds"
    elif tl >= 1.15 and el < 1.15:
        verdict = "train_only"
    else:
        verdict = "noise"

    result = _clean_scalar(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "expr": expr_clean,
            "why": why,
            "split": split,
            "train": tr,
            "test": te,
            "verdict": verdict,
        }
    )

    if log:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")

    return result


def read_research_log(log_path: Path = LOG_PATH) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries
