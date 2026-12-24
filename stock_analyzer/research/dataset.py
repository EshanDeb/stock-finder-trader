"""Research dataset builder, deterministic train/test splits, and Parquet persistence per §16."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ..config import Config
from ..data import ROOT_DIR, attach_benchmark, fetch_ohlcv, normalize_symbol
from ..indicators import add_indicators
from .features import fit_bucket_edges, compute_features
from .labels import compute_labels

RESEARCH_DIR = ROOT_DIR / "research"
DATASET_PATH = RESEARCH_DIR / "dataset.parquet"
META_PATH = RESEARCH_DIR / "dataset.meta.json"


def stock_split_for(symbol: str, seed: int = 42) -> str:
    """Deterministic 50/50 split by sha256(f'{seed}:{symbol}')[0] % 2."""
    digest = hashlib.sha256(f"{seed}:{symbol}".encode("utf-8")).digest()
    return "train" if (digest[0] % 2 == 0) else "test"


def build_dataset(
    symbols: list[str] | None = None,
    universe_path: Path | None = None,
    years: float = 5.0,
    horizon: int = 60,
    target_pct: float = 0.15,
    max_dd_pct: float = 0.07,
    time_cutoff: Optional[str] = None,
    seed: int = 42,
    cfg: Config | None = None,
    frames: Optional[dict[str, pd.DataFrame]] = None,
    bench_df: Optional[pd.DataFrame] = None,
    out_dir: Path = RESEARCH_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build and save the research dataset and metadata."""
    cfg = cfg or Config()

    if frames is None:
        sym_list: list[str] = []
        if symbols:
            sym_list.extend(symbols)
        elif universe_path is not None and Path(universe_path).exists():
            sym_list.extend(
                line.strip()
                for line in Path(universe_path).read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            )
        else:
            default_u = ROOT_DIR / "universe.txt"
            if default_u.exists():
                sym_list.extend(
                    line.strip()
                    for line in default_u.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")
                )
        if not sym_list:
            raise ValueError("No symbols provided for research dataset build")

        if bench_df is None:
            bench_df = fetch_ohlcv(cfg.benchmark, years=years)

        frames = {}
        for raw_s in sym_list:
            s = normalize_symbol(raw_s)
            df = fetch_ohlcv(s, years=years)
            if not df.empty:
                frames[s] = attach_benchmark(df, cfg.benchmark, years=years, bench_df=bench_df)

    parts: list[pd.DataFrame] = []
    for sym, df in frames.items():
        if df is None or df.empty:
            continue
        work = df.copy()
        if "bench_close" not in work.columns and bench_df is not None:
            work = attach_benchmark(work, cfg.benchmark, years=years, bench_df=bench_df)
        ind = add_indicators(work, cfg)
        feats = compute_features(ind)
        labs = compute_labels(ind, horizon=horizon, target_pct=target_pct, max_dd_pct=max_dd_pct)

        merged = pd.concat([feats, labs], axis=1)
        merged["symbol"] = sym
        merged["date"] = pd.DatetimeIndex(ind.index)
        merged["close"] = ind["close"].to_numpy(dtype=float)

        # Keep valid label windows and drop NaN rsi / ext_sma50_atr / atr_pct
        merged = merged.loc[merged["label_valid"]].copy()
        merged = merged.dropna(subset=["rsi", "ext_sma50_atr", "atr_pct"]).copy()
        if not merged.empty:
            merged["split_stock"] = stock_split_for(sym, seed=seed)
            parts.append(merged.reset_index(drop=True))

    if not parts:
        raise ValueError("No valid labelled rows produced for research dataset")

    ds = pd.concat(parts, ignore_index=True)
    ds["date"] = pd.to_datetime(ds["date"])

    if time_cutoff:
        cutoff_ts = pd.Timestamp(time_cutoff)
    else:
        cutoff_ts = pd.Timestamp(ds["date"].quantile(0.70))
    ds["split_time"] = ds["date"].map(lambda d: "test" if d >= cutoff_ts else "train")

    bucket_edges = fit_bucket_edges(ds)

    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = out_dir / "dataset.parquet"
    meta_path = out_dir / "dataset.meta.json"
    ds.to_parquet(ds_path, index=False)

    stock_train = ds.loc[ds["split_stock"] == "train", "good_entry"]
    stock_test = ds.loc[ds["split_stock"] == "test", "good_entry"]
    time_train = ds.loc[ds["split_time"] == "train", "good_entry"]
    time_test = ds.loc[ds["split_time"] == "test", "good_entry"]

    meta: dict[str, Any] = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(ds)),
        "stocks": int(ds["symbol"].nunique()),
        "symbols": sorted(ds["symbol"].unique().tolist()),
        "years": float(years),
        "horizon": int(horizon),
        "target_pct": float(target_pct),
        "max_dd_pct": float(max_dd_pct),
        "time_cutoff": cutoff_ts.date().isoformat(),
        "seed": int(seed),
        "base_rate": round(float(ds["good_entry"].mean()), 4),
        "stock_split_counts": {
            "train_stocks": int(ds.loc[ds["split_stock"] == "train", "symbol"].nunique()),
            "test_stocks": int(ds.loc[ds["split_stock"] == "test", "symbol"].nunique()),
            "train_rows": int(len(stock_train)),
            "test_rows": int(len(stock_test)),
        },
        "base_rates": {
            "stock": {
                "train": round(float(stock_train.mean()), 4) if len(stock_train) else None,
                "test": round(float(stock_test.mean()), 4) if len(stock_test) else None,
            },
            "time": {
                "train": round(float(time_train.mean()), 4) if len(time_train) else None,
                "test": round(float(time_test.mean()), 4) if len(time_test) else None,
            },
        },
        "bucket_edges": bucket_edges,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ds, meta


def load_dataset(out_dir: Path = RESEARCH_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    ds_path = out_dir / "dataset.parquet"
    meta_path = out_dir / "dataset.meta.json"
    if not ds_path.exists():
        raise FileNotFoundError(f"Research dataset not found at {ds_path}")
    ds = pd.read_parquet(ds_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return ds, meta
