"""Data layer: symbol normalisation, incremental delta OHLCV caching, cleaning, benchmark attachment."""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

SPLIT_DRIFT_THRESHOLD = 0.015  # >1.5% close mismatch on overlap date triggers full adjusted refetch


def normalize_symbol(symbol: str) -> str:
    """Normalise an NSE ticker symbol (e.g. 'sailife' -> 'SAILIFE.NS').

    Symbols starting with '^' (indices) or already containing '.' are left unchanged
    (stripped and uppercased for standard tickers; indices/dotted kept as stripped upper).
    """
    s = symbol.strip()
    if not s:
        raise ValueError("Symbol cannot be empty")
    if s.startswith("^") or "." in s:
        return s.upper()
    return f"{s.upper()}.NS"


def _cache_stem(sym: str) -> str:
    return sym.replace("^", "IDX_").replace(".", "_")


def _cache_paths(sym: str, data_dir: Path = DATA_DIR) -> tuple[Path, Path, Path]:
    stem = _cache_stem(sym)
    return data_dir / f"{stem}.parquet", data_dir / f"{stem}.pkl", data_dir / f"{stem}.meta.json"


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise columns, index timezone, deduplicate, sort, and drop NaN/phantom rows."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    cols = ["open", "high", "low", "close", "volume"]
    missing = [c for c in cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    out = out[cols].astype(float)

    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        # Keep wall-clock date, never tz_convert
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    out.index = idx

    out = out[~out.index.duplicated(keep="last")]
    out = out.sort_index()

    # Drop rows with NaN close
    out = out.dropna(subset=["close"])

    # Drop phantom rows: volume == 0 and open == close and high == low
    phantom = (out["volume"] == 0) & (out["open"] == out["close"]) & (out["high"] == out["low"])
    out = out.loc[~phantom].copy()

    return out


def _read_cached_df(parquet_path: Path, pkl_path: Path) -> Optional[pd.DataFrame]:
    if parquet_path.exists():
        try:
            return _clean(pd.read_parquet(parquet_path))
        except Exception:
            pass
    if pkl_path.exists():
        try:
            return _clean(pd.read_pickle(pkl_path))
        except Exception:
            pass
    return None


def _write_cached_df(df: pd.DataFrame, parquet_path: Path, pkl_path: Path) -> str:
    """Write DataFrame atomically to Parquet with automatic pickle fallback (WDAC-safe)."""
    try:
        tmp = parquet_path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp)
        os.replace(tmp, parquet_path)
        return "parquet"
    except Exception:
        tmp = pkl_path.with_suffix(".pkl.tmp")
        df.to_pickle(tmp)
        os.replace(tmp, pkl_path)
        return "pkl"


def _read_meta(meta_path: Path) -> dict:
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_meta(meta_path: Path, sym: str, requested_start: date, df: pd.DataFrame, fmt: str) -> None:
    meta = {
        "symbol": sym,
        "requested_start": requested_start.isoformat(),
        "fetched_at": datetime.now().isoformat(),
        "last_date": df.index[-1].date().isoformat() if len(df) else None,
        "rows": int(len(df)),
        "format": fmt,
    }
    tmp = meta_path.with_suffix(".meta.json.tmp")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp, meta_path)


def _has_corporate_action_drift(cached: pd.DataFrame, delta: pd.DataFrame) -> bool:
    """Detect retroactive split/bonus price adjustment mismatch on overlapping dates."""
    overlap = cached.index.intersection(delta.index)
    if len(overlap) == 0:
        return False
    # Check oldest overlap bar where close is positive (exclude today's forming bar if only 1 overlap)
    for ts in overlap[:-1] if len(overlap) > 1 else overlap:
        c_old = float(cached.loc[ts, "close"])
        c_new = float(delta.loc[ts, "close"])
        if c_old > 0 and abs(c_new - c_old) / c_old > SPLIT_DRIFT_THRESHOLD:
            return True
    return False


def _yf_history(sym: str, start: date, end: Optional[date] = None) -> pd.DataFrame:
    import yfinance as yf

    kwargs = {"start": start.isoformat(), "auto_adjust": True}
    if end is not None:
        kwargs["end"] = end.isoformat()
    raw = yf.Ticker(sym).history(**kwargs)
    return _clean(raw)


def fetch_ohlcv(
    symbol: str,
    years: float = 2.0,
    refresh: bool = False,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Fetch adjusted daily OHLCV with incremental delta caching.

    - Same day + covers requested_start: returns cached immediately (0 network calls).
    - Next day+: fetches only the recent delta (last_date - 3 days -> today) and merges.
    - Detects split/bonus adjustment drift on overlap bars and auto-refetches full history only then.
    - Backfills older bars if caller asks for a longer lookback without discarding newer cached rows.
    """
    sym = normalize_symbol(symbol)
    today = date.today()
    requested_start = today - timedelta(days=int(round(years * 365.25)) + 30)

    data_dir.mkdir(parents=True, exist_ok=True)
    parquet_path, pkl_path, meta_path = _cache_paths(sym, data_dir)

    cached = None if refresh else _read_cached_df(parquet_path, pkl_path)
    meta = {} if refresh else _read_meta(meta_path)

    cached_start_str = meta.get("requested_start")
    cached_start = date.fromisoformat(cached_start_str) if cached_start_str else None
    fetched_at_str = meta.get("fetched_at")
    fetched_today = False
    if fetched_at_str:
        try:
            fetched_today = datetime.fromisoformat(fetched_at_str).date() == today
        except Exception:
            fetched_today = False
    elif parquet_path.exists():
        fetched_today = datetime.fromtimestamp(parquet_path.stat().st_mtime).date() == today

    # Fast path: fresh today and already covers requested lookback
    if cached is not None and not cached.empty and fetched_today and cached_start and cached_start <= requested_start:
        return cached

    # Full fetch if refresh=True or no cache
    if cached is None or cached.empty or refresh:
        cleaned = _yf_history(sym, start=requested_start)
        if not cleaned.empty:
            fmt = _write_cached_df(cleaned, parquet_path, pkl_path)
            _write_meta(meta_path, sym, requested_start, cleaned, fmt)
        return cleaned

    merged = cached
    new_req_start = min(cached_start, requested_start) if cached_start else requested_start
    did_update = False

    try:
        # Backfill older history if caller requests more years
        first_cached_date = cached.index[0].date()
        if (cached_start is None and first_cached_date > requested_start + timedelta(days=7)) or (
            cached_start is not None and requested_start < cached_start
        ):
            older = _yf_history(sym, start=requested_start, end=first_cached_date + timedelta(days=2))
            if not older.empty:
                merged = _clean(pd.concat([older, merged]))
                did_update = True

        # Incremental forward delta if not fetched today
        if not fetched_today:
            last_cached_date = merged.index[-1].date()
            delta_start = last_cached_date - timedelta(days=3)
            delta = _yf_history(sym, start=delta_start)
            if not delta.empty:
                if _has_corporate_action_drift(merged, delta):
                    # Split / bonus retroactively changed adjusted prices -> clean full refetch
                    full = _yf_history(sym, start=new_req_start)
                    if not full.empty:
                        merged = full
                        did_update = True
                else:
                    merged = _clean(pd.concat([merged, delta]))
                    did_update = True
    except Exception:
        # Offline / transient yfinance issue: serve cached data instead of crashing
        return cached

    if did_update and not merged.empty:
        fmt = _write_cached_df(merged, parquet_path, pkl_path)
        _write_meta(meta_path, sym, new_req_start, merged, fmt)
    elif not fetched_today and not merged.empty:
        # Mark checked today (e.g. weekend/holiday with zero new bars) without rewriting Parquet
        fmt = meta.get("format") or ("parquet" if parquet_path.exists() else "pkl")
        _write_meta(meta_path, sym, new_req_start, merged, fmt)

    return merged


def attach_benchmark(
    df: pd.DataFrame,
    benchmark: str = "^NSEI",
    years: float = 2.0,
    refresh: bool = False,
    bench_df: Optional[pd.DataFrame] = None,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Attach benchmark close aligned to df's index (forward-filled)."""
    out = df.copy()
    if bench_df is None:
        bench_df = fetch_ohlcv(benchmark, years=years, refresh=refresh, data_dir=data_dir)
    if bench_df is None or bench_df.empty:
        out["bench_close"] = np.nan
        return out

    bench = bench_df["close"].reindex(out.index).ffill()
    out["bench_close"] = bench.astype(float)
    return out
