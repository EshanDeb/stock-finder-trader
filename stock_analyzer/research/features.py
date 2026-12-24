"""Causal research features and train-only quintile bucketing per §16."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

NUMERIC_FEATURES: list[str] = [
    "rsi",
    "ext_sma50_atr",
    "ext_sma200_atr",
    "dist_sma20_pct",
    "vol_ratio",
    "pct_below_52w_high",
    "days_since_52w_high",
    "rs_3m",
    "rs_6m",
    "ret_20",
    "ret_60",
    "rvol_20",
    "atr_pct",
    "bb_width_rank",
    "macd_hist_atr",
    "sma50_slope_pct",
]

BOOLEAN_FEATURES: list[str] = [
    "ma_stack",
    "sma200_rising",
    "near_52w_high",
    "market_above_200",
    "breakout_20",
    "macd_bull_cross",
    "golden_cross",
    "above_sma50",
    "volume_surge",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + BOOLEAN_FEATURES

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "rsi": "14-bar Wilder RSI (0-100)",
    "ext_sma50_atr": "Distance above SMA50 measured in ATRs: (close - sma50) / atr",
    "ext_sma200_atr": "Distance above SMA200 measured in ATRs: (close - sma200) / atr",
    "dist_sma20_pct": "Percent distance from SMA20",
    "vol_ratio": "Today's volume divided by prior 20-bar average volume",
    "pct_below_52w_high": "Percent below rolling 252-bar high",
    "days_since_52w_high": "Trading bars since the rolling 252-bar high",
    "rs_3m": "63-bar stock return minus benchmark 63-bar return",
    "rs_6m": "126-bar stock return minus benchmark 126-bar return",
    "ret_20": "20-bar trailing return",
    "ret_60": "60-bar trailing return",
    "rvol_20": "Annualised 20-bar log-return volatility",
    "atr_pct": "ATR(14) as % of close",
    "bb_width_rank": "126-bar causal percentile rank of Bollinger Band width",
    "macd_hist_atr": "MACD histogram divided by ATR",
    "sma50_slope_pct": "20-bar percent change of SMA50",
    "ma_stack": "close > SMA20 > SMA50 > SMA200",
    "sma200_rising": "SMA200 higher than 20 bars ago",
    "near_52w_high": "Within 25% of 52-week high",
    "market_above_200": "Benchmark close above its 200-day SMA",
    "breakout_20": "Close above prior 20-bar high",
    "macd_bull_cross": "MACD histogram > 0 and crossed from <= 0 within last 3 bars",
    "golden_cross": "SMA50 > SMA200",
    "above_sma50": "Close > SMA50",
    "volume_surge": "Volume >= 1.5x 20-bar average on an up day",
}


def _days_since_rolling_high(high: pd.Series, window: int = 252) -> pd.Series:
    arr = high.to_numpy(dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        start = max(0, i - window + 1)
        seg = arr[start : i + 1]
        if np.isnan(seg).all():
            continue
        mx = np.nanmax(seg)
        # Most recent bar in window achieving max
        matches = np.where(seg == mx)[0]
        last_idx = int(matches[-1])
        out[i] = float((len(seg) - 1) - last_idx)
    return pd.Series(out, index=high.index)


def _causal_pct_rank(series: pd.Series, window: int = 126) -> pd.Series:
    arr = series.to_numpy(dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        val = arr[i]
        if not np.isfinite(val):
            continue
        start = max(0, i - window + 1)
        seg = arr[start : i + 1]
        valid = seg[np.isfinite(seg)]
        if len(valid) < 20:
            continue
        out[i] = float(np.mean(valid <= val))
    return pd.Series(out, index=series.index)


def compute_features(ind: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal numeric and boolean research features from an indicator DataFrame."""
    close = ind["close"]
    high = ind["high"]
    volume = ind["volume"]
    atr_s = ind["atr"].replace(0.0, np.nan)
    sma20 = ind["sma_short"]
    sma50 = ind["sma_mid"]
    sma200 = ind["sma_long"]
    vol_sma = ind["vol_sma"].replace(0.0, np.nan)
    high_52w = ind["high_52w"].replace(0.0, np.nan)

    feat = pd.DataFrame(index=ind.index)
    feat["rsi"] = ind["rsi"]
    feat["ext_sma50_atr"] = (close - sma50) / atr_s
    feat["ext_sma200_atr"] = (close - sma200) / atr_s
    feat["dist_sma20_pct"] = ((close / sma20) - 1.0) * 100.0
    feat["vol_ratio"] = volume / vol_sma
    feat["pct_below_52w_high"] = ((high_52w - close) / high_52w) * 100.0
    feat["days_since_52w_high"] = _days_since_rolling_high(high, 252)

    if "bench_close" in ind.columns and not ind["bench_close"].isna().all():
        bc = ind["bench_close"]
        feat["rs_3m"] = close.pct_change(63) - bc.pct_change(63)
        feat["rs_6m"] = close.pct_change(126) - bc.pct_change(126)
    else:
        feat["rs_3m"] = np.nan
        feat["rs_6m"] = np.nan

    feat["ret_20"] = close.pct_change(20)
    feat["ret_60"] = close.pct_change(60)
    log_ret = np.log(close / close.shift(1))
    feat["rvol_20"] = log_ret.rolling(20, min_periods=20).std() * np.sqrt(252.0)
    feat["atr_pct"] = (ind["atr"] / close.replace(0.0, np.nan)) * 100.0
    feat["bb_width_rank"] = _causal_pct_rank(ind["bb_width"], 126)
    feat["macd_hist_atr"] = ind["macd_hist"] / atr_s
    feat["sma50_slope_pct"] = ((sma50 / sma50.shift(20)) - 1.0) * 100.0

    # Boolean features
    feat["ma_stack"] = ((close > sma20) & (sma20 > sma50) & (sma50 > sma200)).fillna(False).astype(bool)
    feat["sma200_rising"] = (sma200 > sma200.shift(20)).fillna(False).astype(bool)
    feat["near_52w_high"] = (feat["pct_below_52w_high"] <= 25.0).fillna(False).astype(bool)

    if "bench_close" in ind.columns and "bench_sma" in ind.columns:
        feat["market_above_200"] = (ind["bench_close"] > ind["bench_sma"]).fillna(False).astype(bool)
    else:
        feat["market_above_200"] = False

    feat["breakout_20"] = (close > ind["prior_high"]).fillna(False).astype(bool)

    # macd_bull_cross within 3 bars
    hist = ind["macd_hist"]
    cross_up = ((hist.shift(1) <= 0) & (hist > 0)).fillna(False)
    recent_cross = cross_up.rolling(3, min_periods=1).max().fillna(0).astype(bool)
    feat["macd_bull_cross"] = ((hist > 0) & recent_cross).fillna(False).astype(bool)

    feat["golden_cross"] = (sma50 > sma200).fillna(False).astype(bool)
    feat["above_sma50"] = (close > sma50).fillna(False).astype(bool)
    feat["volume_surge"] = ((volume >= 1.5 * ind["vol_sma"]) & (close > close.shift(1))).fillna(False).astype(bool)

    return feat


def fit_bucket_edges(ds: pd.DataFrame) -> dict[str, list[float]]:
    """Fit quintile edges on train(stock) ∩ train(time) only."""
    mask = (ds["split_stock"] == "train") & (ds["split_time"] == "train")
    train = ds.loc[mask]
    if train.empty:
        train = ds
    edges: dict[str, list[float]] = {}
    for col in NUMERIC_FEATURES:
        if col not in train.columns:
            continue
        vals = train[col].dropna().to_numpy(dtype=float)
        if len(vals) < 10:
            continue
        qs = np.quantile(vals, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        # Deduplicate strictly increasing edges
        uniq = np.unique(qs)
        if len(uniq) >= 3:
            edges[col] = [float(x) for x in uniq]
    return edges


def bucketize_series(
    series: pd.Series,
    feature: str,
    edges: dict[str, list[float]] | None = None,
) -> pd.Series:
    """Bucket a numeric feature into 'Q1 [a, b]' labels or a boolean feature into 'yes'/'no'."""
    if feature in BOOLEAN_FEATURES or pd.api.types.is_bool_dtype(series):
        return series.map(lambda v: "yes" if bool(v) else "no")

    e = (edges or {}).get(feature)
    if not e or len(e) < 3:
        vals = series.dropna().to_numpy(dtype=float)
        if len(vals) < 5:
            return pd.Series(["NA"] * len(series), index=series.index)
        e = [float(x) for x in np.unique(np.quantile(vals, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))]
        if len(e) < 3:
            return pd.Series(["Q1"] * len(series), index=series.index)

    bins = [-np.inf] + e[1:-1] + [np.inf]
    labels = []
    for idx in range(len(e) - 1):
        labels.append(f"Q{idx + 1} [{e[idx]:.2f}, {e[idx + 1]:.2f}]")
    cat = pd.cut(series.astype(float), bins=bins, labels=labels, include_lowest=True)
    return cat
