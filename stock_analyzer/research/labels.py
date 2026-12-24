"""Forward outcome labelling for research datasets per §16."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_labels(
    df: pd.DataFrame,
    horizon: int = 60,
    target_pct: float = 0.15,
    max_dd_pct: float = 0.07,
) -> pd.DataFrame:
    """Compute forward returns, MFE, MAE, bars_to_target, good_entry, and label_valid."""
    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)

    out = pd.DataFrame(index=df.index)
    for k in (20, 60, 120):
        fwd = np.full(n, np.nan, dtype=float)
        if n > k:
            fwd[: n - k] = (close[k:] / close[: n - k]) - 1.0
        out[f"fwd_ret_{k}"] = fwd

    good_entry = np.zeros(n, dtype=bool)
    mfe = np.full(n, np.nan, dtype=float)
    mae = np.full(n, np.nan, dtype=float)
    bars_to_target = np.full(n, np.nan, dtype=float)
    label_valid = np.zeros(n, dtype=bool)

    for i in range(n):
        if i + horizon >= n:
            continue
        c0 = close[i]
        if not np.isfinite(c0) or c0 <= 0:
            continue
        label_valid[i] = True
        w_high = high[i + 1 : i + 1 + horizon]
        w_low = low[i + 1 : i + 1 + horizon]

        mfe[i] = float(np.nanmax(w_high) / c0 - 1.0)
        mae[i] = float(np.nanmin(w_low) / c0 - 1.0)

        target_p = c0 * (1.0 + target_pct)
        stop_p = c0 * (1.0 - max_dd_pct)

        hit_t = np.where(w_high >= target_p)[0]
        hit_s = np.where(w_low <= stop_p)[0]

        first_t = int(hit_t[0]) + 1 if len(hit_t) > 0 else None
        first_s = int(hit_s[0]) + 1 if len(hit_s) > 0 else None

        if first_t is not None:
            bars_to_target[i] = float(first_t)
            if first_s is None or first_t < first_s:
                good_entry[i] = True

    out["good_entry"] = good_entry
    out["mfe"] = mfe
    out["mae"] = mae
    out["bars_to_target"] = bars_to_target
    out["label_valid"] = label_valid
    return out
