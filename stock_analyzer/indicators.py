"""Causal technical indicators built in pure pandas/numpy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI; returns 100.0 when average loss is 0 and avg gain > 0 (or flat gains)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain is valid:
    valid = avg_gain.notna() & avg_loss.notna()
    zero_loss = valid & (avg_loss == 0.0)
    out = out.where(~zero_loss, np.where(avg_gain == 0.0, 50.0, 100.0))
    # Wait: if avg_loss == 0 and avg_gain > 0 -> 100.0; if avg_gain == 0 and avg_loss > 0 -> 0.0
    zero_gain = valid & (avg_gain == 0.0) & (avg_loss > 0.0)
    out = out.where(~zero_gain, 0.0)
    return out


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD with the first (slow + signal) bars masked as NaN."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig

    warmup = slow + signal
    if len(series) > 0:
        mask_len = min(warmup, len(series))
        line.iloc[:mask_len] = np.nan
        sig.iloc[:mask_len] = np.nan
        hist.iloc[:mask_len] = np.nan

    return line, sig, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's Average True Range."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    # fmax ignores NaN (first bar has no previous close), and avoids building a 3-column frame
    tr = pd.Series(
        np.fmax(np.fmax((high - low).to_numpy(), (high - prev_close).abs().to_numpy()), (low - prev_close).abs().to_numpy()),
        index=df.index,
    )
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def bollinger(
    series: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands with population std (ddof=0) and width = (upper - lower) / mid."""
    mid = series.rolling(period, min_periods=period).mean()
    std = series.rolling(period, min_periods=period).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid.replace(0.0, np.nan)
    return mid, upper, lower, width


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume: cumsum(sign(diff(close)) * volume)."""
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def pivot_highs(high: pd.Series, width: int = 5) -> pd.Series:
    """Bar equals centered rolling max over 2*width+1; last `width` bars are never pivots."""
    window = 2 * width + 1
    roll_max = high.rolling(window, center=True, min_periods=window).max()
    is_pivot = (high == roll_max) & roll_max.notna()
    if width > 0 and len(is_pivot) > 0:
        is_pivot.iloc[-width:] = False
        is_pivot.iloc[:width] = False
    return is_pivot.astype(bool)


def pivot_lows(low: pd.Series, width: int = 5) -> pd.Series:
    """Bar equals centered rolling min over 2*width+1; last `width` bars are never pivots."""
    window = 2 * width + 1
    roll_min = low.rolling(window, center=True, min_periods=window).min()
    is_pivot = (low == roll_min) & roll_min.notna()
    if width > 0 and len(is_pivot) > 0:
        is_pivot.iloc[-width:] = False
        is_pivot.iloc[:width] = False
    return is_pivot.astype(bool)


def weekly_fractals(df: pd.DataFrame, width: int = 2) -> tuple[pd.Series, pd.Series]:
    """Strictly causal Bill Williams Weekly Fractals (default width=2, 5-week window).

    Resamples daily OHLCV to W-FRI, confirms a pivot only after `width` full weeks close,
    and projects forward onto daily bars starting the day after Friday confirmation.
    """
    if df is None or df.empty:
        empty = pd.Series(dtype=float, index=df.index if df is not None else None)
        return empty, empty

    wk = df.resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    if len(wk) < 2 * width + 1:
        nan_s = pd.Series(np.nan, index=df.index, dtype=float)
        return nan_s, nan_s

    win = 2 * width + 1
    rh = wk["high"].rolling(win, center=True, min_periods=win).max()
    rl = wk["low"].rolling(win, center=True, min_periods=win).min()
    is_fh = (wk["high"] == rh) & rh.notna()
    is_fl = (wk["low"] == rl) & rl.notna()

    # Confirmation becomes known only AFTER `width` subsequent weeks complete
    fh_val = wk["high"].where(is_fh, np.nan).shift(width).ffill()
    fl_val = wk["low"].where(is_fl, np.nan).shift(width).ffill()

    wk_out = pd.DataFrame(
        {"fh": fh_val.to_numpy(dtype=float), "fl": fl_val.to_numpy(dtype=float)},
        index=wk.index + pd.Timedelta(days=1),
    )
    aligned_fh = wk_out["fh"].reindex(df.index, method="ffill").astype(float)
    aligned_fl = wk_out["fl"].reindex(df.index, method="ffill").astype(float)
    return aligned_fl, aligned_fh


def weekly_fractal_levels(
    df: pd.DataFrame,
    width: int = 2,
    cluster_pct: float = 0.04,
) -> pd.DataFrame:
    """Strictly causal weekly Fractals(width) + multi-retest S/R clusters.

    Resamples daily OHLCV to W-FRI, confirms strict unique pivots only after `width`
    completed weeks, and shifts Friday -> Saturday (+1 day) so values never leak into
    an incomplete week.
    """
    cols = [
        "w_frac_low",
        "w_frac_high",
        "w_frac_low_prev2",
        "w_frac_low_min2",
        "w_sr_sup",
        "w_sr_res",
    ]
    if df is None or df.empty:
        return pd.DataFrame(index=df.index if df is not None else None, columns=cols, dtype=float)

    wk = df.resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    nw = len(wk)
    if nw < 2 * width + 1:
        return pd.DataFrame(np.nan, index=df.index, columns=cols, dtype=float)

    h = wk["high"].to_numpy(dtype=float)
    l = wk["low"].to_numpy(dtype=float)

    is_fh = np.zeros(nw, dtype=bool)
    is_fl = np.zeros(nw, dtype=bool)
    for i in range(width, nw - width):
        hw = h[i - width : i + width + 1]
        lw = l[i - width : i + width + 1]
        if h[i] >= np.max(hw) and np.sum(hw == h[i]) == 1:
            is_fh[i] = True
        if l[i] <= np.min(lw) and np.sum(lw == l[i]) == 1:
            is_fl[i] = True

    out = {c: np.full(nw, np.nan, dtype=float) for c in cols}
    conf_lows: list[tuple[int, float]] = []
    conf_highs: list[tuple[int, float]] = []

    def _best_cluster(vals: list[float]) -> float:
        if len(vals) < 2:
            return np.nan
        best_cnt = 0
        best_lvl = np.nan
        for v in vals:
            if v <= 0:
                continue
            grp = [x for x in vals if abs(x - v) / v <= cluster_pct]
            if len(grp) >= 2 and len(grp) > best_cnt:
                best_cnt = len(grp)
                best_lvl = float(np.median(grp))
        return best_lvl

    for t in range(nw):
        src = t - width
        if src >= 0:
            if is_fl[src]:
                conf_lows.append((t, float(l[src])))
            if is_fh[src]:
                conf_highs.append((t, float(h[src])))

        if conf_lows:
            out["w_frac_low"][t] = conf_lows[-1][1]
            if len(conf_lows) >= 2:
                out["w_frac_low_prev2"][t] = conf_lows[-2][1]
                out["w_frac_low_min2"][t] = min(conf_lows[-1][1], conf_lows[-2][1])
            rec_l52 = [v for wt, v in conf_lows if t - wt <= 52]
            out["w_sr_sup"][t] = _best_cluster(rec_l52)

        if conf_highs:
            out["w_frac_high"][t] = conf_highs[-1][1]
            rec_h52 = [v for wt, v in conf_highs if t - wt <= 52]
            out["w_sr_res"][t] = _best_cluster(rec_h52)

    wk_out = pd.DataFrame(out, index=wk.index + pd.Timedelta(days=1))
    return wk_out.reindex(df.index, method="ffill").astype(float)


def frama_channel(
    df: pd.DataFrame,
    N: int = 26,
    distance: float = 1.5,
    vol_len: int = 200,
) -> pd.DataFrame:
    """Strictly causal FRAMA Channel (ported from BigBeluga Pine v5 indicator).

    Returns DataFrame with frama_filt, frama_upper, frama_lower, frama_break_up,
    frama_break_dn, and frama_state (+1.0 green/up, -1.0 blue/down, 0.0 neutral).
    """
    if N < 2 or N % 2 != 0:
        raise ValueError("N must be an even integer >= 2")
    cols = ["frama_filt", "frama_upper", "frama_lower", "frama_break_up", "frama_break_dn", "frama_state"]
    if df is None or df.empty:
        return pd.DataFrame(index=df.index if df is not None else None, columns=cols, dtype=float)

    half = N // 2
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    hl2 = 0.5 * (high + low)
    hlc3 = (high + low + close) / 3.0
    vol = pd.Series(high - low, index=df.index).rolling(vol_len, min_periods=vol_len).mean().to_numpy(dtype=float)

    h_s = pd.Series(high)
    l_s = pd.Series(low)
    n3 = ((h_s.rolling(N).max() - l_s.rolling(N).min()) / N).to_numpy(dtype=float)
    n1 = ((h_s.rolling(half).max() - l_s.rolling(half).min()) / half).to_numpy(dtype=float)
    n2 = ((h_s.shift(half).rolling(half).max() - l_s.shift(half).rolling(half).min()) / half).to_numpy(dtype=float)

    filt = np.full(n, np.nan, dtype=float)
    raw_buf = np.zeros(5, dtype=float)
    prev_filt = np.nan
    for i in range(n):
        p = hl2[i]
        if not np.isfinite(p):
            continue
        if np.isfinite(n1[i]) and np.isfinite(n2[i]) and np.isfinite(n3[i]) and n1[i] > 0 and n2[i] > 0 and n3[i] > 0:
            dimen = (np.log(n1[i] + n2[i]) - np.log(n3[i])) / np.log(2.0)
            alpha = float(np.clip(np.exp(-4.6 * (dimen - 1.0)), 0.01, 1.0))
        else:
            alpha = 1.0
        cur = p if not np.isfinite(prev_filt) else (alpha * p + (1.0 - alpha) * prev_filt)
        raw_buf[i % 5] = p if i < N + 1 else cur
        sm = float(np.mean(raw_buf)) if i >= 4 else np.nan
        filt[i] = sm
        prev_filt = sm if np.isfinite(sm) else cur

    upper = filt + vol * distance
    lower = filt - vol * distance

    prev_hlc3 = np.roll(hlc3, 1)
    prev_hlc3[0] = np.nan
    prev_up = np.roll(upper, 1)
    prev_up[0] = np.nan
    prev_lo = np.roll(lower, 1)
    prev_lo[0] = np.nan
    break_up = (prev_hlc3 <= prev_up) & (hlc3 > upper)
    break_dn = (prev_hlc3 >= prev_lo) & (hlc3 < lower)

    state = np.zeros(n, dtype=float)
    cur_st = 0.0
    for i in range(1, n):
        if np.isfinite(filt[i]) and np.isfinite(filt[i - 1]):
            if (close[i - 1] <= filt[i - 1] and close[i] > filt[i]) or (close[i - 1] >= filt[i - 1] and close[i] < filt[i]):
                cur_st = 0.0
        if break_up[i]:
            cur_st = 1.0
        elif break_dn[i]:
            cur_st = -1.0
        state[i] = cur_st

    return pd.DataFrame(
        {
            "frama_filt": filt,
            "frama_upper": upper,
            "frama_lower": lower,
            "frama_break_up": break_up.astype(float),
            "frama_break_dn": break_dn.astype(float),
            "frama_state": state,
        },
        index=df.index,
    )


def mask_unconfirmed_pivots(ind: pd.DataFrame, width: int) -> pd.DataFrame:
    """Return a copy of `ind` with the last `width` bars' pivot flags forced False."""
    out = ind.copy()
    if width > 0 and len(out) > 0:
        if "pivot_high" in out.columns:
            out.iloc[-width:, out.columns.get_loc("pivot_high")] = False
        if "pivot_low" in out.columns:
            out.iloc[-width:, out.columns.get_loc("pivot_low")] = False
    return out


def add_indicators(df: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Compute and attach all standard causal indicators to an OHLCV DataFrame."""
    cfg = cfg or Config()
    out = df.copy()

    close = out["close"]
    high = out["high"]
    low = out["low"]
    volume = out["volume"]

    out["sma_short"] = sma(close, cfg.short_ma)
    out["sma_mid"] = sma(close, cfg.mid_ma)
    out["sma_long"] = sma(close, cfg.long_ma)
    out["ema_short"] = ema(close, cfg.short_ma)

    out["rsi"] = rsi(close, cfg.rsi_period)

    m_line, m_sig, m_hist = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    out["macd"] = m_line
    out["macd_signal"] = m_sig
    out["macd_hist"] = m_hist

    out["atr"] = atr(out, cfg.atr_period)

    bb_m, bb_u, bb_l, bb_w = bollinger(close, cfg.bb_period, cfg.bb_std)
    out["bb_mid"] = bb_m
    out["bb_upper"] = bb_u
    out["bb_lower"] = bb_l
    out["bb_width"] = bb_w

    out["obv"] = obv(close, volume)
    out["vol_sma"] = volume.shift(1).rolling(cfg.volume_ma, min_periods=cfg.volume_ma).mean()
    out["prior_high"] = high.shift(1).rolling(cfg.breakout_lookback, min_periods=cfg.breakout_lookback).max()

    out["high_52w"] = high.rolling(cfg.high_52w_bars, min_periods=1).max()
    out["low_52w"] = low.rolling(cfg.high_52w_bars, min_periods=1).min()

    out["pivot_high"] = pivot_highs(high, cfg.pivot_width)
    out["pivot_low"] = pivot_lows(low, cfg.pivot_width)

    out["chandelier"] = (
        high.rolling(cfg.chandelier_lookback, min_periods=cfg.chandelier_lookback).max()
        - cfg.chandelier_mult * out["atr"]
    )

    if "bench_close" in out.columns:
        out["bench_sma"] = sma(out["bench_close"], cfg.market_ma)

    return out
