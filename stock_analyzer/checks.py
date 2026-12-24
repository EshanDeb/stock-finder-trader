"""Technical check primitives for regime, triggers, confirmation, context, and risk."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import Config

GROUP_WEIGHTS: dict[str, float] = {
    "regime": 2.0,
    "trigger": 2.0,
    "confirmation": 1.5,
    "context": 1.0,
    "risk": 0.0,
}

TALIB_BULLISH_PATTERNS = [
    ("CDLHAMMER", "hammer", False),
    ("CDLINVERTEDHAMMER", "inverted_hammer", False),
    ("CDLENGULFING", "engulfing", True),
    ("CDLPIERCING", "piercing", False),
    ("CDLMORNINGSTAR", "morning_star", False),
    ("CDLMORNINGDOJISTAR", "morning_doji_star", False),
    ("CDL3WHITESOLDIERS", "3_white_soldiers", False),
    ("CDLHARAMI", "harami", True),
    ("CDLHARAMICROSS", "harami_cross", True),
    ("CDLDRAGONFLYDOJI", "dragonfly_doji", False),
    ("CDLMARUBOZU", "marubozu", True),
    ("CDL3INSIDE", "3_inside_up", True),
    ("CDL3OUTSIDE", "3_outside_up", True),
    ("CDLKICKING", "kicking", True),
    ("CDLABANDONEDBABY", "abandoned_baby", True),
    ("CDLRISEFALL3METHODS", "rising_3_methods", True),
]


def _clean_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 4)
    if isinstance(val, pd.Timestamp):
        return val.date().isoformat()
    if isinstance(val, dict):
        return {str(k): _clean_scalar(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_scalar(v) for v in val]
    return val


@dataclass
class CheckResult:
    name: str
    group: str
    passed: Optional[bool]
    detail: str
    values: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> str:
        if self.passed is None:
            return "NA"
        return "PASS" if bool(self.passed) else "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group,
            "passed": None if self.passed is None else bool(self.passed),
            "status": self.status,
            "detail": self.detail,
            "values": _clean_scalar(self.values),
        }


def _isfinite(v: Any) -> bool:
    if v is None:
        return False
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def check_ma_stack(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    row = ind.iloc[-1]
    c, s20, s50, s200 = row["close"], row["sma_short"], row["sma_mid"], row["sma_long"]
    if not all(_isfinite(x) for x in (c, s20, s50, s200)):
        return CheckResult(
            name="ma_stack",
            group="regime",
            passed=None,
            detail=f"Need {cfg.long_ma} bars for SMA stack (have {len(ind)})",
            values={"close": c, "sma_short": s20, "sma_mid": s50, "sma_long": s200},
        )
    ok = bool(c > s20 > s50 > s200)
    detail = (
        f"Close {c:.2f} > SMA{cfg.short_ma} {s20:.2f} > SMA{cfg.mid_ma} {s50:.2f} > SMA{cfg.long_ma} {s200:.2f}"
        if ok
        else f"MAs not stacked bullishly (close {c:.2f}, SMA{cfg.short_ma} {s20:.2f}, SMA{cfg.mid_ma} {s50:.2f}, SMA{cfg.long_ma} {s200:.2f})"
    )
    return CheckResult(
        name="ma_stack",
        group="regime",
        passed=ok,
        detail=detail,
        values={"close": c, "sma_short": s20, "sma_mid": s50, "sma_long": s200},
    )


def check_long_ma_rising(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    lb = cfg.long_ma_slope_lookback
    if len(ind) <= lb:
        return CheckResult(
            name="long_ma_rising",
            group="regime",
            passed=None,
            detail=f"Need {cfg.min_bars_for_regime} bars to check SMA{cfg.long_ma} slope (have {len(ind)})",
        )
    now_v = ind["sma_long"].iloc[-1]
    prev_v = ind["sma_long"].iloc[-1 - lb]
    if not (_isfinite(now_v) and _isfinite(prev_v)):
        return CheckResult(
            name="long_ma_rising",
            group="regime",
            passed=None,
            detail=f"SMA{cfg.long_ma} not yet available {lb} bars ago",
            values={"sma_long_now": now_v, "sma_long_prev": prev_v},
        )
    ok = bool(now_v > prev_v)
    pct = ((now_v / prev_v) - 1.0) * 100.0 if prev_v else 0.0
    detail = f"SMA{cfg.long_ma} {'rising' if ok else 'falling/flat'} ({pct:+.2f}% over {lb} bars)"
    return CheckResult(
        name="long_ma_rising",
        group="regime",
        passed=ok,
        detail=detail,
        values={"sma_long_now": now_v, "sma_long_prev": prev_v, "change_pct": pct},
    )


def check_near_52w_high(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    row = ind.iloc[-1]
    c, h52 = row["close"], row["high_52w"]
    if not (_isfinite(c) and _isfinite(h52) and h52 > 0):
        return CheckResult(name="near_52w_high", group="regime", passed=None, detail="Insufficient price data")
    pct_below = (h52 - c) / h52
    ok = bool(pct_below <= cfg.near_high_pct)
    note = f" (note: only {len(ind)} bars available, < {cfg.high_52w_bars})" if len(ind) < cfg.high_52w_bars else ""
    detail = f"{pct_below * 100:.1f}% below 52w high {h52:.2f} (limit {cfg.near_high_pct * 100:.0f}%){note}"
    return CheckResult(
        name="near_52w_high",
        group="regime",
        passed=ok,
        detail=detail,
        values={"close": c, "high_52w": h52, "pct_below": pct_below * 100.0},
    )


def check_market_regime(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    if "bench_close" not in ind.columns or "bench_sma" not in ind.columns:
        return CheckResult(
            name="market_regime",
            group="regime",
            passed=None,
            detail="Benchmark data not attached",
        )
    bc = ind["bench_close"].iloc[-1]
    bsma = ind["bench_sma"].iloc[-1]
    if not (_isfinite(bc) and _isfinite(bsma)):
        return CheckResult(
            name="market_regime",
            group="regime",
            passed=None,
            detail=f"Benchmark SMA{cfg.market_ma} unavailable",
            values={"bench_close": bc, "bench_sma": bsma},
        )
    ok = bool(bc > bsma)
    detail = f"{cfg.benchmark} {bc:.1f} {'>' if ok else '<='} SMA{cfg.market_ma} {bsma:.1f}"
    return CheckResult(
        name="market_regime",
        group="regime",
        passed=ok,
        detail=detail,
        values={"bench_close": bc, "bench_sma": bsma},
    )


def check_breakout(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    row = ind.iloc[-1]
    c, ph = row["close"], row["prior_high"]
    if not (_isfinite(c) and _isfinite(ph)):
        return CheckResult(
            name="breakout",
            group="trigger",
            passed=None,
            detail=f"Need {cfg.breakout_lookback + 1} bars for breakout",
        )
    ok = bool(c > ph)
    detail = (
        f"Close {c:.2f} broke above {cfg.breakout_lookback}-bar high {ph:.2f}"
        if ok
        else f"Close {c:.2f} below {cfg.breakout_lookback}-bar high {ph:.2f}"
    )
    return CheckResult(
        name="breakout",
        group="trigger",
        passed=ok,
        detail=detail,
        values={"close": c, "level": ph},
    )


def check_macd_bull_cross(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    hist = ind["macd_hist"]
    if len(hist) < cfg.macd_cross_within + 1 or not _isfinite(hist.iloc[-1]):
        return CheckResult(
            name="macd_bull_cross",
            group="trigger",
            passed=None,
            detail="MACD histogram unavailable",
        )
    now_pos = bool(hist.iloc[-1] > 0)
    recent = hist.iloc[-(cfg.macd_cross_within + 1) :]
    crossed = False
    for idx in range(1, len(recent)):
        prev_v = recent.iloc[idx - 1]
        curr_v = recent.iloc[idx]
        if _isfinite(prev_v) and _isfinite(curr_v) and prev_v <= 0 and curr_v > 0:
            crossed = True
            break
    ok = bool(now_pos and crossed)
    detail = (
        f"MACD histogram crossed above 0 within last {cfg.macd_cross_within} bars (now {hist.iloc[-1]:.3f})"
        if ok
        else f"No fresh bullish MACD cross (hist {hist.iloc[-1]:.3f})"
    )
    return CheckResult(
        name="macd_bull_cross",
        group="trigger",
        passed=ok,
        detail=detail,
        values={"macd_hist": hist.iloc[-1]},
    )


def check_squeeze_release(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    need = cfg.squeeze_lookback + cfg.squeeze_release_within
    if len(ind) < need:
        return CheckResult(
            name="squeeze_release",
            group="trigger",
            passed=None,
            detail=f"Need {need} bars for Bollinger squeeze check",
        )
    bb_w = ind["bb_width"]
    recent_w = bb_w.iloc[-cfg.squeeze_release_within :]
    prior_w = bb_w.iloc[-(cfg.squeeze_lookback + cfg.squeeze_release_within) : -cfg.squeeze_release_within]
    c = ind["close"].iloc[-1]
    bb_u = ind["bb_upper"].iloc[-1]
    if recent_w.isna().all() or prior_w.isna().all() or not (_isfinite(c) and _isfinite(bb_u)):
        return CheckResult(
            name="squeeze_release",
            group="trigger",
            passed=None,
            detail="Bollinger band width unavailable",
        )
    was_squeezed = bool(recent_w.min() <= prior_w.min())
    released = bool(c > bb_u)
    ok = bool(was_squeezed and released)
    detail = (
        f"Squeeze released: close {c:.2f} > upper BB {bb_u:.2f}"
        if ok
        else f"No squeeze release (squeezed={was_squeezed}, close>upper={released})"
    )
    return CheckResult(
        name="squeeze_release",
        group="trigger",
        passed=ok,
        detail=detail,
        values={"recent_min_width": recent_w.min(), "prior_min_width": prior_w.min(), "close": c, "bb_upper": bb_u},
    )


def check_volume_surge(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    if len(ind) < 2:
        return CheckResult(name="volume_surge", group="confirmation", passed=None, detail="Insufficient bars")
    vol = ind["volume"].iloc[-1]
    vol_sma = ind["vol_sma"].iloc[-1]
    c = ind["close"].iloc[-1]
    prev_c = ind["close"].iloc[-2]
    if not (_isfinite(vol) and _isfinite(vol_sma) and vol_sma > 0 and _isfinite(c) and _isfinite(prev_c)):
        return CheckResult(name="volume_surge", group="confirmation", passed=None, detail="Volume SMA unavailable")
    ratio = float(vol / vol_sma)
    ok = bool((vol >= cfg.volume_mult * vol_sma) and (c > prev_c))
    detail = (
        f"Volume {ratio:.2f}x average on an up day (threshold {cfg.volume_mult}x)"
        if ok
        else f"Volume {ratio:.2f}x average ({'up' if c > prev_c else 'down/flat'} day; need >= {cfg.volume_mult}x on up day)"
    )
    return CheckResult(
        name="volume_surge",
        group="confirmation",
        passed=ok,
        detail=detail,
        values={"volume": vol, "vol_sma": vol_sma, "ratio": ratio},
    )


def check_obv_new_high(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    if len(ind) < cfg.obv_lookback:
        return CheckResult(
            name="obv_new_high",
            group="confirmation",
            passed=None,
            detail=f"Need {cfg.obv_lookback} bars for OBV high",
        )
    window = ind["obv"].iloc[-cfg.obv_lookback :]
    cur = window.iloc[-1]
    mx = window.max()
    if not (_isfinite(cur) and _isfinite(mx)):
        return CheckResult(name="obv_new_high", group="confirmation", passed=None, detail="OBV unavailable")
    ok = bool(cur >= mx)
    detail = f"OBV {'at' if ok else 'below'} {cfg.obv_lookback}-bar high"
    return CheckResult(
        name="obv_new_high",
        group="confirmation",
        passed=ok,
        detail=detail,
        values={"obv": cur, "obv_max": mx},
    )


def check_relative_strength(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    group = "regime" if cfg.rs_as_gate else "confirmation"
    if "bench_close" not in ind.columns or ind["bench_close"].isna().all():
        return CheckResult(
            name="relative_strength",
            group=group,
            passed=None,
            detail="Benchmark not available",
        )
    lb = cfg.rs_lookback
    if len(ind) <= lb:
        return CheckResult(
            name="relative_strength",
            group=group,
            passed=None,
            detail=f"Need > {lb} bars for relative strength",
        )
    s_now, s_prev = ind["close"].iloc[-1], ind["close"].iloc[-1 - lb]
    b_now, b_prev = ind["bench_close"].iloc[-1], ind["bench_close"].iloc[-1 - lb]
    if not all(_isfinite(x) and x > 0 for x in (s_now, s_prev, b_now, b_prev)):
        return CheckResult(name="relative_strength", group=group, passed=None, detail="Benchmark return unavailable")
    stock_ret = (s_now / s_prev) - 1.0
    bench_ret = (b_now / b_prev) - 1.0
    excess = stock_ret - bench_ret
    ok = bool(stock_ret > bench_ret)
    detail = (
        f"{lb}-bar return {stock_ret * 100:+.1f}% vs {cfg.benchmark} {bench_ret * 100:+.1f}% "
        f"(excess {excess * 100:+.1f}%)"
    )
    return CheckResult(
        name="relative_strength",
        group=group,
        passed=ok,
        detail=detail,
        values={"stock_ret_pct": stock_ret * 100.0, "bench_ret_pct": bench_ret * 100.0, "excess_pct": excess * 100.0},
    )


def check_rsi_zone(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    r = ind["rsi"].iloc[-1]
    if not _isfinite(r):
        return CheckResult(name="rsi_zone", group="context", passed=None, detail="RSI unavailable")
    ok = bool(cfg.rsi_low <= r <= cfg.rsi_high)
    detail = f"RSI({cfg.rsi_period}) = {r:.1f} ({'within' if ok else 'outside'} {cfg.rsi_low:.0f}–{cfg.rsi_high:.0f})"
    return CheckResult(
        name="rsi_zone",
        group="context",
        passed=ok,
        detail=detail,
        values={"rsi": r, "low": cfg.rsi_low, "high": cfg.rsi_high},
    )


def _detect_bullish_candle_fallback(ind: pd.DataFrame) -> list[str]:
    """Pure-pandas fallback for bullish candlestick detection: engulfing, hammer, piercing."""
    if len(ind) < 2:
        return []
    found: list[str] = []
    cur = ind.iloc[-1]
    prev = ind.iloc[-2]
    o, h, l, c = float(cur["open"]), float(cur["high"]), float(cur["low"]), float(cur["close"])
    po, pc = float(prev["open"]), float(prev["close"])
    rng = h - l
    body = abs(c - o)

    # Bullish engulfing
    if pc < po and c > o and o <= pc and c >= po and body > abs(pc - po):
        found.append("engulfing")

    # Hammer: small body near top, long lower shadow >= 2 * body
    if rng > 0 and body > 0:
        lower_shadow = min(o, c) - l
        upper_shadow = h - max(o, c)
        if lower_shadow >= 2.0 * body and upper_shadow <= body * 0.5:
            found.append("hammer")

    # Piercing line
    if pc < po and c > o:
        mid = (po + pc) / 2.0
        if o < pc and c > mid and c < po:
            found.append("piercing")

    return found


def check_bullish_candle(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    patterns: list[str] = []
    source = "fallback"
    try:
        import talib  # type: ignore

        o = ind["open"].to_numpy(dtype=float)
        h = ind["high"].to_numpy(dtype=float)
        l = ind["low"].to_numpy(dtype=float)
        c = ind["close"].to_numpy(dtype=float)
        source = "talib"
        for fn_name, label, positive_only in TALIB_BULLISH_PATTERNS:
            fn = getattr(talib, fn_name, None)
            if fn is None:
                continue
            res = fn(o, h, l, c)
            val = int(res[-1]) if len(res) else 0
            if (positive_only and val > 0) or (not positive_only and val > 0):
                patterns.append(label)
    except Exception:
        patterns = _detect_bullish_candle_fallback(ind)

    ok = bool(len(patterns) > 0)
    detail = (
        f"Bullish candle pattern(s): {', '.join(patterns)} ({source})"
        if ok
        else f"No bullish candle pattern ({source})"
    )
    return CheckResult(
        name="bullish_candle",
        group="context",
        passed=ok,
        detail=detail,
        values={"patterns": patterns, "engine": source},
    )


def check_atr(ind: pd.DataFrame, cfg: Config) -> CheckResult:
    a = ind["atr"].iloc[-1]
    c = ind["close"].iloc[-1]
    if not (_isfinite(a) and _isfinite(c) and c > 0):
        return CheckResult(name="atr", group="risk", passed=None, detail="ATR unavailable")
    pct = (a / c) * 100.0
    return CheckResult(
        name="atr",
        group="risk",
        passed=True,
        detail=f"ATR({cfg.atr_period}) = {a:.2f} ({pct:.2f}% of price)",
        values={"atr": a, "atr_pct": pct},
    )


TRIGGER_CHECKS = {
    "breakout": check_breakout,
    "macd_bull_cross": check_macd_bull_cross,
    "squeeze_release": check_squeeze_release,
}


def run_all_checks(ind: pd.DataFrame, cfg: Config) -> list[CheckResult]:
    """Run all configured checks on the final bar of `ind`."""
    results: list[CheckResult] = [
        check_ma_stack(ind, cfg),
        check_long_ma_rising(ind, cfg),
        check_near_52w_high(ind, cfg),
    ]
    if cfg.market_filter:
        results.append(check_market_regime(ind, cfg))

    for trig in cfg.enabled_triggers:
        fn = TRIGGER_CHECKS.get(trig)
        if fn is not None:
            results.append(fn(ind, cfg))

    results.extend(
        [
            check_volume_surge(ind, cfg),
            check_obv_new_high(ind, cfg),
            check_relative_strength(ind, cfg),
            check_rsi_zone(ind, cfg),
            check_bullish_candle(ind, cfg),
            check_atr(ind, cfg),
        ]
    )
    return results
