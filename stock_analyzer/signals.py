"""Signal evaluation, exit warnings, trade plan construction, and terminal formatting."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from .checks import GROUP_WEIGHTS, CheckResult, _clean_scalar, _isfinite, run_all_checks
from .config import Config


def compute_exit_signals(ind: pd.DataFrame, cfg: Config) -> list[dict[str, Any]]:
    """Compute the four standard exit warning conditions (always reported)."""
    row = ind.iloc[-1]
    c = float(row["close"])
    exits: list[dict[str, Any]] = []

    # 1. close_below_ema_short
    ema_s = row.get("ema_short", np.nan)
    if _isfinite(ema_s):
        active = bool(c < float(ema_s))
        detail = f"Close {c:.2f} {'<' if active else '>='} EMA{cfg.short_ma} {float(ema_s):.2f}"
    else:
        active = False
        detail = f"EMA{cfg.short_ma} unavailable"
    exits.append({"name": "close_below_ema_short", "active": bool(active), "detail": detail})

    # 2. macd_bear_cross (hist < 0 now and crossed from >= 0 within 3 bars; always Python bool!)
    hist = ind["macd_hist"] if "macd_hist" in ind.columns else pd.Series(dtype=float)
    bear_cross = False
    if len(hist) >= cfg.macd_cross_within + 1 and _isfinite(hist.iloc[-1]):
        recent = hist.iloc[-(cfg.macd_cross_within + 1) :]
        crossed = False
        for i in range(1, len(recent)):
            pv, cv = recent.iloc[i - 1], recent.iloc[i]
            if _isfinite(pv) and _isfinite(cv) and pv >= 0 and cv < 0:
                crossed = True
                break
        bear_cross = bool(crossed and (float(hist.iloc[-1]) < 0.0))
        detail = (
            f"MACD histogram crossed below 0 within last {cfg.macd_cross_within} bars (now {float(hist.iloc[-1]):.3f})"
            if bear_cross
            else f"No fresh bearish MACD cross (hist {float(hist.iloc[-1]):.3f})"
        )
    else:
        detail = "MACD histogram unavailable"
    exits.append({"name": "macd_bear_cross", "active": bool(bear_cross), "detail": detail})

    # 3. chandelier_stop
    ch = row.get("chandelier", np.nan)
    if _isfinite(ch):
        active = bool(c < float(ch))
        detail = f"Close {c:.2f} {'<' if active else '>='} chandelier {float(ch):.2f}"
    else:
        active = False
        detail = "Chandelier stop unavailable"
    exits.append({"name": "chandelier_stop", "active": bool(active), "detail": detail})

    # 4. broke_pivot_low
    if "pivot_low" in ind.columns:
        pivs = ind.loc[ind["pivot_low"].astype(bool), "low"]
        if len(pivs) > 0:
            last_piv = float(pivs.iloc[-1])
            active = bool(c < last_piv)
            detail = f"Close {c:.2f} {'<' if active else '>='} last confirmed pivot low {last_piv:.2f}"
        else:
            active = False
            detail = "No confirmed pivot low yet"
    else:
        active = False
        detail = "Pivot lows unavailable"
    exits.append({"name": "broke_pivot_low", "active": bool(active), "detail": detail})

    return exits


def build_trade_plan(
    ind: pd.DataFrame,
    cfg: Config,
    checks: list[CheckResult],
) -> dict[str, Any]:
    """Build a BUY trade plan per §7."""
    row = ind.iloc[-1]
    entry = float(row["close"])
    high = float(row["high"])
    atr_val = float(row["atr"]) if _isfinite(row["atr"]) else max(entry * 0.02, 0.01)

    buy_stop_trigger = high * 1.002

    # Stop: min(10-bar swing low, entry - 2*ATR), floored at entry - 3*ATR
    swing_low = float(ind["low"].iloc[-cfg.swing_low_lookback :].min())
    atr_stop = entry - cfg.atr_stop_mult * atr_val
    raw_stop = min(swing_low, atr_stop)
    floor_stop = entry - cfg.max_stop_atr * atr_val

    if raw_stop < floor_stop:
        stop = floor_stop
        stop_basis = "atr_capped"
    elif swing_low <= atr_stop:
        stop = swing_low
        stop_basis = "swing_low"
    else:
        stop = atr_stop
        stop_basis = "atr_stop"

    # Ensure stop < entry
    if stop >= entry:
        stop = entry - max(atr_val, entry * 0.01)
        stop_basis = "atr_stop"

    risk_per_share = entry - stop

    # Breakout level when breakout check passed
    breakout_level: Optional[float] = None
    for ch in checks:
        if ch.name == "breakout" and ch.passed:
            lvl = ch.values.get("level")
            if _isfinite(lvl):
                breakout_level = float(lvl)

    # Target: nearest confirmed pivot_high > entry * 1.01 within resistance_lookback if >= min_reward_risk, else entry + 2.5R
    target: Optional[float] = None
    target_basis = f"{cfg.default_reward_risk}R_default"
    if "pivot_high" in ind.columns:
        recent = ind.iloc[-cfg.resistance_lookback :]
        piv_highs = recent.loc[recent["pivot_high"].astype(bool), "high"]
        candidates = sorted(float(v) for v in piv_highs if float(v) > entry * 1.01)
        for cand in candidates:
            rr = (cand - entry) / risk_per_share
            if rr >= cfg.min_reward_risk:
                target = cand
                target_basis = "pivot_resistance"
                break

    if target is None:
        target = entry + cfg.default_reward_risk * risk_per_share

    reward_risk = (target - entry) / risk_per_share
    distance = target - entry
    denom = max(cfg.progress_atr_per_bar * atr_val, 1e-6)
    expected_bars = int(max(cfg.min_expected_bars, min(cfg.max_expected_bars, round(distance / denom))))

    ch_val = row.get("chandelier", np.nan)
    ch_str = f"{float(ch_val):.2f}" if _isfinite(ch_val) else "NA"
    trailing_stop = (
        f"chandelier: {cfg.chandelier_lookback}-bar high minus "
        f"{cfg.chandelier_mult:g} ATR (currently {ch_str})"
    )
    time_stop = (
        f"Exit if no +1 ATR progress after {cfg.time_stop_bars} bars"
        if cfg.use_time_stop
        else f"Disabled (configured {cfg.time_stop_bars} bars)"
    )

    return _clean_scalar(
        {
            "entry": entry,
            "buy_stop_trigger": buy_stop_trigger,
            "stop": stop,
            "stop_basis": stop_basis,
            "risk_per_share": risk_per_share,
            "risk_pct": (risk_per_share / entry) * 100.0,
            "breakout_level": breakout_level,
            "target": target,
            "target_basis": target_basis,
            "reward_risk": reward_risk,
            "expected_bars": expected_bars,
            "time_stop": time_stop,
            "trailing_stop": trailing_stop,
            "exit_model": "swing" if cfg.use_target else "trend",
        }
    )


def evaluate(
    ind: pd.DataFrame,
    cfg: Config | None = None,
    symbol: str = "",
) -> dict[str, Any]:
    """Evaluate the default trend_breakout rules on `ind` and return a JSON-safe signal dict."""
    cfg = cfg or Config()
    if ind is None or ind.empty:
        raise ValueError("Indicator DataFrame is empty")

    checks = run_all_checks(ind, cfg)
    exit_signals = compute_exit_signals(ind, cfg)

    regime_checks = [c for c in checks if c.group == "regime"]
    trigger_checks = [c for c in checks if c.group == "trigger"]
    vol_check = next((c for c in checks if c.name == "volume_surge"), None)

    # NA counts as fail for regime
    regime_ok = bool(len(regime_checks) > 0 and all(c.passed is True for c in regime_checks))
    trigger_ok = bool(any(c.passed is True for c in trigger_checks))
    volume_ok = bool(vol_check is not None and vol_check.passed is True)

    # Confluence score: weighted share of non-NA, non-risk checks passed
    total_w = 0.0
    pass_w = 0.0
    for c in checks:
        w = GROUP_WEIGHTS.get(c.group, 0.0)
        if w <= 0.0 or c.passed is None:
            continue
        total_w += w
        if c.passed is True:
            pass_w += w
    confluence_score = float(pass_w / total_w) if total_w > 0 else 0.0

    if confluence_score >= cfg.high_confidence:
        confidence = "HIGH"
    elif confluence_score >= cfg.medium_confidence:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    active_exits = [e["name"] for e in exit_signals if e["active"]]

    if regime_ok and trigger_ok and volume_ok:
        signal = "BUY"
        passed_trigs = [c.name for c in trigger_checks if c.passed is True]
        reason = f"Regime aligned, trigger ({', '.join(passed_trigs)}) fired, and volume confirmed."
    elif cfg.use_sell_signal and len(active_exits) >= 2:
        signal = "SELL"
        reason = f"Sell signal triggered with {len(active_exits)} exit conditions active: {', '.join(active_exits)}."
    else:
        signal = "WAIT"
        missing: list[str] = []
        if not regime_ok:
            missing.append("regime")
        if not trigger_ok:
            missing.append("trigger")
        if not volume_ok:
            missing.append("volume")
        reason = f"Missing layer(s): {', '.join(missing)}."
        if active_exits:
            reason += f" Active exit warnings: {', '.join(active_exits)}."

    trade_plan = build_trade_plan(ind, cfg, checks) if signal == "BUY" else None

    notes: list[str] = []
    if len(ind) < cfg.min_bars_for_regime:
        notes.append(
            f"Only {len(ind)} bars available; need at least {cfg.min_bars_for_regime} bars "
            f"(SMA{cfg.long_ma} + {cfg.long_ma_slope_lookback}-bar slope) for full regime checks."
        )
    if len(ind) < cfg.high_52w_bars:
        notes.append(f"52-week high computed over {len(ind)} available bars (< {cfg.high_52w_bars}).")

    last_idx = ind.index[-1]
    as_of = last_idx.date().isoformat() if isinstance(last_idx, pd.Timestamp) else str(last_idx)

    return _clean_scalar(
        {
            "symbol": symbol,
            "strategy": {"key": "trend_breakout", "name": "Trend Breakout"},
            "as_of": as_of,
            "bars": int(len(ind)),
            "close": float(ind["close"].iloc[-1]),
            "signal": signal,
            "reason": reason,
            "confidence": confidence,
            "confluence_score": round(confluence_score, 4),
            "layers": {
                "regime": bool(regime_ok),
                "trigger": bool(trigger_ok),
                "volume": bool(volume_ok),
            },
            "checks": [c.to_dict() for c in checks],
            "exit_signals": exit_signals,
            "trade_plan": trade_plan,
            "notes": notes,
            "config": cfg.to_dict(),
        }
    )


def format_report(sig: dict[str, Any]) -> str:
    """Format a signal dict as a readable terminal table."""
    lines = [
        f"=== {sig.get('symbol', '')} | {sig.get('strategy', {}).get('name', '')} | {sig.get('as_of', '')} ===",
        f"Signal: {sig['signal']}  |  Close: {sig['close']:.2f}  |  Confidence: {sig['confidence']} ({sig['confluence_score']:.2f})",
        f"Reason: {sig['reason']}",
        "",
        f"{'Group':<14} {'Check':<20} {'Status':<6} Detail",
        "-" * 80,
    ]
    for ch in sig.get("checks", []):
        lines.append(f"{ch['group']:<14} {ch['name']:<20} {ch['status']:<6} {ch['detail']}")

    if sig.get("trade_plan"):
        tp = sig["trade_plan"]
        lines.extend(
            [
                "",
                "Trade Plan:",
                f"  Entry: {tp['entry']:.2f}  Stop: {tp['stop']:.2f} ({tp.get('stop_basis', '')})  Target: {tp['target']:.2f} (R:R {tp['reward_risk']:.2f})",
                f"  Trailing: {tp.get('trailing_stop', '')}",
            ]
        )

    active_exits = [e for e in sig.get("exit_signals", []) if e.get("active")]
    if active_exits:
        lines.append("")
        lines.append("Active Exit Warnings:")
        for e in active_exits:
            lines.append(f"  - {e['name']}: {e['detail']}")

    if sig.get("notes"):
        lines.append("")
        lines.append("Notes:")
        for n in sig["notes"]:
            lines.append(f"  * {n}")

    return "\n".join(lines)
