"""Weekly Fractals 2 (Bill Williams) pullback strategy — strictly causal."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from ..checks import CheckResult, _clean_scalar, _isfinite
from ..indicators import atr, weekly_fractals
from ..signals import compute_exit_signals
from .base import PositionView, Strategy, confidence, plan, safety_stop, score


class WeeklyFractalsStrategy(Strategy):
    key = "weekly_fractals"
    name = "Weekly Fractals 2 (Support Dip)"
    description = (
        "Strictly causal Bill Williams weekly Fractals 2 (confirmed after 2 completed weeks): "
        "BUY pullbacks to confirmed weekly fractal low above SMA200 with >=8% room to prior weekly fractal high; "
        "SELL on prior weekly fractal high (use 50% sell in Replay to let winners run!), 3 ATR stop, 6 ATR trail."
    )
    exit_reasons = ("initial_stop", "trailing_stop", "fractal_high")
    stop_atr_mult: float = 3.0
    trail_atr_mult: Optional[float] = 6.0

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        ind = super().indicators(df)
        w_fl, w_fh = weekly_fractals(ind, width=2)
        ind["w_frac_low"] = w_fl
        ind["w_frac_high"] = w_fh
        ind["atr_20"] = atr(ind, 20)
        ind["wf_trail"] = (
            ind["high"].rolling(22, min_periods=22).max() - 6.0 * ind["atr_20"]
        )
        return ind

    def evaluate(self, ind: pd.DataFrame, symbol: str = "") -> dict[str, Any]:
        if "w_frac_low" not in ind.columns or "w_frac_high" not in ind.columns:
            ind = self.indicators(ind)

        row = ind.iloc[-1]
        c = float(row["close"])
        lo = float(row["low"])
        hi = float(row["high"])
        s200 = row.get("sma_long", float("nan"))
        fl = row.get("w_frac_low", float("nan"))
        fh = row.get("w_frac_high", float("nan"))
        atr_val = row.get("atr_20", row.get("atr", float("nan")))

        trend_ok: Optional[bool] = bool(c > float(s200)) if _isfinite(s200) else None
        near_fl: Optional[bool] = (
            bool((lo <= 1.02 * float(fl)) and (c >= 0.97 * float(fl))) if _isfinite(fl) else None
        )
        has_room: Optional[bool] = bool(float(fh) > 1.08 * c) if _isfinite(fh) else None
        hit_fh: Optional[bool] = bool(hi >= float(fh)) if _isfinite(fh) else None

        checks = [
            CheckResult(
                name="trend_above_sma200",
                group="regime",
                passed=trend_ok,
                detail=(
                    f"Close {c:.2f} {'>' if trend_ok else '<='} SMA{self.cfg.long_ma} {float(s200):.2f}"
                    if _isfinite(s200)
                    else f"Need {self.cfg.long_ma} bars for SMA{self.cfg.long_ma}"
                ),
                values={"close": c, "sma_long": s200},
            ),
            CheckResult(
                name="near_weekly_fractal_low",
                group="trigger",
                passed=near_fl,
                detail=(
                    f"Low {lo:.2f} / Close {c:.2f} vs W-Frac Low {float(fl):.2f} (zone -3%/+2%)"
                    if _isfinite(fl)
                    else "Waiting for confirmed weekly fractal low (2 completed weeks)"
                ),
                values={"low": lo, "close": c, "w_frac_low": fl},
            ),
            CheckResult(
                name="room_to_weekly_fractal_high",
                group="context",
                passed=has_room,
                detail=(
                    f"W-Frac High {float(fh):.2f} vs Close {c:.2f} ({(float(fh)/c - 1)*100:+.1f}%)"
                    if _isfinite(fh)
                    else "Waiting for confirmed weekly fractal high"
                ),
                values={"w_frac_high": fh, "close": c},
            ),
            CheckResult(
                name="atr_20",
                group="risk",
                passed=True if _isfinite(atr_val) else None,
                detail=f"ATR(20) = {float(atr_val):.2f}" if _isfinite(atr_val) else "ATR unavailable",
                values={"atr_20": atr_val},
            ),
        ]

        sc = score(checks)
        conf = confidence(sc, self.cfg)

        if trend_ok is True and near_fl is True and has_room is True:
            signal = "BUY"
            reason = (
                f"Pullback to confirmed weekly fractal low {float(fl):.2f} above SMA{self.cfg.long_ma}; "
                f"next resistance W-Frac High {float(fh):.2f}."
            )
        elif hit_fh is True:
            signal = "SELL"
            reason = f"Reached prior confirmed weekly fractal high {float(fh):.2f}."
        else:
            signal = "WAIT"
            if _isfinite(fl) and _isfinite(fh):
                reason = (
                    f"Waiting for pullback near W-Frac Low {float(fl):.2f} "
                    f"(W-Frac High {float(fh):.2f})."
                )
            else:
                reason = "Need more weekly history to confirm Fractals 2 levels."

        tp = None
        if signal == "BUY":
            stop = safety_stop(ind, mult=3.0)
            tp = plan(
                ind,
                stop=stop,
                exit_rule=(
                    f"Take partial/full exit at W-Frac High ({float(fh):.2f}); "
                    "3 ATR initial stop, 6 ATR Chandelier trail."
                ),
                target_r=2.0,
            )
            if _isfinite(fh) and float(fh) > c:
                tp["target"] = round(float(fh), 2)
                tp["target_basis"] = "weekly_fractal_high"

        exit_signals = compute_exit_signals(ind, self.cfg)
        exit_signals.insert(
            0,
            {
                "name": "fractal_high",
                "active": bool(hit_fh is True),
                "detail": (
                    f"High {hi:.2f} >= W-Frac High {float(fh):.2f}"
                    if _isfinite(fh)
                    else "W-Frac High unavailable"
                ),
            },
        )

        notes = []
        if _isfinite(fl):
            notes.append(f"Confirmed Weekly Fractal Low (dip zone): ₹{float(fl):.2f}")
        if _isfinite(fh):
            notes.append(f"Confirmed Weekly Fractal High (resistance): ₹{float(fh):.2f}")

        last_idx = ind.index[-1]
        as_of = last_idx.date().isoformat() if isinstance(last_idx, pd.Timestamp) else str(last_idx)

        return _clean_scalar(
            {
                "symbol": symbol,
                "strategy": {"key": self.key, "name": self.name},
                "as_of": as_of,
                "bars": int(len(ind)),
                "close": c,
                "signal": signal,
                "reason": reason,
                "confidence": conf,
                "confluence_score": sc,
                "layers": {
                    "trend": bool(trend_ok is True),
                    "fractal_low": bool(near_fl is True),
                    "upside_room": bool(has_room is True),
                },
                "checks": [ch.to_dict() for ch in checks],
                "exit_signals": exit_signals,
                "trade_plan": tp,
                "notes": notes,
                "config": self.cfg.to_dict(),
            }
        )

    def manage(
        self,
        ind: pd.DataFrame,
        pos: PositionView,
        sig: dict[str, Any],
    ) -> tuple[Optional[float], Optional[str]]:
        row = ind.iloc[-1]
        hi = float(row["high"])
        fh = row.get("w_frac_high", np.nan)
        trail = row.get("wf_trail", np.nan)

        new_stop: Optional[float] = None
        if _isfinite(trail) and float(trail) > pos.stop:
            new_stop = float(trail)

        if _isfinite(fh) and hi >= float(fh):
            return new_stop, "fractal_high"

        return new_stop, None
