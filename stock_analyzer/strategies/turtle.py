"""Turtle System 1 strategy: 20-bar Donchian breakout entry, 10-bar Donchian exit, 2 ATR stop."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from ..checks import CheckResult, _clean_scalar, _isfinite
from ..signals import compute_exit_signals
from .base import PositionView, Strategy, confidence, plan, score


class TurtleStrategy(Strategy):
    key = "turtle"
    name = "Turtle (System 1)"
    description = "Buy on close above prior 20-bar high; exit on close below prior 10-bar low; 2 ATR initial stop, no trailing."
    exit_reasons = ("initial_stop", "donchian_exit")
    stop_atr_mult: float = 2.0
    trail_atr_mult: Optional[float] = None

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        ind = super().indicators(df)
        ind["dc_entry_high"] = ind["high"].shift(1).rolling(20, min_periods=20).max()
        ind["dc_exit_low"] = ind["low"].shift(1).rolling(10, min_periods=10).min()
        return ind

    def evaluate(self, ind: pd.DataFrame, symbol: str = "") -> dict[str, Any]:
        if "dc_entry_high" not in ind.columns or "dc_exit_low" not in ind.columns:
            ind = self.indicators(ind)

        row = ind.iloc[-1]
        c = float(row["close"])
        dc_hi = row["dc_entry_high"]
        dc_lo = row["dc_exit_low"]
        atr_val = row.get("atr", float("nan"))

        entry_passed: Optional[bool] = None
        if _isfinite(dc_hi):
            entry_passed = bool(c > float(dc_hi))
        entry_check = CheckResult(
            name="donchian_20_high",
            group="trigger",
            passed=entry_passed,
            detail=(
                f"Close {c:.2f} {'>' if entry_passed else '<='} 20-bar high {float(dc_hi):.2f}"
                if _isfinite(dc_hi)
                else "Need 21 bars for 20-bar Donchian high"
            ),
            values={"close": c, "dc_entry_high": dc_hi},
        )

        exit_below: Optional[bool] = None
        if _isfinite(dc_lo):
            exit_below = bool(c < float(dc_lo))
        exit_check = CheckResult(
            name="donchian_10_low",
            group="context",
            passed=None if exit_below is None else (not exit_below),
            detail=(
                f"Close {c:.2f} {'<' if exit_below else '>='} 10-bar low {float(dc_lo):.2f}"
                if _isfinite(dc_lo)
                else "Need 11 bars for 10-bar Donchian low"
            ),
            values={"close": c, "dc_exit_low": dc_lo},
        )

        atr_check = CheckResult(
            name="atr",
            group="risk",
            passed=True if _isfinite(atr_val) else None,
            detail=(
                f"ATR({self.cfg.atr_period}) = {float(atr_val):.2f} ({float(atr_val)/c*100:.2f}%)"
                if _isfinite(atr_val) and c > 0
                else "ATR unavailable"
            ),
            values={"atr": atr_val},
        )

        checks = [entry_check, exit_check, atr_check]
        sc = score(checks)
        conf = confidence(sc, self.cfg)

        if entry_passed is True:
            signal = "BUY"
            reason = f"Close {c:.2f} broke above prior 20-bar high {float(dc_hi):.2f}."
        elif exit_below is True:
            signal = "SELL"
            reason = f"Close {c:.2f} fell below prior 10-bar low {float(dc_lo):.2f}."
        else:
            signal = "WAIT"
            reason = "Price is inside the 10/20-bar Donchian channel."

        tp = None
        if signal == "BUY":
            a = float(atr_val) if _isfinite(atr_val) else max(c * 0.02, 0.01)
            stop = max(0.01, c - 2.0 * a)
            tp = plan(
                ind,
                stop=stop,
                exit_rule="Exit on close below prior 10-bar low (donchian_exit); 2 ATR initial stop, no trailing.",
                target_r=2.0,
            )

        exit_signals = compute_exit_signals(ind, self.cfg)
        exit_signals.insert(
            0,
            {
                "name": "donchian_exit",
                "active": bool(exit_below is True),
                "detail": exit_check.detail,
            },
        )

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
                    "donchian_breakout": bool(entry_passed is True),
                    "above_10d_low": bool(exit_below is False),
                },
                "checks": [ch.to_dict() for ch in checks],
                "exit_signals": exit_signals,
                "trade_plan": tp,
                "notes": [],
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
        dc_lo = row.get("dc_exit_low", float("nan"))
        if _isfinite(dc_lo) and float(row["close"]) < float(dc_lo):
            return None, "donchian_exit"
        return None, None
