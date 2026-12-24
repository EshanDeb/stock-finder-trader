"""Golden Cross baseline strategy per §8."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from ..checks import CheckResult, _clean_scalar, _isfinite
from ..signals import compute_exit_signals
from .base import PositionView, Strategy, confidence, plan, safety_stop, score


class GoldenCrossStrategy(Strategy):
    key = "golden_cross"
    name = "Golden Cross (Baseline)"
    description = "Always-in trend baseline: BUY whenever SMA50 > SMA200, SELL/exit on death cross (SMA50 < SMA200); 3 ATR safety stop."
    exit_reasons = ("initial_stop", "death_cross")

    def evaluate(self, ind: pd.DataFrame, symbol: str = "") -> dict[str, Any]:
        row = ind.iloc[-1]
        c = float(row["close"])
        s50 = row["sma_mid"]
        s200 = row["sma_long"]
        atr_val = row.get("atr", float("nan"))

        bull: Optional[bool] = None
        if _isfinite(s50) and _isfinite(s200):
            bull = bool(float(s50) > float(s200))

        checks = [
            CheckResult(
                name="golden_cross_state",
                group="regime",
                passed=bull,
                detail=(
                    f"SMA{self.cfg.mid_ma} {float(s50):.2f} {'>' if bull else '<='} SMA{self.cfg.long_ma} {float(s200):.2f}"
                    if bull is not None
                    else f"Need {self.cfg.long_ma} bars for SMA{self.cfg.mid_ma}/SMA{self.cfg.long_ma}"
                ),
                values={"sma_mid": s50, "sma_long": s200},
            ),
            CheckResult(
                name="atr",
                group="risk",
                passed=True if _isfinite(atr_val) else None,
                detail=(
                    f"ATR({self.cfg.atr_period}) = {float(atr_val):.2f}"
                    if _isfinite(atr_val)
                    else "ATR unavailable"
                ),
                values={"atr": atr_val},
            ),
        ]

        sc = score(checks)
        conf = confidence(sc, self.cfg)

        if bull is True:
            signal = "BUY"
            reason = f"Golden cross active: SMA{self.cfg.mid_ma} ({float(s50):.2f}) > SMA{self.cfg.long_ma} ({float(s200):.2f})."
        elif bull is False:
            signal = "SELL"
            reason = f"Death cross active: SMA{self.cfg.mid_ma} ({float(s50):.2f}) <= SMA{self.cfg.long_ma} ({float(s200):.2f})."
        else:
            signal = "WAIT"
            reason = f"Need at least {self.cfg.long_ma} bars to compute SMA{self.cfg.long_ma}."

        tp = None
        if signal == "BUY":
            stop = safety_stop(ind, mult=3.0)
            tp = plan(
                ind,
                stop=stop,
                exit_rule="Exit on death cross (SMA50 < SMA200); 3 ATR safety stop.",
                target_r=2.0,
            )

        exit_signals = compute_exit_signals(ind, self.cfg)
        exit_signals.insert(
            0,
            {
                "name": "death_cross",
                "active": bool(bull is False),
                "detail": checks[0].detail,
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
                "layers": {"golden_cross": bool(bull is True)},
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
        s50, s200 = row.get("sma_mid", float("nan")), row.get("sma_long", float("nan"))
        if _isfinite(s50) and _isfinite(s200) and float(s50) < float(s200):
            return None, "death_cross"
        return None, None
