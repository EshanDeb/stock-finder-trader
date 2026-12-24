"""Connors RSI-2 mean-reversion strategy per §8."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from ..checks import CheckResult, _clean_scalar, _isfinite
from ..indicators import rsi, sma
from ..signals import compute_exit_signals
from .base import PositionView, Strategy, confidence, plan, safety_stop, score


class ConnorsRSI2Strategy(Strategy):
    key = "connors_rsi2"
    name = "Connors RSI-2"
    description = "Buy sharp pullbacks (Wilder RSI(2) < 10) while above SMA200; exit when close > SMA5; 3 ATR safety stop."
    exit_reasons = ("initial_stop", "above_sma5")

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        ind = super().indicators(df)
        ind["rsi2"] = rsi(ind["close"], 2)
        ind["sma_exit"] = sma(ind["close"], 5)
        return ind

    def evaluate(self, ind: pd.DataFrame, symbol: str = "") -> dict[str, Any]:
        if "rsi2" not in ind.columns or "sma_exit" not in ind.columns:
            ind = self.indicators(ind)

        row = ind.iloc[-1]
        c = float(row["close"])
        s200 = row["sma_long"]
        r2 = row["rsi2"]
        s5 = row["sma_exit"]
        atr_val = row.get("atr", float("nan"))

        regime_ok: Optional[bool] = bool(c > float(s200)) if _isfinite(s200) else None
        oversold_ok: Optional[bool] = bool(float(r2) < 10.0) if _isfinite(r2) else None
        above_s5: Optional[bool] = bool(c > float(s5)) if _isfinite(s5) else None

        checks = [
            CheckResult(
                name="above_sma200",
                group="regime",
                passed=regime_ok,
                detail=(
                    f"Close {c:.2f} {'>' if regime_ok else '<='} SMA{self.cfg.long_ma} {float(s200):.2f}"
                    if _isfinite(s200)
                    else f"Need {self.cfg.long_ma} bars for SMA{self.cfg.long_ma}"
                ),
                values={"close": c, "sma_long": s200},
            ),
            CheckResult(
                name="rsi2_oversold",
                group="trigger",
                passed=oversold_ok,
                detail=(
                    f"RSI(2) = {float(r2):.1f} ({'< 10 oversold' if oversold_ok else '>= 10'})"
                    if _isfinite(r2)
                    else "RSI(2) unavailable"
                ),
                values={"rsi2": r2},
            ),
            CheckResult(
                name="below_sma5",
                group="context",
                passed=None if above_s5 is None else (not above_s5),
                detail=(
                    f"Close {c:.2f} {'>' if above_s5 else '<='} SMA5 {float(s5):.2f}"
                    if _isfinite(s5)
                    else "SMA5 unavailable"
                ),
                values={"close": c, "sma_exit": s5},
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

        if regime_ok is True and oversold_ok is True:
            signal = "BUY"
            reason = f"Uptrend pullback: close above SMA{self.cfg.long_ma} with RSI(2)={float(r2):.1f} < 10."
        elif above_s5 is True:
            signal = "SELL"
            reason = f"Mean-reversion exit: close {c:.2f} > SMA5 {float(s5):.2f}."
        else:
            signal = "WAIT"
            missing = []
            if regime_ok is not True:
                missing.append("above_sma200")
            if oversold_ok is not True:
                missing.append("rsi2 < 10")
            reason = f"Waiting for Connors RSI-2 setup ({', '.join(missing)})."

        tp = None
        if signal == "BUY":
            stop = safety_stop(ind, mult=3.0)
            tp = plan(
                ind,
                stop=stop,
                exit_rule="Exit on close above SMA5 (above_sma5); 3 ATR safety stop.",
                target_r=1.0,
            )

        exit_signals = compute_exit_signals(ind, self.cfg)
        exit_signals.insert(
            0,
            {
                "name": "above_sma5",
                "active": bool(above_s5 is True),
                "detail": (
                    f"Close {c:.2f} {'>' if above_s5 else '<='} SMA5 {float(s5):.2f}"
                    if _isfinite(s5)
                    else "SMA5 unavailable"
                ),
            },
        )

        notes = [
            "Backtest/replay fills occur at next bar's open (more conservative than Connors' original close fills)."
        ]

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
                    "regime": bool(regime_ok is True),
                    "rsi2_oversold": bool(oversold_ok is True),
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
        s5 = row.get("sma_exit", float("nan"))
        if _isfinite(s5) and float(row["close"]) > float(s5):
            return None, "above_sma5"
        return None, None
