"""Default trend breakout strategy wrapping §7 evaluate() and Chandelier management."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from ..checks import _isfinite
from ..signals import evaluate as evaluate_trend_breakout
from .base import PositionView, Strategy


class TrendBreakoutStrategy(Strategy):
    key = "trend_breakout"
    name = "Trend Breakout"
    description = "200-day uptrend regime + 20-bar breakout or MACD bull cross + 1.5x volume surge; Chandelier 4 ATR trail."
    exit_reasons = ("initial_stop", "trailing_stop", "time_stop", "sell_signal", "below_mid_ma")
    stop_atr_mult: float = 3.0
    trail_atr_mult: Optional[float] = 4.0

    def evaluate(self, ind: pd.DataFrame, symbol: str = "") -> dict[str, Any]:
        sig = evaluate_trend_breakout(ind, self.cfg, symbol=symbol)
        sig["strategy"] = {"key": self.key, "name": self.name}
        return sig

    def manage(
        self,
        ind: pd.DataFrame,
        pos: PositionView,
        sig: dict[str, Any],
    ) -> tuple[Optional[float], Optional[str]]:
        row = ind.iloc[-1]
        c = float(row["close"])
        new_stop: Optional[float] = None

        ch = row.get("chandelier", np.nan)
        if _isfinite(ch):
            ch_f = float(ch)
            if ch_f > pos.stop and ch_f < c:
                new_stop = ch_f

        # Optional config-gated exits
        if self.cfg.use_sell_signal and sig.get("signal") == "SELL":
            return new_stop, "sell_signal"

        if self.cfg.exit_below_mid_ma:
            sma_mid = row.get("sma_mid", np.nan)
            if _isfinite(sma_mid) and c < float(sma_mid):
                return new_stop, "below_mid_ma"

        if self.cfg.use_time_stop and pos.bars_held >= self.cfg.time_stop_bars:
            atr_val = float(row["atr"]) if _isfinite(row.get("atr", np.nan)) else 0.0
            if c < pos.avg_entry + atr_val:
                return new_stop, "time_stop"

        return new_stop, None
