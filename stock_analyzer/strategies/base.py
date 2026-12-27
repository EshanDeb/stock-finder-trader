"""Strategy interface, PositionView, and shared helpers per §8."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..checks import GROUP_WEIGHTS, CheckResult, _clean_scalar, _isfinite
from ..config import Config
from ..indicators import add_indicators


@dataclass
class PositionView:
    avg_entry: float
    stop: float
    entry_idx: int
    bars_held: int
    lots: int = 1


def score(checks: list[CheckResult]) -> float:
    """Weighted share of non-NA, non-risk checks passed."""
    total_w = 0.0
    pass_w = 0.0
    for c in checks:
        w = GROUP_WEIGHTS.get(c.group, 1.0)
        if w <= 0.0 or c.passed is None:
            continue
        total_w += w
        if c.passed is True:
            pass_w += w
    return round(float(pass_w / total_w), 4) if total_w > 0 else 0.0


def confidence(confluence_score: float, cfg: Config) -> str:
    if confluence_score >= cfg.high_confidence:
        return "HIGH"
    if confluence_score >= cfg.medium_confidence:
        return "MEDIUM"
    return "LOW"


def safety_stop(ind: pd.DataFrame, mult: float = 3.0) -> float:
    row = ind.iloc[-1]
    c = float(row["close"])
    a = float(row["atr"]) if "atr" in ind.columns and _isfinite(row["atr"]) else max(c * 0.02, 0.01)
    return max(0.01, c - mult * a)


def plan(
    ind: pd.DataFrame,
    stop: float,
    exit_rule: str,
    target_r: float = 2.0,
) -> dict[str, Any]:
    """Build a strategy trade plan dict with exit_model='strategy' and exit_rule."""
    row = ind.iloc[-1]
    entry = float(row["close"])
    high = float(row["high"])
    if stop >= entry:
        stop = entry * 0.95
    risk = entry - stop
    target = entry + target_r * risk
    atr_val = float(row["atr"]) if "atr" in ind.columns and _isfinite(row["atr"]) else max(entry * 0.02, 0.01)
    expected_bars = int(max(5, min(60, round((target - entry) / max(0.5 * atr_val, 1e-6)))))

    return _clean_scalar(
        {
            "entry": entry,
            "buy_stop_trigger": high * 1.002,
            "stop": stop,
            "stop_basis": "safety_stop",
            "risk_per_share": risk,
            "risk_pct": (risk / entry) * 100.0,
            "breakout_level": None,
            "target": target,
            "target_basis": f"{target_r:g}R_reference",
            "reward_risk": target_r,
            "expected_bars": expected_bars,
            "time_stop": "Managed by strategy exit rule",
            "trailing_stop": exit_rule,
            "exit_model": "strategy",
            "exit_rule": exit_rule,
        }
    )


class Strategy:
    key: str = ""
    name: str = ""
    description: str = ""
    exit_reasons: tuple[str, ...] = ()
    stop_atr_mult: float = 3.0
    trail_atr_mult: Optional[float] = None

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        return add_indicators(df, self.cfg)

    def evaluate(self, ind: pd.DataFrame, symbol: str = "") -> dict[str, Any]:
        raise NotImplementedError

    def manage(
        self,
        ind: pd.DataFrame,
        pos: PositionView,
        sig: dict[str, Any],
    ) -> tuple[Optional[float], Optional[str]]:
        """Called after the close when holding a position. Returns (new_stop, exit_reason)."""
        return None, None
