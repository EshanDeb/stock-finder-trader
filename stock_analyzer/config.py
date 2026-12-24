"""Configuration defaults for stock-analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Config:
    short_ma: int = 20
    mid_ma: int = 50
    long_ma: int = 200
    long_ma_slope_lookback: int = 20
    high_52w_bars: int = 252
    near_high_pct: float = 0.25

    # squeeze_release exists in checks.py but is disabled by default
    enabled_triggers: tuple[str, ...] = ("breakout", "macd_bull_cross")

    market_filter: bool = False
    market_ma: int = 200

    breakout_lookback: int = 20
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    macd_cross_within: int = 3

    bb_period: int = 20
    bb_std: float = 2.0
    squeeze_lookback: int = 126
    squeeze_release_within: int = 10

    volume_ma: int = 20
    volume_mult: float = 1.5
    obv_lookback: int = 60
    rs_lookback: int = 63
    benchmark: str = "^NSEI"
    rs_as_gate: bool = False

    rsi_period: int = 14
    rsi_low: float = 40.0
    rsi_high: float = 70.0

    atr_period: int = 14
    atr_stop_mult: float = 2.0
    max_stop_atr: float = 3.0
    swing_low_lookback: int = 10
    pivot_width: int = 5
    resistance_lookback: int = 252

    min_reward_risk: float = 2.0
    default_reward_risk: float = 2.5
    progress_atr_per_bar: float = 0.5
    min_expected_bars: int = 5
    max_expected_bars: int = 60

    time_stop_bars: int = 10
    chandelier_lookback: int = 22
    chandelier_mult: float = 4.0

    use_target: bool = False
    use_time_stop: bool = False
    use_sell_signal: bool = False
    exit_below_mid_ma: bool = False

    high_confidence: float = 0.75
    medium_confidence: float = 0.5

    @property
    def min_bars_for_regime(self) -> int:
        return self.long_ma + self.long_ma_slope_lookback

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["enabled_triggers"] = list(self.enabled_triggers)
        return d
