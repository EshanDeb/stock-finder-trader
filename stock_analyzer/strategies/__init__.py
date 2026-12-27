"""Strategy registry per §8 (built-in + saved custom strategies)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Type

from ..config import Config
from .base import PositionView, Strategy
from .connors_rsi2 import ConnorsRSI2Strategy
from .custom import (
    CUSTOM_DIR,
    CustomStrategy,
    CustomStrategySpec,
    delete_custom_strategy,
    get_custom_spec,
    load_custom_strategies,
    save_custom_strategy,
)
from .golden_cross import GoldenCrossStrategy
from .trend_breakout import TrendBreakoutStrategy
from .turtle import TurtleStrategy
from .weekly_fractals import WeeklyFractalsStrategy

DEFAULT_STRATEGY = "trend_breakout"

STRATEGIES: dict[str, Type[Strategy]] = {
    TrendBreakoutStrategy.key: TrendBreakoutStrategy,
    TurtleStrategy.key: TurtleStrategy,
    ConnorsRSI2Strategy.key: ConnorsRSI2Strategy,
    GoldenCrossStrategy.key: GoldenCrossStrategy,
    WeeklyFractalsStrategy.key: WeeklyFractalsStrategy,
}


def all_strategy_keys(custom_dir: Path | None = None) -> list[str]:
    customs = load_custom_strategies(custom_dir or CUSTOM_DIR)
    return list(STRATEGIES.keys()) + list(customs.keys())


def get_strategy(
    key: str | None = None,
    cfg: Config | None = None,
    custom_dir: Path | None = None,
) -> Strategy:
    k = key or DEFAULT_STRATEGY
    cls = STRATEGIES.get(k)
    if cls is not None:
        return cls(cfg=cfg)
    spec = get_custom_spec(k, custom_dir=custom_dir or CUSTOM_DIR)
    if spec is not None:
        return CustomStrategy(spec=spec, cfg=cfg)
    valid = ", ".join(all_strategy_keys(custom_dir))
    raise ValueError(f"Unknown strategy '{k}'. Valid strategies: {valid}")


def list_strategies(custom_dir: Path | None = None) -> list[dict[str, Any]]:
    out = []
    for k, cls in STRATEGIES.items():
        out.append(
            {
                "key": cls.key,
                "name": cls.name,
                "description": cls.description,
                "exit_reasons": list(cls.exit_reasons),
                "stop_atr_mult": cls.stop_atr_mult,
                "trail_atr_mult": cls.trail_atr_mult,
                "default": k == DEFAULT_STRATEGY,
                "custom": False,
            }
        )
    customs = load_custom_strategies(custom_dir or CUSTOM_DIR)
    for k, spec in customs.items():
        inst = CustomStrategy(spec)
        out.append(
            {
                "key": inst.key,
                "name": inst.name,
                "description": inst.description,
                "exit_reasons": list(inst.exit_reasons),
                "stop_atr_mult": inst.stop_atr_mult,
                "trail_atr_mult": inst.trail_atr_mult,
                "default": False,
                "custom": True,
                "hypothesis": spec.hypothesis,
            }
        )
    return out


__all__ = [
    "CUSTOM_DIR",
    "CustomStrategy",
    "CustomStrategySpec",
    "DEFAULT_STRATEGY",
    "PositionView",
    "STRATEGIES",
    "Strategy",
    "all_strategy_keys",
    "delete_custom_strategy",
    "get_custom_spec",
    "get_strategy",
    "list_strategies",
    "load_custom_strategies",
    "save_custom_strategy",
]
