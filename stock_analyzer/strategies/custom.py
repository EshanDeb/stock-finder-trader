"""Declarative, strictly causal custom strategy engine and atomic JSON store."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from ..checks import CheckResult, _clean_scalar, _isfinite
from ..config import Config
from ..data import ROOT_DIR
from ..indicators import add_indicators, atr, ema, rsi, sma, weekly_fractal_levels, weekly_fractals
from ..research.features import ALL_FEATURES, FEATURE_DESCRIPTIONS, compute_features
from ..signals import compute_exit_signals
from .base import PositionView, Strategy, confidence, plan, safety_stop, score

CUSTOM_DIR = ROOT_DIR / "data" / "custom_strategies"

BUILTIN_KEYS = frozenset({"trend_breakout", "turtle", "connors_rsi2", "golden_cross", "weekly_fractals"})

RuleOp = Literal["all", "any", "not", "flag", ">", ">=", "<", "<=", "==", "!=", "crosses_above", "crosses_below"]
Operand = Union[str, float, int, bool]

KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,48}$")

# Static columns available after add_indicators()
BASE_FIELD_DESCRIPTIONS: dict[str, str] = {
    "open": "Bar open price",
    "high": "Bar high price",
    "low": "Bar low price",
    "close": "Bar close price",
    "volume": "Bar volume",
    "sma_short": "Short SMA (default 20)",
    "sma_mid": "Mid SMA (default 50)",
    "sma_long": "Long SMA (default 200)",
    "ema_short": "Short EMA (default 20)",
    "rsi": "Wilder RSI (default 14)",
    "macd": "MACD line (12, 26)",
    "macd_signal": "MACD signal line (9)",
    "macd_hist": "MACD histogram",
    "atr": "Wilder ATR (default 14)",
    "bb_mid": "Bollinger middle band (20)",
    "bb_upper": "Bollinger upper band (20, 2sd)",
    "bb_lower": "Bollinger lower band (20, 2sd)",
    "bb_width": "Bollinger normalized width",
    "obv": "On-balance volume",
    "vol_sma": "Prior 20-bar average volume",
    "prior_high": "Prior 20-bar highest high (causal breakout level)",
    "high_52w": "Rolling 52-week high",
    "low_52w": "Rolling 52-week low",
    "chandelier": "Chandelier trailing stop level",
    "bench_close": "Benchmark (^NSEI) close price",
    "bench_sma": "Benchmark 200-day SMA",
    "w_frac_low": "Confirmed weekly Bill Williams Fractal 2 low (causal, 2-week confirmation lag)",
    "w_frac_high": "Confirmed weekly Bill Williams Fractal 2 high (causal, 2-week confirmation lag)",
    "w_frac_low_prev2": "2nd most recent confirmed weekly Fractal 2 low (causal, 2-week lag)",
    "w_frac_low_min2": "Lower of last 2 confirmed weekly Fractal 2 lows (causal, 2-week lag)",
    "w_sr_sup": "Multi-retest weekly support cluster (2+ confirmed fractal lows within ±4% in 52w, causal)",
    "w_sr_res": "Multi-retest weekly resistance cluster (2+ confirmed fractal highs within ±4% in 52w, causal)",
    "close_pos": "Close position within today's bar range: (close - low) / (high - low) in [0, 1] (>= 0.75 means upper 25%)",
    "atr_contracting_10d": "True when ATR(14) is strictly lower than its value 10 trading sessions ago (causal)",
    "day_of_month": "Calendar day of month (1-31)",
    "month": "Calendar month number (1-12)",
    "day_of_week": "Day of week (0=Monday .. 6=Sunday)",
    "is_first_of_month": "True on the first trading bar of each calendar month (causal)",
    "is_first_of_week": "True on the first trading bar of each ISO week (causal)",
    "is_first_of_quarter": "True on the first trading bar of each calendar quarter (causal)",
    "is_first_of_year": "True on the first trading bar of each calendar year (causal)",
}

# Parameterized causal indicator patterns (reusing stock_analyzer/indicators.py)
PARAM_PATTERNS: list[tuple[re.Pattern[str], str, int, int, str]] = [
    (re.compile(r"^sma_(\d+)$"), "sma", 2, 400, "Simple moving average over N bars (e.g. sma_100)"),
    (re.compile(r"^ema_(\d+)$"), "ema", 2, 400, "Exponential moving average over N bars (e.g. ema_21)"),
    (re.compile(r"^rsi_(\d+)$"), "rsi", 2, 100, "Wilder RSI over N bars (e.g. rsi_2, rsi_10)"),
    (re.compile(r"^atr_(\d+)$"), "atr", 2, 100, "Wilder ATR over N bars (e.g. atr_20)"),
    (re.compile(r"^atr_lag_(\d+)$"), "atr_lag", 1, 200, "ATR(14) shifted back N trading bars (e.g. atr_lag_10)"),
    (re.compile(r"^ret_(\d+)$"), "ret", 1, 400, "Trailing N-bar fractional return (e.g. ret_126)"),
    (re.compile(r"^high_(\d+)$"), "high", 2, 400, "Prior N-bar highest high, shifted 1 bar (e.g. high_50)"),
    (re.compile(r"^low_(\d+)$"), "low", 2, 400, "Prior N-bar lowest low, shifted 1 bar (e.g. low_10)"),
    (re.compile(r"^vol_sma_(\d+)$"), "vol_sma", 2, 200, "Prior N-bar avg volume, shifted 1 bar (e.g. vol_sma_50)"),
    (re.compile(r"^rs_(\d+)$"), "rs", 5, 400, "N-bar stock return minus benchmark N-bar return (e.g. rs_126)"),
]

KNOWN_STATIC_FIELDS = frozenset(BASE_FIELD_DESCRIPTIONS.keys()) | frozenset(FEATURE_DESCRIPTIONS.keys())


def field_catalog() -> dict[str, Any]:
    """Structured catalog of all causal fields allowed in custom strategies."""
    return {
        "base_indicators": BASE_FIELD_DESCRIPTIONS,
        "research_features": FEATURE_DESCRIPTIONS,
        "parameterized": [
            {"pattern": p.pattern, "kind": kind, "min": lo, "max": hi, "description": desc}
            for p, kind, lo, hi, desc in PARAM_PATTERNS
        ],
        "operators": ["all", "any", "not", "flag", ">", ">=", "<", "<=", "==", "!=", "crosses_above", "crosses_below"],
    }


def _match_param_field(name: str) -> Optional[tuple[str, int]]:
    for pat, kind, lo, hi, _ in PARAM_PATTERNS:
        m = pat.match(name)
        if m:
            n = int(m.group(1))
            if not (lo <= n <= hi):
                raise ValueError(f"Field '{name}' parameter {n} out of allowed range [{lo}, {hi}]")
            return kind, n
    return None


def is_valid_field(name: str) -> bool:
    if name in KNOWN_STATIC_FIELDS:
        return True
    try:
        return _match_param_field(name) is not None
    except ValueError:
        return False


class RuleNode(BaseModel):
    """Flat recursive boolean rule tree node (easy for both humans and LLMs)."""

    op: RuleOp
    left: Optional[Operand] = None
    right: Optional[Operand] = None
    right_mult: float = 1.0
    rules: list["RuleNode"] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_shape(self) -> "RuleNode":
        if self.op in ("all", "any"):
            if not self.rules:
                raise ValueError(f"'{self.op}' node requires non-empty 'rules' list")
        elif self.op == "not":
            if len(self.rules) != 1:
                raise ValueError("'not' node requires exactly 1 child in 'rules'")
        elif self.op == "flag":
            if not isinstance(self.left, str) or not self.left:
                raise ValueError("'flag' node requires a field name string in 'left'")
        else:
            if self.left is None or self.right is None:
                raise ValueError(f"Comparison '{self.op}' requires both 'left' and 'right'")
        return self


RuleNode.model_rebuild()


class CustomStrategySpec(BaseModel):
    """Validated declarative strategy specification persisted as JSON."""

    key: str
    name: str
    description: str = ""
    hypothesis: str = ""
    entry: RuleNode
    exit: Optional[RuleNode] = None
    trim: Optional[RuleNode] = None
    stop_atr_mult: float = Field(3.0, ge=0.0, le=10.0)
    trailing_chandelier_mult: Optional[float] = Field(None, ge=1.0, le=10.0)
    max_bars: Optional[int] = Field(None, ge=2, le=1000)
    source_prompt: str = ""
    research_expr: Optional[str] = None
    unsupported_requirements: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_key(self) -> "CustomStrategySpec":
        k = self.key.strip().lower()
        if not KEY_PATTERN.match(k):
            raise ValueError(
                f"Invalid strategy key '{self.key}'. Use lowercase letters, digits, underscores (start with letter, 2-49 chars)."
            )
        self.key = k
        if not self.name.strip():
            raise ValueError("Strategy name cannot be empty")
        self.name = self.name.strip()
        return self


def collect_fields(node: Optional[RuleNode]) -> list[str]:
    """Return unique field names referenced anywhere in a RuleNode tree."""
    if node is None:
        return []
    seen: list[str] = []

    def _walk(cur: RuleNode) -> None:
        if cur.op in ("all", "any", "not"):
            for child in cur.rules:
                _walk(child)
            return
        if isinstance(cur.left, str) and cur.left not in seen:
            seen.append(cur.left)
        if cur.op != "flag" and isinstance(cur.right, str) and cur.right not in seen:
            seen.append(cur.right)

    _walk(node)
    return seen


def validate_spec(spec: CustomStrategySpec, allow_builtin_collision: bool = False) -> list[str]:
    """Validate all field names, key collisions, and optional research_expr. Returns all referenced fields."""
    if not allow_builtin_collision and spec.key in BUILTIN_KEYS:
        raise ValueError(f"Strategy key '{spec.key}' collides with built-in strategy")

    fields: list[str] = []
    for node in (spec.entry, spec.exit, spec.trim):
        for f in collect_fields(node):
            if f not in fields:
                fields.append(f)

    unknown = []
    for f in fields:
        if f in KNOWN_STATIC_FIELDS:
            continue
        _match_param_field(f)  # raises ValueError if out of range
        if not is_valid_field(f):
            unknown.append(f)

    if unknown:
        raise ValueError(f"Unknown or unsupported indicator/feature field(s): {', '.join(unknown)}")

    if spec.research_expr:
        # Reject any obvious unsafe tokens in pandas query expressions
        bad = re.search(r"(__|import\s|eval\s*\(|exec\s*\(|open\s*\(|@)", spec.research_expr)
        if bad:
            raise ValueError(f"Disallowed token in research_expr: '{bad.group(0)}'")
        # Verify identifiers are valid research features or keywords
        allowed_words = set(ALL_FEATURES) | {"and", "or", "not", "True", "False", "in", "isna", "notna"}
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", spec.research_expr)
        invalid_tokens = sorted({t for t in tokens if t not in allowed_words})
        if invalid_tokens:
            raise ValueError(
                f"research_expr uses non-research field(s): {', '.join(invalid_tokens)}. Allowed: {', '.join(ALL_FEATURES)}"
            )

    return fields


def describe_rule(node: Optional[RuleNode]) -> str:
    """Render a RuleNode into readable English/expression notation."""
    if node is None:
        return "None"
    if node.op == "all":
        parts = [f"({describe_rule(r)})" if r.op in ("any",) else describe_rule(r) for r in node.rules]
        return " AND ".join(parts)
    if node.op == "any":
        return " OR ".join(describe_rule(r) for r in node.rules)
    if node.op == "not":
        return f"NOT ({describe_rule(node.rules[0])})"
    if node.op == "flag":
        return str(node.left)
    op_label = {
        "crosses_above": "crosses above",
        "crosses_below": "crosses below",
    }.get(node.op, node.op)
    rhs = f"{node.right_mult:g}*{node.right}" if node.right_mult != 1.0 else str(node.right)
    return f"{node.left} {op_label} {rhs}"


def _add_calendar_fields(ind: pd.DataFrame) -> None:
    """Attach strictly causal calendar columns derived only from current & previous bar dates."""
    if not isinstance(ind.index, pd.DatetimeIndex) or len(ind) == 0:
        idx = pd.to_datetime(ind.index)
    else:
        idx = ind.index

    dom = pd.Series(idx.day, index=ind.index, dtype=int)
    mon = pd.Series(idx.month, index=ind.index, dtype=int)
    yr = pd.Series(idx.year, index=ind.index, dtype=int)
    qtr = pd.Series(idx.quarter, index=ind.index, dtype=int)
    dow = pd.Series(idx.day_of_week, index=ind.index, dtype=int)
    iso = idx.isocalendar()
    iso_yr = pd.Series(iso.year.to_numpy(dtype=int), index=ind.index)
    iso_wk = pd.Series(iso.week.to_numpy(dtype=int), index=ind.index)

    ind["day_of_month"] = dom
    ind["month"] = mon
    ind["day_of_week"] = dow
    ind["is_first_of_month"] = ((yr != yr.shift(1)) | (mon != mon.shift(1))).fillna(True).astype(bool)
    ind["is_first_of_week"] = ((iso_yr != iso_yr.shift(1)) | (iso_wk != iso_wk.shift(1))).fillna(True).astype(bool)
    ind["is_first_of_quarter"] = ((yr != yr.shift(1)) | (qtr != qtr.shift(1))).fillna(True).astype(bool)
    ind["is_first_of_year"] = (yr != yr.shift(1)).fillna(True).astype(bool)


def _compute_param_series(ind: pd.DataFrame, field: str) -> pd.Series:
    parsed = _match_param_field(field)
    if parsed is None:
        raise ValueError(f"Unsupported parameterized field '{field}'")
    kind, n = parsed
    close = ind["close"]
    if kind == "sma":
        return sma(close, n)
    if kind == "ema":
        return ema(close, n)
    if kind == "rsi":
        return rsi(close, n)
    if kind == "atr":
        return atr(ind, n)
    if kind == "atr_lag":
        return (ind["atr"] if "atr" in ind.columns else atr(ind, 14)).shift(n)
    if kind == "ret":
        return close.pct_change(n)
    if kind == "high":
        return ind["high"].shift(1).rolling(n, min_periods=n).max()
    if kind == "low":
        return ind["low"].shift(1).rolling(n, min_periods=n).min()
    if kind == "vol_sma":
        return ind["volume"].shift(1).rolling(n, min_periods=n).mean()
    if kind == "rs":
        if "bench_close" in ind.columns and not ind["bench_close"].isna().all():
            return close.pct_change(n) - ind["bench_close"].pct_change(n)
        return pd.Series(np.nan, index=ind.index)
    raise ValueError(f"Unhandled parameterized field kind '{kind}'")


def _resolve_operand(ind: pd.DataFrame, operand: Operand) -> pd.Series | float | bool:
    if isinstance(operand, (bool, int, float)):
        return operand
    if operand in ind.columns:
        return ind[operand]
    return pd.Series(np.nan, index=ind.index)


def eval_rule_series(ind: pd.DataFrame, node: RuleNode) -> pd.Series:
    """Evaluate a RuleNode into a strictly causal boolean Series aligned with `ind.index`."""
    if node.op == "all":
        res = pd.Series(True, index=ind.index, dtype=bool)
        for child in node.rules:
            res = res & eval_rule_series(ind, child)
        return res
    if node.op == "any":
        res = pd.Series(False, index=ind.index, dtype=bool)
        for child in node.rules:
            res = res | eval_rule_series(ind, child)
        return res
    if node.op == "not":
        return ~eval_rule_series(ind, node.rules[0])
    if node.op == "flag":
        s = _resolve_operand(ind, str(node.left))
        if isinstance(s, pd.Series):
            return s.fillna(False).astype(bool)
        return pd.Series(bool(s), index=ind.index, dtype=bool)

    left = _resolve_operand(ind, node.left)  # type: ignore[arg-type]
    right = _resolve_operand(ind, node.right)  # type: ignore[arg-type]

    ls = left if isinstance(left, pd.Series) else pd.Series(left, index=ind.index)
    rs = right if isinstance(right, pd.Series) else pd.Series(right, index=ind.index)
    if node.right_mult != 1.0:
        rs = rs * node.right_mult

    if node.op == ">":
        return (ls > rs).fillna(False).astype(bool)
    if node.op == ">=":
        return (ls >= rs).fillna(False).astype(bool)
    if node.op == "<":
        return (ls < rs).fillna(False).astype(bool)
    if node.op == "<=":
        return (ls <= rs).fillna(False).astype(bool)
    if node.op == "==":
        return (ls == rs).fillna(False).astype(bool)
    if node.op == "!=":
        return (ls != rs).fillna(False).astype(bool)
    if node.op == "crosses_above":
        return ((ls.shift(1) <= rs.shift(1)) & (ls > rs)).fillna(False).astype(bool)
    if node.op == "crosses_below":
        return ((ls.shift(1) >= rs.shift(1)) & (ls < rs)).fillna(False).astype(bool)
    raise ValueError(f"Unsupported operator '{node.op}'")


def _leaf_checks(ind: pd.DataFrame, node: RuleNode, prefix: str = "entry") -> list[CheckResult]:
    """Flatten leaf conditions in a rule node into CheckResult items for the UI checklist."""
    leaves: list[RuleNode] = []

    def _walk(cur: RuleNode) -> None:
        if cur.op in ("all", "any", "not"):
            for c in cur.rules:
                _walk(c)
        else:
            leaves.append(cur)

    _walk(node)
    out: list[CheckResult] = []
    for i, leaf in enumerate(leaves, start=1):
        s = eval_rule_series(ind, leaf)
        last_pass = bool(s.iloc[-1]) if len(s) else False
        vals: dict[str, Any] = {}
        if isinstance(leaf.left, str) and leaf.left in ind.columns:
            lv = ind[leaf.left].iloc[-1]
            vals[leaf.left] = lv
            if leaf.op != "flag" and pd.isna(lv):
                last_pass_opt: Optional[bool] = None
            else:
                last_pass_opt = last_pass
        else:
            last_pass_opt = last_pass
        if leaf.op != "flag" and isinstance(leaf.right, str) and leaf.right in ind.columns:
            rv = ind[leaf.right].iloc[-1]
            vals[leaf.right] = rv
            if pd.isna(rv):
                last_pass_opt = None
        label = describe_rule(leaf)
        detail_parts = []
        for k, v in vals.items():
            if _isfinite(v):
                detail_parts.append(f"{k}={float(v):.4g}")
            elif isinstance(v, (bool, np.bool_)):
                detail_parts.append(f"{k}={bool(v)}")
        detail = f"{label}" + (f" ({', '.join(detail_parts)})" if detail_parts else "")
        out.append(
            CheckResult(
                name=label,
                group="trend" if prefix == "entry" else "risk",
                passed=last_pass_opt,
                detail=detail,
                values=vals,
            )
        )
    return out


class CustomStrategy(Strategy):
    """Runtime Strategy wrapper around a validated CustomStrategySpec."""

    def __init__(self, spec: CustomStrategySpec, cfg: Config | None = None) -> None:
        super().__init__(cfg=cfg)
        self.spec = spec
        self.key = spec.key
        self.name = spec.name
        self.description = spec.description or f"Custom rule: {describe_rule(spec.entry)}"
        reasons = ["initial_stop"]
        if spec.trailing_chandelier_mult is not None:
            reasons.append("trailing_stop")
        if spec.exit is not None:
            reasons.append("custom_exit")
        if spec.max_bars is not None:
            reasons.append("time_stop")
        self.exit_reasons = tuple(reasons)
        self.stop_atr_mult = float(spec.stop_atr_mult)
        self.trail_atr_mult = (
            float(spec.trailing_chandelier_mult)
            if spec.trailing_chandelier_mult is not None
            else None
        )
        self._fields = validate_spec(spec, allow_builtin_collision=False)

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        ind = add_indicators(df, self.cfg)
        w_fl, w_fh = weekly_fractals(ind, width=2)
        ind["w_frac_low"] = w_fl
        ind["w_frac_high"] = w_fh
        w_lvls = weekly_fractal_levels(ind, width=2, cluster_pct=0.04)
        for col in ("w_frac_low_prev2", "w_frac_low_min2", "w_sr_sup", "w_sr_res"):
            ind[col] = w_lvls[col]
        bar_range = (ind["high"] - ind["low"]).replace(0.0, np.nan)
        ind["close_pos"] = (ind["close"] - ind["low"]) / bar_range
        ind["atr_contracting_10d"] = (ind["atr"] < ind["atr"].shift(10)).fillna(False).astype(bool)
        _add_calendar_fields(ind)
        # Reuse causal research feature functions without overwriting base columns
        feat = compute_features(ind)
        for col in feat.columns:
            if col not in ind.columns:
                ind[col] = feat[col]
        # Compute any parameterized fields referenced by the rule spec
        for f in self._fields:
            if f not in ind.columns:
                ind[f] = _compute_param_series(ind, f)
        if self.spec.trailing_chandelier_mult is not None:
            ind["custom_chandelier"] = (
                ind["high"].rolling(self.cfg.chandelier_lookback, min_periods=self.cfg.chandelier_lookback).max()
                - self.spec.trailing_chandelier_mult * ind["atr"]
            )
        return ind

    def evaluate(self, ind: pd.DataFrame, symbol: str = "") -> dict[str, Any]:
        row = ind.iloc[-1]
        c = float(row["close"])
        entry_series = eval_rule_series(ind, self.spec.entry)
        entry_ok = bool(entry_series.iloc[-1]) if len(entry_series) else False

        exit_ok = False
        if self.spec.exit is not None:
            exit_series = eval_rule_series(ind, self.spec.exit)
            exit_ok = bool(exit_series.iloc[-1]) if len(exit_series) else False

        checks = _leaf_checks(ind, self.spec.entry, prefix="entry")
        atr_val = row.get("atr", float("nan"))
        checks.append(
            CheckResult(
                name="atr",
                group="risk",
                passed=True if _isfinite(atr_val) else None,
                detail=f"ATR({self.cfg.atr_period}) = {float(atr_val):.2f}" if _isfinite(atr_val) else "ATR unavailable",
                values={"atr": atr_val},
            )
        )

        sc = score(checks)
        conf = confidence(sc, self.cfg)

        if entry_ok and not exit_ok:
            signal = "BUY"
            reason = f"Entry rule matched: {describe_rule(self.spec.entry)}"
        elif exit_ok:
            signal = "SELL"
            reason = f"Exit rule matched: {describe_rule(self.spec.exit)}"
        else:
            signal = "WAIT"
            reason = f"Waiting for entry rule: {describe_rule(self.spec.entry)}"

        exit_rule_parts = (
            [f"{self.spec.stop_atr_mult:g} ATR safety stop"]
            if self.spec.stop_atr_mult > 0
            else ["Rule-managed exit (no ATR initial stop)"]
        )
        if self.spec.trailing_chandelier_mult is not None:
            exit_rule_parts.append(f"{self.spec.trailing_chandelier_mult:g} ATR Chandelier trail")
        if self.spec.exit is not None:
            exit_rule_parts.append(f"Exit when {describe_rule(self.spec.exit)}")
        if self.spec.max_bars is not None:
            exit_rule_parts.append(f"Time stop at {self.spec.max_bars} bars")
        exit_rule_text = "; ".join(exit_rule_parts) + "."

        tp = None
        if signal == "BUY":
            if self.spec.stop_atr_mult > 0:
                stop = safety_stop(ind, mult=self.spec.stop_atr_mult)
            else:
                fl_ref = row.get("w_frac_low", float("nan"))
                stop = float(fl_ref) if (_isfinite(fl_ref) and 0 < float(fl_ref) < c) else max(0.01, c * 0.90)
            tp = plan(ind, stop=stop, exit_rule=exit_rule_text, target_r=2.0)

        exit_signals = compute_exit_signals(ind, self.cfg)
        if self.spec.exit is not None:
            exit_signals.insert(
                0,
                {
                    "name": "custom_exit",
                    "active": exit_ok,
                    "detail": describe_rule(self.spec.exit),
                },
            )

        notes = []
        if self.spec.hypothesis:
            notes.append(f"Hypothesis: {self.spec.hypothesis}")
        if self.spec.trim is not None:
            notes.append(f"Trim note: {describe_rule(self.spec.trim)}")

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
                "layers": {"entry": entry_ok, "exit": exit_ok},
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
        new_stop: Optional[float] = None
        if self.spec.trailing_chandelier_mult is not None and "custom_chandelier" in ind.columns:
            ch = ind["custom_chandelier"].iloc[-1]
            if _isfinite(ch) and float(ch) > pos.stop:
                new_stop = float(ch)

        if self.spec.exit is not None:
            exit_s = eval_rule_series(ind, self.spec.exit)
            if len(exit_s) and bool(exit_s.iloc[-1]):
                return new_stop, "custom_exit"

        if self.spec.max_bars is not None and pos.bars_held >= self.spec.max_bars:
            return new_stop, "time_stop"

        return new_stop, None


# --- Atomic JSON persistence ---

def _spec_path(key: str, custom_dir: Path | None = None) -> Path:
    d = custom_dir or CUSTOM_DIR
    clean = Path(key).name
    return d / f"{clean}.json"


def save_custom_strategy(spec: CustomStrategySpec, custom_dir: Path | None = None) -> Path:
    validate_spec(spec, allow_builtin_collision=False)
    d = custom_dir or CUSTOM_DIR
    d.mkdir(parents=True, exist_ok=True)
    target = _spec_path(spec.key, d)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(spec.model_dump(), indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target


def get_custom_spec(key: str, custom_dir: Path | None = None) -> Optional[CustomStrategySpec]:
    p = _spec_path(key, custom_dir)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return CustomStrategySpec.model_validate(data)


def load_custom_strategies(custom_dir: Path | None = None) -> dict[str, CustomStrategySpec]:
    d = custom_dir or CUSTOM_DIR
    if not d.exists():
        return {}
    out: dict[str, CustomStrategySpec] = {}
    for p in sorted(d.glob("*.json")):
        try:
            spec = CustomStrategySpec.model_validate(json.loads(p.read_text(encoding="utf-8")))
            validate_spec(spec, allow_builtin_collision=False)
            out[spec.key] = spec
        except Exception:
            continue
    return out


def delete_custom_strategy(key: str, custom_dir: Path | None = None) -> bool:
    p = _spec_path(key, custom_dir)
    if not p.exists():
        return False
    p.unlink()
    return True
