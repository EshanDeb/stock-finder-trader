"""LLM-powered prompt-to-strategy compiler using LiteLLM + strict JSON validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from ..llm import structured_completion
from ..research.analysis import LOG_PATH, test_rule
from ..research.dataset import RESEARCH_DIR, load_dataset
from ..research.features import ALL_FEATURES
from .custom import (
    BASE_FIELD_DESCRIPTIONS,
    CustomStrategySpec,
    describe_rule,
    field_catalog,
    validate_spec,
)


def _build_system_prompt() -> str:
    cat = field_catalog()
    lines = [
        "You are a quantitative strategy compiler for an NSE equity analysis tool.",
        "Convert the user's plain-English trading/investing idea into a single strictly causal CustomStrategySpec JSON object.",
        "",
        "CRITICAL RULES:",
        "- NEVER invent fields outside the allowed catalog below.",
        "- NEVER silently substitute a dummy/unrelated rule (like close > sma_200) if the user asks for something not in the catalog (e.g. fundamentals, PE ratio, news, intraday bars). Put any unsupported parts into 'unsupported_requirements'.",
        "- For calendar/SIP rules (e.g. 'buy on the first of every month'), use the causal calendar flags (is_first_of_month, is_first_of_week, is_first_of_quarter, is_first_of_year, day_of_month, month, day_of_week). If the user did NOT ask for an exit rule, set 'exit' to null (do NOT invent close < sma_200).",
        "- For indicator/trend rules, prefer slow, trend-following exits and regime/momentum features (rs_6m, rs_3m, rvol_20, atr_pct, sma_100, sma_long) over fragile single-bar noise.",
        "- Always bake in a realistic initial stop (stop_atr_mult, typically 3.0-4.0) and a Chandelier trailing stop (trailing_chandelier_mult, typically 6.0-8.0 for trend/momentum or 4.0 for tighter swings) unless the user explicitly asks for a channel exit (like Donchian low_20) or short mean-reversion exit without one.",
        "- Use RuleNode format: {\"op\": ..., \"left\": ..., \"right\": ..., \"rules\": [...]}.",
        "  * For op='all' or 'any': set 'rules' to a list of child RuleNodes; omit left/right.",
        "  * For op='not': set 'rules' to a 1-element list; omit left/right.",
        "  * For op='flag': set 'left' to a boolean field name (e.g. 'ma_stack'); omit right/rules.",
        "  * For comparisons ('>', '>=', '<', '<=', '==', '!=', 'crosses_above', 'crosses_below'): set 'left' and 'right' to field names or numbers.",
        "- Set 'key' to a unique lowercase slug (letters, digits, underscores, e.g. 'clenow_rs_sma100'). Do NOT use built-in keys: trend_breakout, turtle, connors_rsi2, golden_cross.",
        "- Provide a clear, falsifiable 'hypothesis' explaining why this rule should work.",
        "- Optionally set 'research_expr' to a valid pandas query string using ONLY research feature names (listed below) so the backend can check out-of-sample lift automatically. Omit or set null if the entry rule relies on parameterized fields not in research features.",
        "- Notice units: ret_20, ret_60, ret_N, rs_3m, rs_6m, rs_N, rvol_20 are decimals (0.05 = 5%); rsi, pct_below_52w_high, atr_pct, dist_sma20_pct, sma50_slope_pct are in percent/points (e.g. 60, 25, 3.0).",
        "",
        "BASE INDICATORS:",
        *[f"- {k}: {v}" for k, v in BASE_FIELD_DESCRIPTIONS.items()],
        "",
        "RESEARCH FEATURES (also usable in rules AND in research_expr):",
        *[f"- {k}: {v}" for k, v in cat["research_features"].items()],
        "",
        "PARAMETERIZED CAUSAL FIELDS (computed dynamically on demand):",
        *[f"- {p['pattern']} ({p['min']}..{p['max']}): {p['description']}" for p in cat["parameterized"]],
    ]
    return "\n".join(lines)


def summarize_spec(spec: CustomStrategySpec) -> dict[str, Any]:
    return {
        "entry": describe_rule(spec.entry),
        "exit": describe_rule(spec.exit) if spec.exit else "Safety stop / trailing stop only",
        "trim": describe_rule(spec.trim) if spec.trim else None,
        "stop_atr_mult": spec.stop_atr_mult,
        "trailing_chandelier_mult": spec.trailing_chandelier_mult,
        "max_bars": spec.max_bars,
    }


def _run_research_check(
    spec: CustomStrategySpec,
    log: bool = True,
    research_dir: Path = RESEARCH_DIR,
    log_path: Path = LOG_PATH,
) -> Optional[dict[str, Any]]:
    """Run backend research OOS check if dataset exists and research_expr is provided."""
    if not spec.research_expr:
        return None
    try:
        ds, _ = load_dataset(research_dir)
    except FileNotFoundError:
        return {"status": "no_dataset", "message": "Research dataset not built yet; skipped OOS check."}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}

    try:
        res = test_rule(
            ds,
            spec.research_expr,
            why=spec.hypothesis or spec.source_prompt,
            split="stock",
            log=log,
            log_path=log_path,
        )
        return {"status": "ok", "result": res}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def draft_strategy(
    prompt: str,
    existing_spec: Optional[CustomStrategySpec] = None,
    model: str | None = None,
    run_research_check: bool = True,
    log_research: bool = True,
    env_path: Path | None = None,
    research_dir: Path = RESEARCH_DIR,
    log_path: Path = LOG_PATH,
) -> dict[str, Any]:
    """Compile a plain-English prompt into a validated CustomStrategySpec (with 1 repair retry)."""
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Prompt cannot be empty")

    system_prompt = _build_system_prompt()
    if existing_spec is not None:
        user_prompt = (
            f"Refine the existing strategy JSON below based on the user's request.\n\n"
            f"Existing strategy JSON:\n{json.dumps(existing_spec.model_dump(), indent=2)}\n\n"
            f"User request:\n{clean_prompt}"
        )
    else:
        user_prompt = f"Create a strategy for this request:\n{clean_prompt}"

    last_err: Optional[str] = None
    spec: Optional[CustomStrategySpec] = None
    resolved_model = ""
    fields_used: list[str] = []

    for attempt in range(2):
        cur_user = user_prompt
        if attempt == 1 and last_err:
            cur_user = (
                f"{user_prompt}\n\n"
                f"Your previous output failed validation with this error:\n{last_err}\n"
                f"Fix the error and return a valid CustomStrategySpec JSON. Allowed research_expr columns: {', '.join(ALL_FEATURES)}."
            )
        try:
            candidate, resolved_model = structured_completion(
                system_prompt=system_prompt,
                user_prompt=cur_user,
                response_model=CustomStrategySpec,
                model=model,
                temperature=0.1,
                env_path=env_path,
            )
            candidate.source_prompt = clean_prompt
            fields_used = validate_spec(candidate, allow_builtin_collision=False)
            spec = candidate
            break
        except ValueError as exc:
            last_err = str(exc)

    if spec is None:
        raise ValueError(f"Failed to generate a valid strategy after retry: {last_err}")

    warnings: list[str] = []
    if spec.unsupported_requirements:
        warnings.append(
            "Unsupported requirement(s) could not be compiled from the available catalog: "
            + "; ".join(spec.unsupported_requirements)
        )
    if spec.exit is None and spec.trailing_chandelier_mult is None and spec.max_bars is None:
        warnings.append("No exit rule or trailing stop set; position will only exit on the initial ATR safety stop (or investor-mode exit warnings).")
    if spec.research_expr is None:
        warnings.append("No research_expr provided; OOS check skipped (compare against golden_cross in Replay instead).")

    research_check = None
    if run_research_check:
        research_check = _run_research_check(spec, log=log_research, research_dir=research_dir, log_path=log_path)

    return {
        "spec": spec.model_dump(),
        "human_summary": summarize_spec(spec),
        "fields_used": fields_used,
        "warnings": warnings,
        "research_check": research_check,
        "model": resolved_model,
    }
