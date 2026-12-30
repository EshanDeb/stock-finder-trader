"""Offline tests for LiteLLM wrapper, custom declarative strategies, builder, and API."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_analyzer import api
from stock_analyzer.config import Config
from stock_analyzer.llm import normalize_model
from stock_analyzer.replay import simulate
from stock_analyzer.strategies import (
    CustomStrategy,
    CustomStrategySpec,
    PositionView,
    delete_custom_strategy,
    get_strategy,
    list_strategies,
    save_custom_strategy,
)
from stock_analyzer.strategies import builder as builder_mod
from stock_analyzer.strategies.custom import (
    RuleNode,
    describe_rule,
    eval_rule_series,
    validate_spec,
)
from tests.fixtures import downtrend, uptrend_breakout


def _sample_spec(key: str = "my_rs_trend") -> CustomStrategySpec:
    return CustomStrategySpec(
        key=key,
        name="RS Trend SMA100",
        description="Buy when close > sma_100 and golden_cross; exit below sma_100.",
        hypothesis="Staying above SMA100 during uptrends captures long swings.",
        entry=RuleNode(
            op="all",
            rules=[
                RuleNode(op=">", left="close", right="sma_100"),
                RuleNode(op="flag", left="golden_cross"),
            ],
        ),
        exit=RuleNode(op="<", left="close", right="sma_100"),
        trim=RuleNode(op=">", left="rsi_14", right=75),
        stop_atr_mult=3.0,
        trailing_chandelier_mult=4.0,
        max_bars=120,
        research_expr="golden_cross == True and rsi < 70",
    )


def test_normalize_model():
    assert normalize_model("google:gemini-3.5-flash-lite") == "gemini/gemini-3.5-flash-lite"
    assert normalize_model("google/gemini-3.5-flash-lite") == "gemini/gemini-3.5-flash-lite"
    assert normalize_model("gemini/gemini-3.5-flash-lite") == "gemini/gemini-3.5-flash-lite"
    assert normalize_model(None) == "gemini/gemini-3.5-flash-lite"


def test_validate_spec_and_rejections():
    spec = _sample_spec()
    fields = validate_spec(spec)
    assert "close" in fields
    assert "sma_100" in fields
    assert "golden_cross" in fields
    assert "rsi_14" in fields

    # Builtin key collision
    bad_key = _sample_spec(key="golden_cross")
    with pytest.raises(ValueError, match="collides"):
        validate_spec(bad_key)

    # Unknown field
    bad_field = spec.model_copy(update={"entry": RuleNode(op=">", left="magic_future_price", right=10)})
    with pytest.raises(ValueError, match="Unknown"):
        validate_spec(bad_field)

    # Out-of-range parameterized field
    bad_range = spec.model_copy(update={"entry": RuleNode(op=">", left="close", right="sma_999")})
    with pytest.raises(ValueError, match="out of allowed range"):
        validate_spec(bad_range)

    # Unsafe research_expr
    bad_expr = spec.model_copy(update={"research_expr": "__import__('os').system('echo hi')"})
    with pytest.raises(ValueError, match="Disallowed token"):
        validate_spec(bad_expr)

    # Invalid column in research_expr
    bad_col = spec.model_copy(update={"research_expr": "sma_100 > 0"})
    with pytest.raises(ValueError, match="non-research field"):
        validate_spec(bad_col)


def test_describe_rule():
    spec = _sample_spec()
    assert describe_rule(spec.entry) == "close > sma_100 AND golden_cross"
    assert describe_rule(spec.exit) == "close < sma_100"


def test_custom_strategy_indicators_evaluate_manage_and_replay():
    cfg = Config()
    spec = _sample_spec()
    strat = CustomStrategy(spec, cfg=cfg)

    df_up = uptrend_breakout()
    ind_up = strat.indicators(df_up)
    assert "sma_100" in ind_up.columns
    assert "rs_6m" in ind_up.columns
    assert "ext_sma50_atr" in ind_up.columns
    assert "rsi_14" in ind_up.columns

    sig_up = strat.evaluate(ind_up, symbol="UP.NS")
    assert sig_up["strategy"]["key"] == "my_rs_trend"
    assert sig_up["signal"] in ("BUY", "WAIT", "SELL")
    assert sig_up["signal"] == "BUY"
    assert sig_up["trade_plan"] is not None

    # Causal crosses_above check
    cross_node = RuleNode(op="crosses_above", left="close", right="sma_100")
    cross_s = eval_rule_series(ind_up, cross_node)
    assert cross_s.dtype == bool
    assert len(cross_s) == len(ind_up)

    # Replay compatibility
    res = simulate(ind_up, cfg, symbol="UP.NS", start_idx=len(ind_up) - 25, strategy=strat)
    assert res["strategy"]["key"] == "my_rs_trend"
    assert len(res["steps"]) == 25

    # Exit & time_stop management
    ind_dn = strat.indicators(downtrend())
    pv = PositionView(avg_entry=100.0, stop=80.0, entry_idx=10, bars_held=10, lots=1)
    _, ex_reason = strat.manage(ind_dn, pv, strat.evaluate(ind_dn, "DN.NS"))
    assert ex_reason == "custom_exit"

    pv_old = PositionView(avg_entry=100.0, stop=80.0, entry_idx=10, bars_held=120, lots=1)
    _, ex_reason_ts = strat.manage(ind_up, pv_old, sig_up)
    assert ex_reason_ts == "time_stop"


def test_persistence_and_dynamic_registry(tmp_path: Path):
    spec = _sample_spec("saved_alpha")
    save_custom_strategy(spec, custom_dir=tmp_path)

    listed = list_strategies(custom_dir=tmp_path)
    custom_items = [s for s in listed if s["key"] == "saved_alpha"]
    assert len(custom_items) == 1
    assert custom_items[0]["custom"] is True

    inst = get_strategy("saved_alpha", custom_dir=tmp_path)
    assert isinstance(inst, CustomStrategy)
    assert inst.name == spec.name

    assert delete_custom_strategy("saved_alpha", custom_dir=tmp_path) is True
    assert delete_custom_strategy("saved_alpha", custom_dir=tmp_path) is False


def test_draft_strategy_repair_retry(monkeypatch, tmp_path: Path):
    calls = {"n": 0}
    bad_spec = _sample_spec("bad_one").model_copy(
        update={"entry": RuleNode(op=">", left="does_not_exist", right=1.0)}
    )
    good_spec = _sample_spec("repaired_trend")

    def fake_completion(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return bad_spec, "gemini/gemini-3.5-flash-lite"
        assert "previous output failed validation" in kwargs["user_prompt"].lower()
        return good_spec, "gemini/gemini-3.5-flash-lite"

    monkeypatch.setattr(builder_mod, "structured_completion", fake_completion)

    out = builder_mod.draft_strategy(
        "Buy strong trends above SMA100",
        run_research_check=False,
        research_dir=tmp_path,
        log_path=tmp_path / "log.jsonl",
    )
    assert calls["n"] == 2
    assert out["spec"]["key"] == "repaired_trend"
    assert out["model"] == "gemini/gemini-3.5-flash-lite"
    assert "sma_100" in out["fields_used"]


def test_custom_strategy_api_lifecycle(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(api, "_CUSTOM_DIR", tmp_path)
    df = uptrend_breakout()
    monkeypatch.setattr(api, "fetch_ohlcv", lambda sym, years=2.0, refresh=False: df.copy())
    monkeypatch.setattr(api, "attach_benchmark", lambda d, b, years=2.0, refresh=False: d.copy())
    client = TestClient(api.app)

    r_cat = client.get("/strategies/custom/catalog")
    assert r_cat.status_code == 200
    assert "sma_100" not in r_cat.json()["catalog"]["base_indicators"]
    assert any(p["kind"] == "sma" for p in r_cat.json()["catalog"]["parameterized"])

    spec = _sample_spec("api_trend")
    r_save = client.post("/strategies/custom", json={"spec": spec.model_dump()})
    assert r_save.status_code == 201
    assert any(s["key"] == "api_trend" for s in r_save.json()["strategies"])

    r_get = client.get("/strategies/custom/api_trend")
    assert r_get.status_code == 200
    assert r_get.json()["spec"]["key"] == "api_trend"

    r_analyze = client.get("/analyze/TEST?strategy=api_trend")
    assert r_analyze.status_code == 200
    assert r_analyze.json()["strategy"]["key"] == "api_trend"

    start_dt = df.index[-40].date().isoformat()
    r_cmp = client.post(
        "/strategies/custom/compare",
        json={"symbol": "TEST", "spec": spec.model_dump(), "start": start_dt, "years": 2, "sizing": "investor"},
    )
    assert r_cmp.status_code == 200
    assert r_cmp.json()["candidate"]["key"] == "api_trend"
    assert r_cmp.json()["baseline"]["key"] == "golden_cross"

    # Mocked draft endpoint
    monkeypatch.setattr(
        api,
        "draft_strategy",
        lambda **kwargs: {
            "spec": spec.model_dump(),
            "human_summary": builder_mod.summarize_spec(spec),
            "fields_used": ["close", "sma_100"],
            "warnings": [],
            "research_check": None,
            "model": "gemini/gemini-3.5-flash-lite",
        },
    )
    r_draft = client.post("/strategies/custom/draft", json={"prompt": "above sma 100"})
    assert r_draft.status_code == 200
    assert r_draft.json()["model"] == "gemini/gemini-3.5-flash-lite"

    r_del = client.delete("/strategies/custom/api_trend")
    assert r_del.status_code == 204
    assert client.get("/strategies/custom/api_trend").status_code == 404


def test_calendar_sip_fields_are_causal():
    spec = CustomStrategySpec(
        key="monthly_sip",
        name="Monthly SIP",
        entry=RuleNode(op="flag", left="is_first_of_month"),
        exit=None,
    )
    fields = validate_spec(spec)
    assert fields == ["is_first_of_month"]

    strat = CustomStrategy(spec)
    df = uptrend_breakout()
    ind = strat.indicators(df)
    assert "is_first_of_month" in ind.columns
    assert "is_first_of_week" in ind.columns
    assert "day_of_month" in ind.columns

    # Exact count of distinct (year, month) pairs must equal sum of is_first_of_month
    ym_count = len({(ts.year, ts.month) for ts in ind.index})
    assert int(ind["is_first_of_month"].sum()) == ym_count


def test_llm_fallback_on_503(monkeypatch, tmp_path: Path):
    import sys
    import types
    from pydantic import create_model
    from stock_analyzer.llm import structured_completion

    env = tmp_path / ".env"
    env.write_text(
        "GEMINI_API_KEY=test-key\n"
        "LLM_MODEL=gemini/gemini-3.5-flash-lite\n"
        "LLM_FALLBACK_MODELS=gemini/gemini-3.5-flash,gemini/gemini-2.5-flash\n",
        encoding="utf-8",
    )

    class ServiceUnavailableError(Exception):
        status_code = 503

    calls: list[str] = []

    def fake_completion(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) == 1:
            raise ServiceUnavailableError("503 UNAVAILABLE: This model is currently experiencing high demand.")
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps({"ok": True})))]
        )

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_completion))
    M = create_model("M", ok=(bool, ...))
    out, used_model = structured_completion("sys", "usr", M, env_path=env)
    assert out.ok is True
    assert calls == ["gemini/gemini-3.5-flash-lite", "gemini/gemini-3.5-flash"]
    assert used_model == "gemini/gemini-3.5-flash"


def test_weekly_fractal_levels_and_pure_strategy_are_causal():
    from stock_analyzer.indicators import weekly_fractal_levels

    df = uptrend_breakout()
    full = weekly_fractal_levels(df, width=2, cluster_pct=0.04)
    for col in ("w_frac_low", "w_frac_high", "w_frac_low_prev2", "w_frac_low_min2", "w_sr_sup", "w_sr_res"):
        assert col in full.columns

    # Strictly causal: truncating future bars must not change past values
    cut = int(len(df) * 0.7)
    trunc = weekly_fractal_levels(df.iloc[:cut], width=2, cluster_pct=0.04)
    pd.testing.assert_frame_equal(full.iloc[:cut], trunc, check_dtype=True)

    # Saved pure custom strategy loads cleanly with stop_atr_mult=0.0
    strat = get_strategy("weekly_fractals_pure")
    assert isinstance(strat, CustomStrategy)
    assert strat.stop_atr_mult == 0.0
    assert strat.trail_atr_mult is None
    ind = strat.indicators(df)
    sig = strat.evaluate(ind, symbol="UP.NS")
    assert sig["signal"] in ("BUY", "WAIT", "SELL")
    if sig["signal"] == "BUY":
        assert sig["trade_plan"] is not None
        assert sig["trade_plan"]["stop"] < sig["close"]
