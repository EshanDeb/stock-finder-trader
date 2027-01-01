"""FastAPI backend serving analysis, series, charts, replay, strategies, and research (§14)."""

from __future__ import annotations

import math
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .backtest import BACKTESTS_DIR
from .chart import render_chart
from .config import Config
from .data import ROOT_DIR, attach_benchmark, fetch_ohlcv, normalize_symbol
from .finder import compute_finder, parse_chartink_symbols
from .llm import get_llm_model, is_llm_configured
from .paper_bot import (
    PAPER_BOT_DIR,
    add_veto as pb_add_veto,
    fetch_github_snapshot as pb_fetch_github,
    init_state as pb_init_state,
    load_bot_snapshot as pb_load_snapshot,
    remove_veto as pb_remove_veto,
    replay_paper_bot as pb_replay,
    run_daily as pb_run_daily,
)
from .portfolio_backtest import PORTFOLIO_STRATEGIES, load_universe_dfs, run_portfolio_backtest, run_rolling_windows
from .replay import VALID_SIZINGS, simulate, start_index_for
from .universe import fetch_nifty200_symbols, list_universes, load_universe
from .research.analysis import (
    LOG_PATH,
    conditional_rates,
    feature_summary,
    loss_taxonomy,
    read_research_log,
    test_rule,
)
from .research.dataset import RESEARCH_DIR, build_dataset, load_dataset
from .strategies import (
    CUSTOM_DIR,
    DEFAULT_STRATEGY,
    STRATEGIES,
    CustomStrategy,
    CustomStrategySpec,
    all_strategy_keys,
    delete_custom_strategy,
    get_custom_spec,
    get_strategy,
    list_strategies,
    save_custom_strategy,
)
from .strategies.builder import draft_strategy, summarize_spec
from .strategies.custom import field_catalog, validate_spec

app = FastAPI(title="stock-analyzer API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

StrategyQ = Query(DEFAULT_STRATEGY)

# Configurable paths (overridable in tests)
_RESEARCH_DIR = RESEARCH_DIR
_RESEARCH_LOG = LOG_PATH
_BACKTESTS_DIR = BACKTESTS_DIR
_CUSTOM_DIR = CUSTOM_DIR
_BT_LOCK = threading.Lock()
_LAST_BACKTEST: dict[str, Any] = {}

_BUILD_LOCK = threading.Lock()
_BUILD_JOB: dict[str, Any] = {"status": "idle", "started_at": None, "finished_at": None, "error": None}
_PB_LOCK = threading.Lock()
_PAPER_BOT_DIR = PAPER_BOT_DIR


def _sanitize(obj: Any) -> Any:
    """Recursively convert numpy types to native Python and NaN/Inf to None."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(obj, pd.Timestamp):
        return obj.date().isoformat()
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _resolve_strategy(strategy_key: str, cfg: Config):
    keys = all_strategy_keys(_CUSTOM_DIR)
    if strategy_key not in keys:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown strategy '{strategy_key}'. Valid: {keys}",
        )
    return get_strategy(strategy_key, cfg, custom_dir=_CUSTOM_DIR)


def _load_ind(symbol: str, years: float, cfg: Config, strategy_key: str, refresh: bool = False) -> tuple[str, pd.DataFrame, Any]:
    strat = _resolve_strategy(strategy_key, cfg)
    sym = normalize_symbol(symbol)
    df = fetch_ohlcv(sym, years=years, refresh=refresh)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"No market data found for {sym}")
    df = attach_benchmark(df, cfg.benchmark, years=years, refresh=refresh)
    ind = strat.indicators(df)
    return sym, ind, strat


@app.get("/health")
def health() -> dict[str, Any]:
    return _sanitize(
        {
            "status": "ok",
            "llm_configured": is_llm_configured(),
            "llm_model": get_llm_model(),
            "strategies": all_strategy_keys(_CUSTOM_DIR),
        }
    )


@app.get("/strategies")
def get_strategies() -> dict[str, Any]:
    return _sanitize({"strategies": list_strategies(_CUSTOM_DIR), "default": DEFAULT_STRATEGY})


# --- Custom AI-drafted strategies ---

class DraftStrategyBody(BaseModel):
    prompt: str
    existing_key: Optional[str] = None
    existing_spec: Optional[dict[str, Any]] = None
    model: Optional[str] = None
    run_research_check: bool = True
    log_research: bool = True


class CompareStrategyBody(BaseModel):
    symbol: str
    spec: dict[str, Any]
    start: str
    years: float = Field(3.0, ge=1.0, le=10.0)
    sizing: str = "investor"
    cash: float = Field(100_000.0, gt=0)
    trim_amount: float = Field(0.0, ge=0)
    sell_fraction: float = Field(0.5, gt=0.0, le=1.0)
    strict_strategy_exit: bool = True
    max_lots: int = Field(3, ge=1, le=20)
    add_cooldown_bars: int = Field(5, ge=0, le=200)
    baseline: str = "golden_cross"


@app.get("/strategies/custom/catalog")
def custom_strategy_catalog() -> dict[str, Any]:
    return _sanitize(
        {
            "catalog": field_catalog(),
            "llm_configured": is_llm_configured(),
            "llm_model": get_llm_model(),
            "builtin_keys": sorted(STRATEGIES.keys()),
        }
    )


@app.post("/strategies/custom/draft")
def draft_custom_strategy(body: DraftStrategyBody) -> dict[str, Any]:
    existing: Optional[CustomStrategySpec] = None
    if body.existing_spec is not None:
        try:
            existing = CustomStrategySpec.model_validate(body.existing_spec)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid existing_spec: {exc}") from exc
    elif body.existing_key:
        existing = get_custom_spec(body.existing_key, custom_dir=_CUSTOM_DIR)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Custom strategy '{body.existing_key}' not found")

    try:
        res = draft_strategy(
            prompt=body.prompt,
            existing_spec=existing,
            model=body.model,
            run_research_check=body.run_research_check,
            log_research=body.log_research,
            research_dir=_RESEARCH_DIR,
            log_path=_RESEARCH_LOG,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _sanitize(res)


@app.post("/strategies/custom/compare")
def compare_custom_strategy(body: CompareStrategyBody) -> dict[str, Any]:
    if body.sizing not in VALID_SIZINGS:
        raise HTTPException(status_code=422, detail=f"Invalid sizing '{body.sizing}'. Expected one of {VALID_SIZINGS}")
    try:
        spec = CustomStrategySpec.model_validate(body.spec)
        validate_spec(spec, allow_builtin_collision=False)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cfg = Config()
    sym = normalize_symbol(body.symbol)
    df = fetch_ohlcv(sym, years=body.years)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"No market data found for {sym}")
    df = attach_benchmark(df, cfg.benchmark, years=body.years)

    cand_strat = CustomStrategy(spec, cfg=cfg)
    base_strat = _resolve_strategy(body.baseline, cfg)

    cand_ind = cand_strat.indicators(df)
    base_ind = base_strat.indicators(df)

    start_idx = start_index_for(cand_ind, body.start)
    if start_idx >= len(cand_ind):
        raise HTTPException(status_code=422, detail=f"Start date {body.start} is after last available bar")

    common_kwargs = dict(
        cfg=cfg,
        symbol=sym,
        start_idx=start_idx,
        cash=body.cash,
        trim_amount=body.trim_amount,
        sell_fraction=body.sell_fraction,
        strict_strategy_exit=body.strict_strategy_exit,
        sizing=body.sizing,
        max_lots=body.max_lots,
        add_cooldown_bars=body.add_cooldown_bars,
    )
    cand_res = simulate(cand_ind, strategy=cand_strat, **common_kwargs)
    base_res = simulate(base_ind, strategy=base_strat, **common_kwargs)

    return _sanitize(
        {
            "symbol": sym,
            "start_date": cand_res["start_date"],
            "end_date": cand_res["end_date"],
            "sizing": body.sizing,
            "candidate": {"key": spec.key, "name": spec.name, "summary": cand_res["summary"]},
            "baseline": {"key": base_strat.key, "name": base_strat.name, "summary": base_res["summary"]},
        }
    )


@app.get("/strategies/custom/{key}")
def read_custom_strategy(key: str) -> dict[str, Any]:
    spec = get_custom_spec(key, custom_dir=_CUSTOM_DIR)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Custom strategy '{key}' not found")
    return _sanitize(
        {
            "spec": spec.model_dump(),
            "human_summary": summarize_spec(spec),
            "fields_used": validate_spec(spec, allow_builtin_collision=False),
        }
    )


@app.post("/strategies/custom", status_code=201)
def create_or_update_custom_strategy(body: dict[str, Any]) -> dict[str, Any]:
    raw_spec = body.get("spec", body)
    try:
        spec = CustomStrategySpec.model_validate(raw_spec)
        fields_used = validate_spec(spec, allow_builtin_collision=False)
        save_custom_strategy(spec, custom_dir=_CUSTOM_DIR)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _sanitize(
        {
            "saved": True,
            "spec": spec.model_dump(),
            "human_summary": summarize_spec(spec),
            "fields_used": fields_used,
            "strategies": list_strategies(_CUSTOM_DIR),
        }
    )


@app.delete("/strategies/custom/{key}", status_code=204)
def remove_custom_strategy(key: str) -> Response:
    deleted = delete_custom_strategy(key, custom_dir=_CUSTOM_DIR)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Custom strategy '{key}' not found")
    return Response(status_code=204)


@app.get("/analyze/{symbol}")
def analyze_symbol(
    symbol: str,
    years: float = Query(2.0, ge=0.5, le=10.0),
    long_ma: int = Query(200, ge=20, le=400),
    strategy: str = StrategyQ,
    refresh: bool = Query(False),
) -> dict[str, Any]:
    cfg = Config(long_ma=long_ma)
    sym, ind, strat = _load_ind(symbol, years, cfg, strategy, refresh=refresh)
    sig = strat.evaluate(ind, symbol=sym)
    return _sanitize(sig)


@app.get("/series/{symbol}")
def get_series(
    symbol: str,
    years: float = Query(2.0, ge=0.5, le=10.0),
    long_ma: int = Query(200, ge=20, le=400),
    bars: int = Query(500, ge=20, le=5000),
    strategy: str = StrategyQ,
    refresh: bool = Query(False),
) -> dict[str, Any]:
    cfg = Config(long_ma=long_ma)
    sym, ind, strat = _load_ind(symbol, years, cfg, strategy, refresh=refresh)
    sig = strat.evaluate(ind, symbol=sym)

    view = ind.iloc[-bars:]
    records: list[dict[str, Any]] = []
    for ts, row in view.iterrows():
        rec: dict[str, Any] = {
            "time": ts.date().isoformat() if isinstance(ts, pd.Timestamp) else str(ts)[:10],
        }
        for col in view.columns:
            v = row[col]
            if col in ("pivot_high", "pivot_low"):
                rec[col] = bool(v) if pd.notna(v) else False
            else:
                rec[col] = _sanitize(v)
        records.append(rec)

    return _sanitize(
        {
            "symbol": sym,
            "strategy": {"key": strat.key, "name": strat.name},
            "bars": records,
            "signal": sig,
            "config": {
                "short_ma": cfg.short_ma,
                "mid_ma": cfg.mid_ma,
                "long_ma": cfg.long_ma,
                "breakout_lookback": cfg.breakout_lookback,
                "chandelier_mult": cfg.chandelier_mult,
                "rsi_low": cfg.rsi_low,
                "rsi_high": cfg.rsi_high,
                "volume_mult": cfg.volume_mult,
            },
        }
    )


@app.get("/chart/{symbol}.png")
def get_chart_png(
    symbol: str,
    bars: int = Query(120, ge=20, le=1000),
    years: float = Query(2.0, ge=0.5, le=10.0),
    long_ma: int = Query(200, ge=20, le=400),
    strategy: str = StrategyQ,
) -> Response:
    cfg = Config(long_ma=long_ma)
    sym, ind, strat = _load_ind(symbol, years, cfg, strategy)
    sig = strat.evaluate(ind, symbol=sym)
    png = render_chart(ind, sig, cfg, bars=bars)
    return Response(content=png, media_type="image/png")


@app.get("/replay/{symbol}")
def replay_symbol(
    symbol: str,
    start: str = Query(..., description="ISO start date YYYY-MM-DD"),
    years: float = Query(3.0, ge=1.0, le=10.0),
    cash: float = Query(100_000.0, gt=0),
    trim_amount: float = Query(50_000.0, ge=0),
    sell_fraction: float = Query(1.0, gt=0.0, le=1.0),
    strict_strategy_exit: bool = Query(False),
    sizing: str = Query("lots"),
    max_lots: int = Query(3, ge=1, le=20),
    add_cooldown_bars: int = Query(10, ge=0, le=200),
    risk_pct: float = Query(0.02, gt=0, le=0.5),
    commission: float = Query(0.0012, ge=0, le=0.05),
    strategy: str = StrategyQ,
) -> dict[str, Any]:
    if sizing not in VALID_SIZINGS:
        raise HTTPException(status_code=422, detail=f"Invalid sizing '{sizing}'. Expected one of {VALID_SIZINGS}")
    try:
        pd.Timestamp(start)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid start date '{start}': {exc}") from exc

    cfg = Config()
    sym, ind, strat = _load_ind(symbol, years, cfg, strategy)
    start_idx = start_index_for(ind, start)
    if start_idx >= len(ind):
        raise HTTPException(
            status_code=422,
            detail=f"Start date {start} is after the last available bar ({ind.index[-1].date().isoformat()})",
        )
    res = simulate(
        ind,
        cfg=cfg,
        symbol=sym,
        start_idx=start_idx,
        cash=cash,
        trim_amount=trim_amount,
        sell_fraction=sell_fraction,
        strict_strategy_exit=strict_strategy_exit,
        sizing=sizing,
        risk_pct=risk_pct,
        commission=commission,
        max_lots=max_lots,
        add_cooldown_bars=add_cooldown_bars,
        strategy=strat,
    )
    return _sanitize(res)


# --- Portfolio Backtest (Single selected strategy across universe) ---

class BacktestRunBody(BaseModel):
    strategy: str
    use_ranked_preset: bool = False
    universe: str = "nifty200"
    years: float = Field(10.0, ge=1.0, le=10.0)
    mode: str = "unified"
    n_slots: int = Field(20, ge=1, le=50)
    capital: float = Field(1_000_000.0, ge=0)
    tranche_amount: float = Field(100_000.0, ge=0)
    monthly_addition: Optional[float] = Field(None, ge=0)
    trim_above_pct: Optional[float] = Field(0.10, gt=0, le=1.0)
    trim_to_pct: float = Field(0.07, gt=0, le=1.0)
    top_up_winners: bool = True
    slot_sizing: str = "compounding"
    paper_bot_rules: bool = True
    commission: float = Field(0.0012, ge=0, le=0.05)
    slippage: float = Field(0.0010, ge=0, le=0.05)


class BacktestRollingBody(BaseModel):
    strategy: str
    use_ranked_preset: bool = False
    universe: str = "nifty200"
    years: float = Field(10.0, ge=3.0, le=10.0)
    n_slots: int = Field(20, ge=1, le=50)
    capital: float = Field(1_000_000.0, ge=0)
    monthly_addition: float = Field(100_000.0, ge=0)
    window_months: int = Field(36, ge=12, le=84)
    n_windows: int = Field(24, ge=3, le=60)
    trim_above_pct: Optional[float] = Field(0.10, gt=0, le=1.0)
    trim_to_pct: float = Field(0.07, gt=0, le=1.0)
    top_up_winners: bool = True
    slot_sizing: str = "compounding"
    paper_bot_rules: bool = True
    commission: float = Field(0.0012, ge=0, le=0.05)
    slippage: float = Field(0.0010, ge=0, le=0.05)


PORTFOLIO_PRESET_LABELS: dict[str, str] = {
    "momentum_12m": "12M Relative Momentum",
    "momentum_12m_frama_half": "12M Momentum + FRAMA(1.5) Half-Size",
    "momentum_12m_mkt": "12M Momentum + Market Filter (Entry & Exit)",
    "momentum_12m_mkt_entry": "12M Momentum + Market Filter (Entry Only)",
    "momentum_12m_mkt_entry_buf3": "12M Momentum + Mkt Filter (3% SMA200 Buffer)",
    "high_52w": "52-Week High Proximity",
    "dual_momentum": "Dual Momentum (6M RS + Market Filter)",
    "vol_adj_momentum": "Volatility-Adjusted Momentum",
    "low_vol_momentum": "Low Volatility + Momentum",
    "golden_cross_port": "Golden Cross Portfolio (Baseline)",
}


ACTIVE_PORTFOLIO_PRESETS: tuple[str, ...] = (
    "momentum_12m",
    "momentum_12m_frama_half",
)


@app.get("/backtest/universes")
def backtest_universes() -> dict[str, Any]:
    return _sanitize(
        {
            "universes": list_universes(),
            "portfolio_presets": list(ACTIVE_PORTFOLIO_PRESETS),
            "portfolio_preset_labels": PORTFOLIO_PRESET_LABELS,
        }
    )


@app.post("/backtest/fetch-nifty200")
def backtest_fetch_nifty200() -> dict[str, Any]:
    try:
        syms = fetch_nifty200_symbols()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _sanitize({"fetched": len(syms), "universes": list_universes()})


@app.post("/backtest/run")
def backtest_run(body: BacktestRunBody) -> dict[str, Any]:
    if body.mode not in ("unified", "fixed", "tranche"):
        raise HTTPException(status_code=422, detail="mode must be 'unified', 'fixed', or 'tranche'")
    symbols, universe_source = load_universe(body.universe, include_extras=True)
    if not symbols:
        raise HTTPException(status_code=404, detail="No symbols found in selected universe.")

    dfs = load_universe_dfs(symbols, years=body.years)
    if not dfs:
        raise HTTPException(status_code=404, detail="Could not load OHLCV data for any symbol in universe.")

    eff_monthly = body.monthly_addition if body.monthly_addition is not None else body.tranche_amount
    max_end = max(df.index.max() for df in dfs.values() if df is not None and not df.empty)
    start_date = (
        (pd.Timestamp(max_end) - pd.DateOffset(days=int(round(body.years * 365.25)))).date().isoformat()
        if body.years < 10.0
        else None
    )
    try:
        if body.use_ranked_preset or body.strategy in PORTFOLIO_STRATEGIES:
            res = run_portfolio_backtest(
                dfs,
                strategy=body.strategy,
                mode=body.mode,
                initial_capital=body.capital,
                tranche_amount=body.tranche_amount,
                monthly_addition=eff_monthly,
                n_slots=body.n_slots,
                trim_above_pct=body.trim_above_pct,
                trim_to_pct=body.trim_to_pct,
                top_up_winners=body.top_up_winners,
                slot_sizing=body.slot_sizing,
                paper_bot_rules=body.paper_bot_rules,
                commission=body.commission,
                slippage=body.slippage,
                start_date=start_date,
                include_etfs=True,
                include_details=True,
            )
        else:
            cfg = Config()
            strat_obj = _resolve_strategy(body.strategy, cfg)
            res = run_portfolio_backtest(
                dfs,
                strategy=body.strategy,
                strategy_obj=strat_obj,
                mode=body.mode,
                initial_capital=body.capital,
                tranche_amount=body.tranche_amount,
                monthly_addition=eff_monthly,
                n_slots=body.n_slots,
                trim_above_pct=body.trim_above_pct,
                trim_to_pct=body.trim_to_pct,
                top_up_winners=body.top_up_winners,
                slot_sizing=body.slot_sizing,
                paper_bot_rules=body.paper_bot_rules,
                commission=body.commission,
                slippage=body.slippage,
                start_date=start_date,
                include_etfs=True,
                include_details=True,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    res["universe_source"] = universe_source
    res["requested_symbols"] = len(symbols)
    res["skipped_symbols"] = max(0, len(symbols) - res["universe_size"])

    with _BT_LOCK:
        _LAST_BACKTEST.clear()
        _LAST_BACKTEST.update(
            {
                "strategy": res["strategy"],
                "years": body.years,
                "start_date": res["start_date"],
                "end_date": res["end_date"],
                "trades": res.get("trades", []),
                "open_positions_detail": res.get("open_positions_detail", []),
                "full_result": res,
            }
        )

    # Return summary + per_stock (omit giant full trade list in table response)
    payload = {k: v for k, v in res.items() if k not in ("trades",)}
    payload["trade_count"] = len(res.get("trades", []))
    return _sanitize(payload)


@app.post("/backtest/rolling")
def backtest_rolling(body: BacktestRollingBody) -> dict[str, Any]:
    symbols, universe_source = load_universe(body.universe, include_extras=True)
    if not symbols:
        raise HTTPException(status_code=404, detail="No symbols found in selected universe.")
    dfs = load_universe_dfs(symbols, years=body.years)
    if not dfs:
        raise HTTPException(status_code=404, detail="Could not load OHLCV data for any symbol.")
    try:
        strat_obj = None
        if not (body.use_ranked_preset or body.strategy in PORTFOLIO_STRATEGIES):
            strat_obj = _resolve_strategy(body.strategy, Config())
        res = run_rolling_windows(
            dfs,
            strategy=body.strategy,
            initial_capital=body.capital,
            monthly_addition=body.monthly_addition,
            n_slots=body.n_slots,
            window_months=body.window_months,
            n_windows=body.n_windows,
            trim_above_pct=body.trim_above_pct,
            trim_to_pct=body.trim_to_pct,
            top_up_winners=body.top_up_winners,
            slot_sizing=body.slot_sizing,
            paper_bot_rules=body.paper_bot_rules,
            commission=body.commission,
            slippage=body.slippage,
            strategy_obj=strat_obj,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    res["universe_source"] = universe_source
    return _sanitize(res)


@app.get("/backtest/export")
def backtest_export() -> dict[str, Any]:
    with _BT_LOCK:
        full = _LAST_BACKTEST.get("full_result")
    if not full:
        raise HTTPException(status_code=404, detail="No backtest run found yet. Run a backtest first.")
    return _sanitize(full)


@app.get("/backtest/stock/{symbol}")
def backtest_stock_chart(symbol: str, years: float = Query(5.0, ge=1.0, le=10.0)) -> dict[str, Any]:
    sym = normalize_symbol(symbol)
    df = fetch_ohlcv(sym, years=years)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"No OHLCV data for {sym}")

    close = df["close"]
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()

    with _BT_LOCK:
        trades = [t for t in _LAST_BACKTEST.get("trades", []) if t["symbol"] == sym]
        opens = [o for o in _LAST_BACKTEST.get("open_positions_detail", []) if o["symbol"] == sym]
        strat_name = _LAST_BACKTEST.get("strategy", "")
        bt_start = _LAST_BACKTEST.get("start_date")

    view = df
    if bt_start:
        cut_ts = pd.Timestamp(bt_start) - pd.Timedelta(days=60)
        sub = df.loc[df.index >= cut_ts]
        if len(sub) >= 30:
            view = sub

    bars = []
    for ts, row in view.iterrows():
        bars.append(
            {
                "time": ts.date().isoformat(),
                "open": _sanitize(row["open"]),
                "high": _sanitize(row["high"]),
                "low": _sanitize(row["low"]),
                "close": _sanitize(row["close"]),
                "volume": _sanitize(row["volume"]),
                "sma_mid": _sanitize(sma50.loc[ts]),
                "sma_long": _sanitize(sma200.loc[ts]),
            }
        )

    return _sanitize(
        {
            "symbol": sym,
            "strategy": strat_name,
            "bars": bars,
            "trades": trades,
            "open_positions": opens,
        }
    )


# --- Monthly Finder / Action Sheet ---

class FinderHoldingItem(BaseModel):
    symbol: str
    qty: float = Field(..., gt=0)
    avg_cost: float = Field(..., gt=0)


class FinderRunBody(BaseModel):
    universe: Optional[str] = "totalmarket"
    symbols_text: str = ""
    strategy: str = "momentum_12m"
    years: float = Field(2.0, ge=1.5, le=10.0)
    cash: float = Field(1_000_000.0, ge=0)
    holdings: list[FinderHoldingItem] = Field(default_factory=list)
    n_slots: int = Field(20, ge=1, le=50)
    exit_rank: int = Field(40, ge=5, le=200)
    trim_above_pct: Optional[float] = Field(0.10, gt=0, le=1.0)
    trim_to_pct: float = Field(0.07, gt=0, le=1.0)
    top_up_winners: bool = True
    top_n_display: int = Field(25, ge=5, le=100)


@app.post("/finder/run")
def finder_run(body: FinderRunBody) -> dict[str, Any]:
    skipped_etfs: list[str] = []
    if body.symbols_text.strip():
        symbols, skipped_etfs = parse_chartink_symbols(body.symbols_text)
        if not symbols:
            raise HTTPException(
                status_code=422,
                detail="No valid stock symbols found in the pasted manual list.",
            )
        source_label = f"Manual/Chartink ({len(symbols)} pasted)"
    else:
        u_key = body.universe or "totalmarket"
        symbols, u_file = load_universe(u_key)
        if not symbols:
            raise HTTPException(status_code=404, detail=f"Universe '{u_key}' is empty or not fetched yet.")
        source_label = f"{u_file} ({len(symbols)} stocks)"
    # Always include current holdings even if they dropped off the universe (so SELL/TRIM still fires)
    held_syms = [normalize_symbol(h.symbol) for h in body.holdings if h.symbol.strip()]
    fetch_list = list(dict.fromkeys(symbols + held_syms))
    dfs = load_universe_dfs(fetch_list, years=body.years)
    if not dfs:
        raise HTTPException(status_code=404, detail="Could not load OHLCV data for any symbol.")
    strat_obj = None
    if body.strategy not in PORTFOLIO_STRATEGIES:
        strat_obj = _resolve_strategy(body.strategy, Config())
    try:
        res = compute_finder(
            dfs,
            strategy=body.strategy,
            cash=body.cash,
            holdings=[h.model_dump() for h in body.holdings],
            n_slots=body.n_slots,
            exit_rank=body.exit_rank,
            trim_above_pct=body.trim_above_pct,
            trim_to_pct=body.trim_to_pct,
            top_up_winners=body.top_up_winners,
            top_n_display=body.top_n_display,
            strategy_obj=strat_obj,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    res["universe_source"] = source_label
    res["skipped_etfs"] = skipped_etfs
    return _sanitize(res)


# --- Paper Bot (Rs 10L Autonomous Daily Paper Trading) ---

class PaperBotRunBody(BaseModel):
    with_gemini: bool = False
    refresh_universe: bool = True


class PaperBotResetBody(BaseModel):
    initial_capital: float = 1_000_000.0
    slot_size: float = 50_000.0
    max_slots: int = 20
    max_deployed_pct: float = 1.0


class PaperBotBacktestBody(BaseModel):
    months: int = Field(3, ge=1, le=24)
    universe: str = "totalmarket"
    strategy: str = "momentum_12m"
    initial_capital: float = Field(1_000_000.0, gt=0)
    slot_size: float = Field(50_000.0, gt=0)
    max_slots: int = Field(20, ge=1, le=50)
    max_new_buys_per_day: int = Field(5, ge=1, le=20)
    max_deployed_pct: float = Field(1.0, gt=0.05, le=1.0)


@app.post("/paper-bot/backtest")
def paper_bot_backtest(body: PaperBotBacktestBody) -> dict[str, Any]:
    strat_obj = None
    if body.strategy != "momentum_12m":
        strat_obj = _resolve_strategy(body.strategy, Config())
    try:
        res = pb_replay(
            months=body.months,
            universe=body.universe,
            strategy=body.strategy,
            strategy_obj=strat_obj,
            initial_capital=body.initial_capital,
            slot_size=body.slot_size,
            max_slots=body.max_slots,
            max_new_buys_per_day=body.max_new_buys_per_day,
            max_deployed_pct=body.max_deployed_pct,
        )
        return _sanitize(res)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/paper-bot/status")
def paper_bot_status(sync: bool = Query(True)) -> dict[str, Any]:
    snap = pb_fetch_github() if sync else pb_load_snapshot(base_dir=_PAPER_BOT_DIR)
    snap["llm_configured"] = is_llm_configured()
    return _sanitize(snap)


@app.post("/paper-bot/run")
def paper_bot_run(body: PaperBotRunBody) -> dict[str, Any]:
    if not _PB_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Paper Bot daily run is already in progress.")
    try:
        snap = pb_run_daily(
            base_dir=_PAPER_BOT_DIR,
            with_gemini=body.with_gemini,
            refresh_universe=body.refresh_universe,
        )
        snap["llm_configured"] = is_llm_configured()
        return _sanitize(snap)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _PB_LOCK.release()


class PaperBotVetoBody(BaseModel):
    symbol: str
    reason: str = "manual veto"
    days: int = Field(7, ge=1, le=365)


@app.post("/paper-bot/veto")
def paper_bot_veto(body: PaperBotVetoBody) -> dict[str, Any]:
    try:
        updated = pb_add_veto(
            symbol=body.symbol,
            reason=body.reason,
            days=body.days,
            base_dir=_PAPER_BOT_DIR,
        )
        return _sanitize({"ok": True, "symbol": normalize_symbol(body.symbol), "active_vetoes": updated})
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/paper-bot/veto/{symbol}")
def paper_bot_remove_veto(symbol: str) -> dict[str, Any]:
    try:
        updated = pb_remove_veto(symbol=symbol, base_dir=_PAPER_BOT_DIR)
        return _sanitize({"ok": True, "symbol": normalize_symbol(symbol), "active_vetoes": updated})
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/paper-bot/reset")
def paper_bot_reset(body: PaperBotResetBody) -> dict[str, Any]:
    if not _PB_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Paper Bot daily run is already in progress.")
    try:
        pb_init_state(
            base_dir=_PAPER_BOT_DIR,
            initial_capital=body.initial_capital,
            slot_size=body.slot_size,
            max_slots=body.max_slots,
            max_deployed_pct=body.max_deployed_pct,
            reset=True,
        )
        snap = pb_load_snapshot(base_dir=_PAPER_BOT_DIR)
        snap["llm_configured"] = is_llm_configured()
        return _sanitize(snap)
    finally:
        _PB_LOCK.release()


# --- Research ---

class ResearchBuildBody(BaseModel):
    universe: Optional[str] = "universe.txt"
    symbols: list[str] = Field(default_factory=list)
    years: float = 5.0
    horizon: int = 60
    target_pct: float = 0.15
    max_dd_pct: float = 0.07
    time_cutoff: Optional[str] = None


class ResearchRuleBody(BaseModel):
    expr: str
    why: str = ""
    split: str = "stock"
    log: bool = False


def _require_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        return load_dataset(_RESEARCH_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Research dataset has not been built yet.") from exc


@app.get("/research/status")
def research_status() -> dict[str, Any]:
    ds_path = _RESEARCH_DIR / "dataset.parquet"
    if not ds_path.exists():
        ds_path = _RESEARCH_DIR / "dataset.pkl"
    has_ds = ds_path.exists()
    meta_clean = None
    base_rates = None
    mtime = None
    if has_ds:
        mtime = datetime.fromtimestamp(ds_path.stat().st_mtime).isoformat(timespec="seconds")
        try:
            _, meta = load_dataset(_RESEARCH_DIR)
            base_rates = meta.get("base_rates")
            meta_clean = {k: v for k, v in meta.items() if k != "bucket_edges"}
        except Exception:
            meta_clean = None
    return _sanitize(
        {
            "has_dataset": has_ds,
            "job": dict(_BUILD_JOB),
            "meta": meta_clean,
            "base_rates": base_rates,
            "dataset_mtime": mtime,
        }
    )


@app.post("/research/build", status_code=202)
def research_build(body: ResearchBuildBody) -> dict[str, Any]:
    with _BUILD_LOCK:
        if _BUILD_JOB.get("status") == "running":
            raise HTTPException(status_code=409, detail="Research dataset build is already running.")
        _BUILD_JOB.update(
            {
                "status": "running",
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "finished_at": None,
                "error": None,
            }
        )

    def _worker() -> None:
        try:
            u_path = (ROOT_DIR / body.universe) if body.universe else None
            build_dataset(
                symbols=body.symbols or None,
                universe_path=u_path,
                years=body.years,
                horizon=body.horizon,
                target_pct=body.target_pct,
                max_dd_pct=body.max_dd_pct,
                time_cutoff=body.time_cutoff,
                out_dir=_RESEARCH_DIR,
            )
            with _BUILD_LOCK:
                _BUILD_JOB.update({"status": "done", "finished_at": datetime.now().isoformat(timespec="seconds")})
        except Exception as exc:
            with _BUILD_LOCK:
                _BUILD_JOB.update(
                    {"status": "error", "finished_at": datetime.now().isoformat(timespec="seconds"), "error": str(exc)}
                )

    threading.Thread(target=_worker, daemon=True).start()
    return _sanitize({"status": "accepted", "job": dict(_BUILD_JOB)})


@app.get("/research/features")
def research_features(split: str = Query("stock")) -> dict[str, Any]:
    if split not in ("stock", "time"):
        raise HTTPException(status_code=422, detail="split must be 'stock' or 'time'")
    ds, meta = _require_dataset()
    rows = feature_summary(ds, split=split, bucket_edges=meta.get("bucket_edges"))
    return _sanitize({"split": split, "features": rows})


@app.get("/research/feature/{name}")
def research_feature_detail(name: str, split: str = Query("stock")) -> dict[str, Any]:
    if split not in ("stock", "time"):
        raise HTTPException(status_code=422, detail="split must be 'stock' or 'time'")
    ds, meta = _require_dataset()
    try:
        res = conditional_rates(ds, name, split=split, bucket_edges=meta.get("bucket_edges"))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _sanitize(res)


@app.post("/research/rule")
def research_rule(body: ResearchRuleBody) -> dict[str, Any]:
    if body.split not in ("stock", "time"):
        raise HTTPException(status_code=422, detail="split must be 'stock' or 'time'")
    ds, _ = _require_dataset()
    try:
        res = test_rule(ds, body.expr, why=body.why, split=body.split, log=body.log, log_path=_RESEARCH_LOG)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _sanitize(res)


@app.get("/research/log")
def research_log() -> dict[str, Any]:
    entries = read_research_log(_RESEARCH_LOG)
    return _sanitize({"entries": entries})


@app.get("/research/trades")
def research_trades() -> dict[str, Any]:
    files = []
    if _BACKTESTS_DIR.exists():
        files = sorted(p.name for p in _BACKTESTS_DIR.glob("trades*.csv"))
    return _sanitize({"files": files})


@app.get("/research/losses")
def research_losses(trades: str = Query(..., description="Trades CSV filename inside backtests/")) -> dict[str, Any]:
    ds, _ = _require_dataset()
    safe_name = Path(trades).name
    t_path = _BACKTESTS_DIR / safe_name
    if not t_path.exists():
        raise HTTPException(status_code=404, detail=f"Trades file '{safe_name}' not found")
    trades_df = pd.read_csv(t_path)
    return _sanitize(loss_taxonomy(trades_df, ds))


# Serve built frontend at / if frontend/dist exists
_FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")