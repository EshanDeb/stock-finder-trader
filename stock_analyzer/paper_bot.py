"""Autonomous daily Rs 10L Paper-Trading Bot (Total Market 751 + local screen + 5 ETF benchmarks).

Architecture:
- Persistent tiny JSON state in `data/paper_bot/` (state.json, nav_history.json, trades.json).
- Runs identically on a local machine or in a free GitHub Actions weekday cron.
- Streams one stock DataFrame at a time so peak RAM stays well below 512 MB free-tier limits.
- Strictly causal: signals evaluated on day t close are queued as pending orders and filled at day t+1 open.
- Sizing: Rs 50,000 normal (APPROVE), Rs 25,000 reduced (REDUCE_SIZE), Rs 0 veto (VETO).
- Hard exits sell 100% (initial 4 ATR stop, 8 ATR trail, close < SMA200, monthly rank > 40).
- Winner cap trim cuts any position > 10% of equity back to 7%.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import Config
from .data import ROOT_DIR, SPLIT_DRIFT_THRESHOLD, _cache_paths, attach_benchmark, fetch_ohlcv, normalize_symbol
from .portfolio_backtest import _prep_stock_frame
from .universe import TOTALMARKET_PATH, fetch_totalmarket_symbols, is_universe_stale, load_universe
from .veto import evaluate_candidate

PAPER_BOT_DIR = ROOT_DIR / "data" / "paper_bot"

BENCHMARK_ETFS: tuple[str, ...] = (
    "MOM30IETF.NS",
    "NIFTYBEES.NS",
    "JUNIORBEES.NS",
    "MIDSMALL.NS",
    "ALPHAETF.NS",
)

DEFAULT_CONFIG: dict[str, Any] = {
    "universe": "totalmarket",
    "years": 2.0,
    "initial_capital": 1_000_000.0,
    "monthly_addition": 50_000.0,
    "slot_sizing": "compounding",
    "buy_order_type": "limit",
    "buy_limit_buffer_pct": 0.0,
    "slot_size": 50_000.0,
    "half_slot_size": 25_000.0,
    "max_slots": 20,
    "max_deployed_pct": 1.0,
    "max_new_buys_per_day": 5,
    "max_entry_rank": 15,
    "exit_rank": 40,
    "min_avg_value_cr": 10.0,
    "near_high_pct": 0.80,
    "init_atr_mult": 4.0,
    "trail_atr_mult": 8.0,
    "trim_above_pct": 0.10,
    "trim_to_pct": 0.07,
    "slippage": 0.001,
    "commission": 0.0015,
    "stcg_tax_rate": 0.20,
    "ltcg_tax_rate": 0.125,
    "benchmarks": list(BENCHMARK_ETFS),
    "strategy": "momentum_12m_local_tm750",
}


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        # Never fall back to the default: the next write would wipe the ledger.
        raise RuntimeError(f"Corrupt or unreadable ledger file: {path}") from exc


def _estimate_net_tax(trades: list[dict[str, Any]], stcg_rate: float = 0.20, ltcg_rate: float = 0.125) -> float:
    """Compute Indian capital-gains tax with proper loss offsetting (net gains only)."""
    net_stcg = 0.0
    net_ltcg = 0.0
    for t in trades:
        if t.get("action") not in ("SELL", "TRIM"):
            continue
        pnl = float(t.get("pnl", 0.0))
        if int(t.get("hold_days", 0)) >= 365:
            net_ltcg += pnl
        else:
            net_stcg += pnl
    if net_stcg < 0:
        # A net short-term loss can also be set off against long-term gains (not the reverse).
        net_ltcg += net_stcg
    return max(0.0, net_stcg) * stcg_rate + max(0.0, net_ltcg) * ltcg_rate


def _paths(base_dir: Path = PAPER_BOT_DIR) -> tuple[Path, Path, Path]:
    return (
        base_dir / "state.json",
        base_dir / "nav_history.json",
        base_dir / "trades.json",
    )


def _vetoes_path(base_dir: Path = PAPER_BOT_DIR) -> Path:
    return base_dir / "vetoes.json"


def load_vetoes(base_dir: Path = PAPER_BOT_DIR) -> dict[str, dict[str, Any]]:
    """Load manual human veto map from `vetoes.json` (read-only by bot, written by UI/user)."""
    vp = _vetoes_path(base_dir)
    if not vp.exists():
        return {}
    data = _read_json(vp, {})
    return data if isinstance(data, dict) else {}


def _active_vetoes(vetoes: dict[str, dict[str, Any]], as_of: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sym, rec in (vetoes or {}).items():
        if not isinstance(rec, dict):
            continue
        until = str(rec.get("until") or "").strip()
        if until and as_of and until < as_of:
            continue
        out[normalize_symbol(sym)] = rec
    return out


def _sync_vetoes_github(
    mutate_fn: Any,
    commit_message: str,
    base_dir: Path = PAPER_BOT_DIR,
    env_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Read/modify/write `data/paper_bot/vetoes.json` via GitHub Contents API if configured, else local disk."""
    import base64
    import urllib.error
    import urllib.request
    from .llm import _read_project_env

    vals = _read_project_env(env_path)
    repo = vals.get("PAPER_BOT_GITHUB_REPO", "").strip().strip("/")
    branch = vals.get("PAPER_BOT_GITHUB_BRANCH", "").strip() or "main"
    token = (vals.get("GITHUB_TOKEN", "") or os.environ.get("GITHUB_TOKEN", "")).strip()

    if not repo:
        cur = load_vetoes(base_dir)
        updated = mutate_fn(dict(cur))
        _atomic_write_json(_vetoes_path(base_dir), updated)
        return updated

    if not token:
        raise RuntimeError(
            "GITHUB_TOKEN is required in .env to save vetoes to GitHub "
            "(create a fine-grained token with Contents: Read & write for this repo only)."
        )

    api_url = f"https://api.github.com/repos/{repo}/contents/data/paper_bot/vetoes.json"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "stock-analyzer-paper-bot",
        "Content-Type": "application/json",
    }

    sha: Optional[str] = None
    cur: dict[str, dict[str, Any]] = {}
    get_req = urllib.request.Request(f"{api_url}?ref={branch}", headers=headers)
    try:
        with urllib.request.urlopen(get_req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            sha = payload.get("sha")
            raw = base64.b64decode(payload.get("content", "")).decode("utf-8")
            parsed = json.loads(raw) if raw.strip() else {}
            if isinstance(parsed, dict):
                cur = parsed
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise RuntimeError(f"GitHub read failed ({exc.code}): {exc.reason}") from exc

    updated = mutate_fn(dict(cur))
    body_obj: dict[str, Any] = {
        "message": commit_message,
        "content": base64.b64encode((json.dumps(updated, indent=2) + "\n").encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if sha:
        body_obj["sha"] = sha
    put_req = urllib.request.Request(
        api_url,
        data=json.dumps(body_obj).encode("utf-8"),
        headers=headers,
        method="PUT",
    )
    try:
        with urllib.request.urlopen(put_req, timeout=15) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GitHub commit failed ({exc.code}): {exc.reason}") from exc
    return updated


def add_veto(
    symbol: str,
    reason: str = "manual veto",
    days: int = 7,
    base_dir: Path = PAPER_BOT_DIR,
    env_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    norm = normalize_symbol(symbol)
    today = datetime.now().date()
    until = (pd.Timestamp(today) + pd.Timedelta(days=max(1, int(days)))).date().isoformat()
    clean_reason = (reason or "manual veto").strip()[:200]

    def _mutate(cur: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        cur[norm] = {"reason": clean_reason, "added_at": today.isoformat(), "until": until}
        return cur

    return _sync_vetoes_github(_mutate, f"veto: skip {norm} ({clean_reason})", base_dir=base_dir, env_path=env_path)


def remove_veto(
    symbol: str,
    base_dir: Path = PAPER_BOT_DIR,
    env_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    norm = normalize_symbol(symbol)

    def _mutate(cur: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        cur.pop(norm, None)
        return cur

    return _sync_vetoes_github(_mutate, f"veto: remove {norm}", base_dir=base_dir, env_path=env_path)


def init_state(
    base_dir: Path = PAPER_BOT_DIR,
    initial_capital: float = 1_000_000.0,
    slot_size: float = 50_000.0,
    max_slots: int = 20,
    max_deployed_pct: float = 1.0,
    reset: bool = False,
) -> dict[str, Any]:
    state_path, nav_path, trades_path = _paths(base_dir)
    if state_path.exists() and not reset:
        return _read_json(state_path, {})

    cfg = dict(DEFAULT_CONFIG)
    cfg["initial_capital"] = float(initial_capital)
    cfg["slot_size"] = float(slot_size)
    cfg["half_slot_size"] = float(slot_size) * 0.5
    cfg["max_slots"] = int(max_slots)
    cfg["max_deployed_pct"] = float(max_deployed_pct)

    state: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "cash": float(initial_capital),
        "total_contributed": float(initial_capital),
        "nav_units": (float(initial_capital) / 100.0) if initial_capital > 0 else 0.0,
        "realized_pnl": 0.0,
        "est_tax_total": 0.0,
        "total_costs": 0.0,
        "last_run_date": None,
        "last_run_at": None,
        "last_universe_size": 0,
        "last_screen_passed": 0,
        "last_universe_source": None,
        "last_market_above_200": None,
        "last_nifty_close": None,
        "last_nifty_sma_200": None,
        "holdings": {},
        "pending_orders": [],
        "benchmark_units": {},
        "last_screen_top": [],
        "last_veto_checks": [],
        "last_run_summary": "Initialized with Rs 10,00,000 paper cash. Run daily job after NSE close to start.",
    }
    _atomic_write_json(state_path, state)
    _atomic_write_json(nav_path, [])
    _atomic_write_json(trades_path, [])
    return state


def load_bot_snapshot(
    base_dir: Path = PAPER_BOT_DIR,
    remote_state: Optional[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = None,
    remote_vetoes: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Return combined UI-friendly snapshot of state, nav history, trades, and vetoes."""
    if remote_state is not None:
        state, nav_history, trades = remote_state
        vetoes = remote_vetoes or {}
    else:
        state_path, nav_path, trades_path = _paths(base_dir)
        if not state_path.exists():
            state = init_state(base_dir=base_dir)
        else:
            state = _read_json(state_path, {})
        nav_history = _read_json(nav_path, [])
        trades = _read_json(trades_path, [])
        vetoes = load_vetoes(base_dir=base_dir)

    cfg = {**DEFAULT_CONFIG, **(state.get("config") or {})}
    init_cap = float(cfg.get("initial_capital", 1_000_000.0))
    total_contributed = float(state.get("total_contributed", init_cap))
    nav_units = float(state.get("nav_units", (init_cap / 100.0) if init_cap > 0 else 0.0))
    max_slots = int(cfg.get("max_slots", 20))
    holdings_dict = state.get("holdings", {})
    invested = sum(float(h.get("qty", 0)) * float(h.get("last_close", h.get("avg_cost", 0))) for h in holdings_dict.values())
    cash = float(state.get("cash", init_cap))
    equity = cash + invested
    unrealized = sum(
        (float(h.get("last_close", h.get("avg_cost", 0))) - float(h.get("avg_cost", 0))) * float(h.get("qty", 0))
        for h in holdings_dict.values()
    )
    nav = (equity / nav_units) if nav_units > 0 else 100.0
    ret_pct = (nav - 100.0) if nav_units > 0 else (((equity / total_contributed) - 1.0) * 100.0 if total_contributed > 0 else 0.0)
    deployed_pct = (invested / equity * 100.0) if equity > 0 else 0.0
    eff_slot_size = (equity / max_slots) if (cfg.get("slot_sizing") == "compounding" and max_slots > 0) else float(cfg.get("slot_size", 50_000.0))

    # Benchmark summary table (unitized time-weighted return matches bot NAV apples-to-apples)
    bench_summary: list[dict[str, Any]] = []
    bu = state.get("benchmark_units", {})
    for sym in cfg.get("benchmarks", list(BENCHMARK_ETFS)):
        rec = bu.get(sym)
        if rec and rec.get("units"):
            val = float(rec["units"]) * float(rec.get("last_price", rec.get("start_price", 0)))
            b_nav_u = float(rec.get("nav_units", (init_cap / 100.0) if init_cap > 0 else 0.0))
            b_ret = ((val / b_nav_u) - 100.0) if b_nav_u > 0 else (((val / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0)
            bench_summary.append(
                {
                    "symbol": sym,
                    "start_price": round(float(rec.get("start_price", 0)), 2),
                    "last_price": round(float(rec.get("last_price", 0)), 2),
                    "value": round(val, 2),
                    "return_pct": round(b_ret, 2),
                }
            )
        else:
            bench_summary.append({"symbol": sym, "start_price": None, "last_price": None, "value": round(total_contributed, 2), "return_pct": 0.0})

    # Enriched holdings list
    holdings_list = []
    for sym, h in holdings_dict.items():
        qty = int(h["qty"])
        last_c = float(h.get("last_close", h["avg_cost"]))
        avg_c = float(h["avg_cost"])
        mv = qty * last_c
        unr = (last_c - avg_c) * qty
        unr_pct = ((last_c / avg_c) - 1.0) * 100.0 if avg_c > 0 else 0.0
        holdings_list.append(
            {
                "symbol": sym,
                "qty": qty,
                "avg_cost": round(avg_c, 2),
                "last_close": round(last_c, 2),
                "market_value": round(mv, 2),
                "weight_pct": round((mv / equity * 100.0) if equity > 0 else 0.0, 2),
                "unrealized_pnl": round(unr, 2),
                "unrealized_pnl_pct": round(unr_pct, 2),
                "entry_date": h.get("entry_date"),
                "initial_stop": round(float(h.get("initial_stop", 0)), 2),
                "trail_stop": round(float(h.get("trail_stop", 0)), 2),
                "effective_stop": round(max(float(h.get("initial_stop", 0)), float(h.get("trail_stop", 0))), 2),
                "rank": h.get("last_rank"),
                "alloc_verdict": h.get("alloc_verdict", "APPROVE"),
            }
        )
    holdings_list.sort(key=lambda r: r["market_value"], reverse=True)

    return {
        "config": cfg,
        "last_run_date": state.get("last_run_date"),
        "last_run_at": state.get("last_run_at"),
        "last_run_summary": state.get("last_run_summary"),
        "last_universe_size": state.get("last_universe_size", 0),
        "last_universe_source": state.get("last_universe_source"),
        "last_screen_passed": state.get("last_screen_passed", 0),
        "last_market_above_200": state.get("last_market_above_200"),
        "last_nifty_close": state.get("last_nifty_close"),
        "last_nifty_sma_200": state.get("last_nifty_sma_200"),
        "equity": round(equity, 2),
        "cash": round(cash, 2),
        "invested": round(invested, 2),
        "total_contributed": round(total_contributed, 2),
        "nav": round(nav, 2),
        "effective_slot_size": round(eff_slot_size, 2),
        "deployed_pct": round(deployed_pct, 1),
        "total_return_pct": round(ret_pct, 2),
        "realized_pnl": round(float(state.get("realized_pnl", 0.0)), 2),
        "unrealized_pnl": round(unrealized, 2),
        "est_tax_total": round(float(state.get("est_tax_total", 0.0)), 2),
        "total_costs": round(float(state.get("total_costs", 0.0)), 2),
        "after_tax_equity": round(equity - float(state.get("est_tax_total", 0.0)), 2),
        "after_tax_return_pct": round((((equity - float(state.get("est_tax_total", 0.0))) / nav_units) - 100.0), 2) if nav_units > 0 else (round(((equity - float(state.get("est_tax_total", 0.0))) / total_contributed - 1.0) * 100.0, 2) if total_contributed > 0 else 0.0),
        "holdings": holdings_list,
        "pending_orders": state.get("pending_orders", []),
        "benchmarks": bench_summary,
        "nav_history": nav_history,
        "trades": list(reversed(trades[-200:])),
        "last_screen_top": state.get("last_screen_top", []),
        "last_veto_checks": state.get("last_veto_checks", []),
        "active_vetoes": [
            {"symbol": sym, **rec}
            for sym, rec in sorted(_active_vetoes(vetoes, state.get("last_run_date") or datetime.now().date().isoformat()).items())
        ],
        "veto_log": list(reversed((state.get("veto_log") or [])[-50:])),
    }


def fetch_github_snapshot(env_path: Path | None = None) -> dict[str, Any]:
    """Fetch Paper Bot ledger JSON directly from GitHub raw URL (no git pull needed).

    Reads PAPER_BOT_GITHUB_REPO (owner/repo), optional PAPER_BOT_GITHUB_BRANCH (default 'main'),
    and optional GITHUB_TOKEN (for private repos) from project .env.
    Falls back cleanly to local disk if unconfigured or unreachable.
    """
    import urllib.request
    from .llm import _read_project_env

    vals = _read_project_env(env_path)
    repo = vals.get("PAPER_BOT_GITHUB_REPO", "").strip().strip("/")
    branch = vals.get("PAPER_BOT_GITHUB_BRANCH", "").strip() or "main"
    token = vals.get("GITHUB_TOKEN", "").strip()

    if not repo:
        snap = load_bot_snapshot()
        snap["sync_source"] = "local"
        snap["sync_note"] = "Local disk (set PAPER_BOT_GITHUB_REPO in .env to auto-fetch from GitHub)"
        return snap

    base_url = f"https://raw.githubusercontent.com/{repo}/{branch}/data/paper_bot"
    headers = {"Cache-Control": "no-cache", "User-Agent": "stock-analyzer-paper-bot"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def _get(filename: str) -> Any:
        req = urllib.request.Request(f"{base_url}/{filename}", headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_live_vetoes() -> dict[str, Any]:
        # GitHub Contents API avoids raw.githubusercontent.com's ~5-minute CDN cache after UI edits.
        if token:
            api_url = f"https://api.github.com/repos/{repo}/contents/data/paper_bot/vetoes.json?ref={branch}"
            api_headers = {
                "Accept": "application/vnd.github.raw+json",
                "Authorization": f"Bearer {token}",
                "User-Agent": "stock-analyzer-paper-bot",
                "Cache-Control": "no-cache",
            }
            req = urllib.request.Request(api_url, headers=api_headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else {}
        data = _get("vetoes.json")
        return data if isinstance(data, dict) else {}

    try:
        state = _get("state.json")
        nav_history = _get("nav_history.json")
        trades = _get("trades.json")
        try:
            vetoes = _get_live_vetoes()
        except Exception:
            vetoes = {}
        snap = load_bot_snapshot(remote_state=(state, nav_history, trades), remote_vetoes=vetoes)
        snap["sync_source"] = f"github:{repo}@{branch}"
        snap["sync_note"] = f"Synced live from {repo} ({branch})"
        return snap
    except Exception as exc:
        snap = load_bot_snapshot()
        snap["sync_source"] = "local_fallback"
        snap["sync_note"] = f"GitHub fetch failed ({exc}); showing local copy."
        return snap


def _compute_stock_snapshot(df: pd.DataFrame, bench_df: Optional[pd.DataFrame], sym: str, years: float) -> Optional[dict[str, Any]]:
    if df is None or len(df) < 260:
        return None
    work = df.sort_index()
    if bench_df is not None and "bench_close" not in work.columns:
        work = attach_benchmark(work, "^NSEI", years=years, bench_df=bench_df)
    p = _prep_stock_frame(work)
    last_idx = p.index[-1]
    last_date = last_idx.date().isoformat() if isinstance(last_idx, pd.Timestamp) else str(last_idx)

    # Strictly causal lower-circuit lock flag in last 10 sessions (O=H=L=C & down >= 4.5%)
    prev_c = p["close"].shift(1)
    ret1 = p["close"] / prev_c - 1.0
    span = (p["high"] - p["low"]).abs()
    is_lc = (span <= 1e-6 * p["close"]) & (ret1 <= -0.045)
    lc_10d = bool(is_lc.tail(10).any())
    lc_today = bool(is_lc.iloc[-1])
    heavy_down_days_10d = int((ret1 <= -0.04).tail(10).sum())

    # 20-day average traded value in Rs Crores
    traded_val = p["close"] * p["volume"]
    avg_val_20_cr = float(traded_val.tail(20).mean() / 1e7) if len(traded_val) >= 20 else 0.0

    def _lv(col: str) -> Optional[float]:
        if col not in p.columns:
            return None
        v = p[col].iloc[-1]
        if pd.isna(v) or not np.isfinite(float(v)):
            return None
        return float(v)

    close = _lv("close")
    open_px = _lv("open")
    if close is None or close <= 0:
        return None

    return {
        "symbol": sym,
        "date": last_date,
        "open": open_px,
        "low": _lv("low"),
        "close": close,
        "sma_200": _lv("sma_200"),
        "atr_20": _lv("atr_20"),
        "ret_126": _lv("ret_126"),
        "ret_252": _lv("ret_252"),
        "rs_252": _lv("rs_252"),
        "high_252": _lv("high_252"),
        "avg_val_20_cr": avg_val_20_cr,
        "lc_10d": lc_10d,
        "lc_today": lc_today,
        "heavy_down_days_10d": heavy_down_days_10d,
    }


def _passes_local_screen(snap: dict[str, Any], cfg: dict[str, Any]) -> bool:
    """Local equivalent of finalized All-NSE Liquid Momentum Chartink screen + no_lc_10d."""
    c = snap["close"]
    s200 = snap["sma_200"]
    h252 = snap["high_252"]
    r126 = snap["ret_126"]
    r252 = snap["ret_252"]
    rs252 = snap["rs_252"]
    if None in (c, s200, h252, r126, r252, rs252):
        return False
    if snap["avg_val_20_cr"] < float(cfg.get("min_avg_value_cr", 10.0)):
        return False
    if snap["lc_10d"]:
        return False
    if c <= float(s200):
        return False
    if c < float(cfg.get("near_high_pct", 0.80)) * float(h252):
        return False
    if float(r126) <= 0.0 or float(r252) <= 0.0 or float(rs252) <= 0.0:
        return False
    return True


def _fetch_one_streamed(
    sym: str,
    years: float,
    price_frames: Optional[dict[str, pd.DataFrame]],
    net_counter: list[int],
    batch_size: int = 10,
    batch_sleep: float = 1.5,
) -> Optional[pd.DataFrame]:
    if price_frames is not None:
        return price_frames.get(sym)
    _, _, meta_path = _cache_paths(sym)
    mtime_before = meta_path.stat().st_mtime if meta_path.exists() else None
    try:
        df = fetch_ohlcv(sym, years=years)
    except Exception:
        return None
    mtime_after = meta_path.stat().st_mtime if meta_path.exists() else None
    if mtime_after is not None and mtime_after != mtime_before:
        net_counter[0] += 1
        if batch_size > 0 and batch_sleep > 0 and net_counter[0] % batch_size == 0:
            time.sleep(batch_sleep)
    return df


def _adjustment_factor(df: Optional[pd.DataFrame], ref_date: Optional[str], ref_close: Any) -> float:
    """How far the data source has re-adjusted history since we recorded `ref_close`.

    Prices are split/bonus adjusted retroactively, so a stored entry price or stop goes stale
    after a corporate action. Returns 1.0 when nothing material changed or it cannot be checked.
    """
    if df is None or not ref_date or not ref_close:
        return 1.0
    ts = pd.Timestamp(ref_date)
    if ts not in df.index:
        return 1.0
    now = float(df["close"].loc[ts])
    if not np.isfinite(now) or now <= 0:
        return 1.0
    factor = now / float(ref_close)
    return factor if abs(factor - 1.0) > SPLIT_DRIFT_THRESHOLD else 1.0


def _rescale_holding(h: dict[str, Any], factor: float) -> None:
    """Restate a holding in the new price basis; total cost is unchanged."""
    h["qty"] = max(1, int(round(int(h["qty"]) / factor)))
    h["avg_cost"] = float(h["cost"]) / h["qty"]
    for key in ("highest_close", "initial_stop", "trail_stop", "last_close"):
        if h.get(key) is not None:
            h[key] = float(h[key]) * factor


def run_daily(
    base_dir: Path = PAPER_BOT_DIR,
    with_gemini: bool = False,
    refresh_universe: bool = True,
    price_frames: Optional[dict[str, pd.DataFrame]] = None,
    bench_frames: Optional[dict[str, pd.DataFrame]] = None,
    nifty_df: Optional[pd.DataFrame] = None,
    veto_fn=None,
    as_of_override: Optional[str] = None,
    batch_sleep: float = 1.5,
    vetoes_override: Optional[dict[str, dict[str, Any]]] = None,
    with_event_briefs: bool = False,
    brief_fn=None,
) -> dict[str, Any]:
    """Execute one idempotent post-close daily cycle for the Rs 10L Paper Bot."""
    state_path, nav_path, trades_path = _paths(base_dir)
    state = init_state(base_dir=base_dir) if not state_path.exists() else _read_json(state_path, {})
    nav_history: list[dict[str, Any]] = _read_json(nav_path, [])
    trades: list[dict[str, Any]] = _read_json(trades_path, [])
    cfg = {**DEFAULT_CONFIG, **(state.get("config") or {})}
    years = float(cfg.get("years", 2.0))
    init_cap = float(cfg.get("initial_capital", 1_000_000.0))
    monthly_addition = float(cfg.get("monthly_addition", 0.0))
    slot_sizing = str(cfg.get("slot_sizing", "compounding"))
    slippage = float(cfg.get("slippage", 0.001))
    commission = float(cfg.get("commission", 0.0015))
    stcg_rate = float(cfg.get("stcg_tax_rate", 0.20))
    ltcg_rate = float(cfg.get("ltcg_tax_rate", 0.125))
    slot_size = float(cfg.get("slot_size", 50_000.0))
    half_slot = float(cfg.get("half_slot_size", 25_000.0))
    max_slots = int(cfg.get("max_slots", 20))
    max_deployed_pct = float(cfg.get("max_deployed_pct", 1.0))
    max_new_buys = int(cfg.get("max_new_buys_per_day", 5))
    max_entry_rank = int(cfg.get("max_entry_rank", 15) or 0)
    exit_rank = int(cfg.get("exit_rank", 40))
    trim_above_pct = float(cfg.get("trim_above_pct", 0.10))
    trim_to_pct = float(cfg.get("trim_to_pct", 0.07))
    buy_order_type = str(cfg.get("buy_order_type", "limit"))
    buy_limit_buffer_pct = float(cfg.get("buy_limit_buffer_pct", 0.0))
    init_atr_mult = float(cfg.get("init_atr_mult", 4.0))
    trail_atr_mult = float(cfg.get("trail_atr_mult", 8.0))

    # 1. Refresh universe weekly (only when live)
    if price_frames is not None:
        universe_syms = list(price_frames.keys())
        universe_source = "injected"
    else:
        if refresh_universe and cfg.get("universe") == "totalmarket" and is_universe_stale(TOTALMARKET_PATH, 7.0):
            try:
                fetch_totalmarket_symbols(TOTALMARKET_PATH)
            except Exception:
                pass
        universe_syms, universe_source = load_universe(cfg.get("universe", "totalmarket"))

    # Always include current holdings & pending orders so exits never miss
    must_have = set(state.get("holdings", {}).keys()) | {o["symbol"] for o in state.get("pending_orders", [])}
    scan_syms = list(dict.fromkeys(list(universe_syms) + sorted(must_have)))

    # 2. Load benchmark Nifty 50 once
    net_counter = [0]
    if nifty_df is None and price_frames is None:
        try:
            nifty_df = fetch_ohlcv("^NSEI", years=years)
        except Exception:
            nifty_df = None
    nifty_close = None
    nifty_sma_200 = None
    mkt_above_200 = None
    if nifty_df is not None and not nifty_df.empty:
        nc = nifty_df["close"].dropna()
        if not nc.empty:
            nifty_close = round(float(nc.iloc[-1]), 2)
        if len(nc) >= 200:
            nifty_sma_200 = round(float(nc.rolling(200).mean().iloc[-1]), 2)
            mkt_above_200 = bool(nifty_close > nifty_sma_200)

    # 3. Stream all stocks one-by-one (<50 MB RAM!)
    snaps: dict[str, dict[str, Any]] = {}
    factors: dict[str, float] = {}
    held = state.get("holdings", {})
    for sym in scan_syms:
        df = _fetch_one_streamed(sym, years, price_frames, net_counter, batch_sleep=batch_sleep)
        if df is None or df.empty:
            continue
        snap = _compute_stock_snapshot(df, nifty_df, sym, years)
        if snap is not None:
            snaps[sym] = snap
        if sym in held:
            h = held[sym]
            factor = _adjustment_factor(df, h.get("ref_date") or state.get("last_run_date"), h.get("ref_close") or h.get("last_close"))
            if factor != 1.0:
                factors[sym] = factor

    # The session being processed is the latest bar of most stocks. The index feed can lag
    # the stock feed, so it is not used to date the run.
    date_counts = Counter(sn["date"] for sn in snaps.values())
    as_of = as_of_override or (max(date_counts, key=lambda d: (date_counts[d], d)) if date_counts else "")
    if not as_of:
        raise RuntimeError("No valid market data available to run Paper Bot.")
    last_run = state.get("last_run_date")
    if last_run and as_of < last_run:
        raise RuntimeError(f"Market data ({as_of}) is older than the last run ({last_run}); ledger left untouched.")
    fresh = {s for s, sn in snaps.items() if sn["date"] == as_of}
    min_coverage = float(cfg.get("min_coverage", 0.8))
    if len(fresh) < min_coverage * len(snaps):
        raise RuntimeError(
            f"Only {len(fresh)}/{len(snaps)} stocks have a {as_of} bar; ledger left untouched. Re-run later."
        )
    if nifty_df is not None and not nifty_df.empty:
        nc = nifty_df["close"].loc[:pd.Timestamp(as_of)].dropna()
        if len(nc) >= 200:
            nifty_close = round(float(nc.iloc[-1]), 2)
            nifty_sma_200 = round(float(nc.rolling(200).mean().iloc[-1]), 2)
            mkt_above_200 = bool(nifty_close > nifty_sma_200)

    # 4. Execute pending orders queued on an earlier trading day at today's real open
    holdings: dict[str, dict[str, Any]] = state.get("holdings", {})
    cash = float(state.get("cash", init_cap))
    realized_pnl = float(state.get("realized_pnl", 0.0))
    est_tax_total = float(state.get("est_tax_total", 0.0))
    total_costs = float(state.get("total_costs", 0.0))

    adjusted: list[str] = []
    for sym, factor in factors.items():
        _rescale_holding(holdings[sym], factor)
        holdings[sym]["ref_date"] = None  # re-anchored when marked below
        adjusted.append(f"{sym} x{factor:.4g}")
    for order in state.get("pending_orders", []):
        if order["symbol"] in factors and order.get("qty"):
            order["qty"] = int(round(int(order["qty"]) / factors[order["symbol"]]))

    raw_vetoes = vetoes_override if vetoes_override is not None else load_vetoes(base_dir=base_dir)
    active_vetoes = _active_vetoes(raw_vetoes, as_of)
    veto_log: list[dict[str, Any]] = list(state.get("veto_log") or [])
    limit_missed: list[str] = []
    vetoed_today: list[str] = []

    remaining_pending: list[dict[str, Any]] = []
    filled_today: list[str] = []
    for order in state.get("pending_orders", []):
        if order.get("signal_date", "") >= as_of:
            remaining_pending.append(order)
            continue
        sym = order["symbol"]
        snap = snaps.get(sym)
        if sym not in fresh or snap.get("open") is None or snap["open"] <= 0:
            # No bar for this session: never fill at an old price. Exits wait, buys lapse.
            if order["action"] != "BUY":
                remaining_pending.append(order)
            continue
        op = float(snap["open"])
        act = order["action"]

        if act == "SELL" and sym in holdings:
            h = holdings.pop(sym)
            qty = int(h["qty"])
            fill_p = op * (1.0 - slippage)
            gross = qty * fill_p
            fee = gross * commission
            net = gross - fee
            slip_cost = qty * op * slippage
            pnl = net - float(h["cost"])
            hold_days = max(0, (pd.Timestamp(as_of) - pd.Timestamp(h["entry_date"])).days) if h.get("entry_date") else 0
            tax_rate = ltcg_rate if hold_days >= 365 else stcg_rate
            tax = max(0.0, pnl) * tax_rate
            cash += net
            realized_pnl += pnl
            est_tax_total += tax
            total_costs += fee + slip_cost
            trades.append(
                {
                    "date": as_of,
                    "action": "SELL",
                    "symbol": sym,
                    "qty": qty,
                    "price": round(fill_p, 2),
                    "gross": round(gross, 2),
                    "costs": round(fee + slip_cost, 2),
                    "net": round(net, 2),
                    "pnl": round(pnl, 2),
                    "pnl_pct": round((pnl / float(h["cost"]) * 100.0) if h["cost"] else 0.0, 2),
                    "hold_days": hold_days,
                    "reason": order.get("reason", "exit"),
                    "verdict": h.get("alloc_verdict", "APPROVE"),
                    "est_tax": round(tax, 2),
                }
            )
            filled_today.append(f"SELL {sym} x{qty}")

        elif act == "TRIM" and sym in holdings:
            h = holdings[sym]
            fill_p = op * (1.0 - slippage)
            qty_trim = min(int(order.get("qty", 0)), int(h["qty"]) - 1)
            if qty_trim >= 1:
                gross = qty_trim * fill_p
                fee = gross * commission
                net = gross - fee
                slip_cost = qty_trim * op * slippage
                frac = qty_trim / int(h["qty"])
                cost_slice = float(h["cost"]) * frac
                pnl = net - cost_slice
                hold_days = max(0, (pd.Timestamp(as_of) - pd.Timestamp(h["entry_date"])).days) if h.get("entry_date") else 0
                tax = max(0.0, pnl) * (ltcg_rate if hold_days >= 365 else stcg_rate)
                h["qty"] = int(h["qty"]) - qty_trim
                h["cost"] = float(h["cost"]) - cost_slice
                cash += net
                realized_pnl += pnl
                est_tax_total += tax
                total_costs += fee + slip_cost
                trades.append(
                    {
                        "date": as_of,
                        "action": "TRIM",
                        "symbol": sym,
                        "qty": qty_trim,
                        "price": round(fill_p, 2),
                        "gross": round(gross, 2),
                        "costs": round(fee + slip_cost, 2),
                        "net": round(net, 2),
                        "pnl": round(pnl, 2),
                        "pnl_pct": round((pnl / cost_slice * 100.0) if cost_slice else 0.0, 2),
                        "hold_days": hold_days,
                        "reason": order.get("reason", "cap_trim"),
                        "verdict": h.get("alloc_verdict", "APPROVE"),
                        "est_tax": round(tax, 2),
                    }
                )
                filled_today.append(f"TRIM {sym} x{qty_trim}")

        elif act == "BUY" and sym not in holdings:
            if sym in active_vetoes:
                reason = str(active_vetoes[sym].get("reason") or "manual veto")
                veto_log.append(
                    {
                        "date": as_of,
                        "symbol": sym,
                        "skip_price": round(op, 2),
                        "limit_price": round(float(order.get("limit_price") or order.get("est_price") or op), 2),
                        "last_close": round(float(snap["close"]), 2),
                        "return_since_pct": round(((float(snap["close"]) / op) - 1.0) * 100.0, 2) if op > 0 else 0.0,
                        "reason": reason,
                    }
                )
                vetoed_today.append(sym)
                continue
            if snap.get("lc_today"):
                continue  # skip filling into a locked lower circuit
            limit_p = float(order.get("limit_price") or order.get("est_price") or 0.0)
            if buy_order_type == "limit" and limit_p > 0:
                low_px = snap.get("low")
                if low_px is None or float(low_px) > limit_p:
                    limit_missed.append(sym)
                    continue  # limit/GTT price was not reached today — do not chase!
                fill_p = min(op, limit_p)
                slip_cost = 0.0
            else:
                fill_p = op * (1.0 + slippage)
                slip_cost = 0.0  # updated after qty computed
            budget = min(float(order.get("budget", slot_size)), cash)
            qty = int(budget / (fill_p * (1.0 + commission)))
            if qty < 1:
                continue
            gross = qty * fill_p
            fee = gross * commission
            cost = gross + fee
            if buy_order_type != "limit" or limit_p <= 0:
                slip_cost = qty * op * slippage
            if cost > cash + 1e-6:
                continue
            cash -= cost
            total_costs += fee + slip_cost
            av = snap.get("atr_20")
            init_stop = max(0.01, fill_p - init_atr_mult * float(av)) if av is not None else fill_p * 0.85
            holdings[sym] = {
                "qty": qty,
                "avg_cost": cost / qty,
                "cost": cost,
                "entry_date": as_of,
                "highest_close": fill_p,
                "initial_stop": init_stop,
                "trail_stop": init_stop,
                "last_close": float(snap["close"]),
                "ref_date": as_of,
                "ref_close": float(snap["close"]),
                "alloc_verdict": order.get("alloc_verdict", "APPROVE"),
                "last_rank": order.get("rank"),
            }
            trades.append(
                {
                    "date": as_of,
                    "action": "BUY",
                    "symbol": sym,
                    "qty": qty,
                    "price": round(fill_p, 2),
                    "gross": round(gross, 2),
                    "costs": round(fee + slip_cost, 2),
                    "net": round(-cost, 2),
                    "pnl": 0.0,
                    "pnl_pct": 0.0,
                    "hold_days": 0,
                    "reason": order.get("reason", "momentum_12m"),
                    "verdict": order.get("alloc_verdict", "APPROVE"),
                    "est_tax": 0.0,
                }
            )
            filled_today.append(f"BUY {sym} x{qty}")

    # 5. Rank eligible universe by 12M return (for exit_rank & buy selection)
    scores = {s: float(sn["ret_252"]) for s, sn in snaps.items() if s in fresh and sn.get("ret_252") is not None}
    ranked = sorted(scores.keys(), key=lambda s: scores[s], reverse=True)
    rank_map = {s: i + 1 for i, s in enumerate(ranked)}

    # 6. Mark holdings & ratchet monotonic trailing stops
    for sym, h in holdings.items():
        if sym not in fresh:
            continue
        snap = snaps[sym]
        c = float(snap["close"])
        h["last_close"] = c
        h["ref_date"], h["ref_close"] = as_of, c
        h["last_rank"] = rank_map.get(sym)
        if c > float(h.get("highest_close", c)):
            h["highest_close"] = c
        av = snap.get("atr_20")
        if av is not None:
            cand_trail = float(h["highest_close"]) - trail_atr_mult * float(av)
            if cand_trail > float(h.get("trail_stop", 0.0)):
                h["trail_stop"] = cand_trail

    invested = sum(int(h["qty"]) * float(h.get("last_close", h["avg_cost"])) for h in holdings.values())
    total_equity = cash + invested
    total_contributed = float(state.get("total_contributed", init_cap))
    nav_units = float(state.get("nav_units", (init_cap / 100.0) if init_cap > 0 else 0.0))

    # 7. Queue next-day exits & trims (evaluated at today's close)
    is_month_rebal = (
        state.get("last_run_date") is None
        or str(as_of)[:7] != str(state.get("last_run_date"))[:7]
    )
    # Scheduled monthly SIP deposit (only on first run of a new month after initial month!)
    sip_deposited = 0.0
    if (
        monthly_addition > 0
        and state.get("last_run_date") is not None
        and str(as_of)[:7] != str(state.get("last_run_date"))[:7]
    ):
        prev_nav = (total_equity / nav_units) if nav_units > 0 else 100.0
        cash += monthly_addition
        nav_units += monthly_addition / prev_nav
        total_contributed += monthly_addition
        total_equity = cash + invested
        sip_deposited = monthly_addition

    # Dynamic % slot sizing (e.g. equity / 20 = 5% of current portfolio)
    if slot_sizing == "compounding" and max_slots > 0 and total_equity > 0:
        slot_size = total_equity / max_slots
        half_slot = 0.5 * slot_size
    new_pending = list(remaining_pending)
    queued_syms = {o["symbol"] for o in new_pending}
    exited_today_syms: set[str] = set()

    for sym, h in holdings.items():
        if sym in queued_syms or sym not in fresh:
            continue
        snap = snaps[sym]
        c = float(snap["close"])
        rk = rank_map.get(sym, 10_000)
        reason = None
        if c < float(h.get("initial_stop", 0.0)):
            reason = "initial_stop"
        elif c < float(h.get("trail_stop", 0.0)):
            reason = "chandelier_trail"
        elif snap.get("sma_200") is not None and c < float(snap["sma_200"]):
            reason = "below_sma200"
        elif is_month_rebal and rk > exit_rank:
            reason = f"rank_exit (#{rk} > {exit_rank})"

        if reason:
            new_pending.append(
                {
                    "action": "SELL",
                    "symbol": sym,
                    "signal_date": as_of,
                    "qty": int(h["qty"]),
                    "est_price": round(c, 2),
                    "reason": reason,
                    "rank": rk if rk < 10_000 else None,
                    "alloc_verdict": h.get("alloc_verdict", "APPROVE"),
                }
            )
            queued_syms.add(sym)
            exited_today_syms.add(sym)
        elif total_equity > 0 and (int(h["qty"]) * c) > trim_above_pct * total_equity:
            excess = (int(h["qty"]) * c) - (trim_to_pct * total_equity)
            qty_trim = int(excess / c) if c > 0 else 0
            if 1 <= qty_trim < int(h["qty"]):
                new_pending.append(
                    {
                        "action": "TRIM",
                        "symbol": sym,
                        "signal_date": as_of,
                        "qty": qty_trim,
                        "est_price": round(c, 2),
                        "reason": f"cap_trim >{trim_above_pct * 100:.0f}% -> {trim_to_pct * 100:.0f}%",
                        "rank": rk if rk < 10_000 else None,
                        "alloc_verdict": h.get("alloc_verdict", "APPROVE"),
                    }
                )
                queued_syms.add(sym)

    # 8. Queue next-day BUY orders from local screen (respecting cash, max_deployed_pct & max_slots)
    passing_ranked = [s for s in ranked if _passes_local_screen(snaps[s], cfg)]
    pending_buy_budget = sum(float(o.get("budget", 0)) for o in new_pending if o["action"] == "BUY")
    deployable_cap = max(0.0, total_equity * max_deployed_pct - invested - pending_buy_budget)
    avail_cash = min(cash - pending_buy_budget, deployable_cap)
    active_slots = len([s for s in holdings if s not in exited_today_syms]) + len(
        [o for o in new_pending if o["action"] == "BUY"]
    )
    free_slots = max(0, max_slots - active_slots)

    veto_checks: list[dict[str, Any]] = []
    # Count BUY orders already queued for this exact bar so holiday/same-day re-runs never bypass max_new_buys_per_day
    buys_queued = len([o for o in new_pending if o["action"] == "BUY" and o.get("signal_date") == as_of])
    eval_fn = veto_fn or evaluate_candidate

    for sym in passing_ranked:
        if free_slots <= 0 or buys_queued >= max_new_buys or avail_cash < half_slot:
            break
        if max_entry_rank > 0 and rank_map.get(sym, 10_000) > max_entry_rank:
            break
        if sym in holdings or sym in queued_syms or sym in active_vetoes:
            continue
        sn = snaps[sym]
        c = float(sn["close"])
        av = sn.get("atr_20")
        stop_ref = max(0.01, c - init_atr_mult * float(av)) if av is not None else c * 0.85
        stop_risk_pct = ((c - stop_ref) / c) * 100.0 if c > 0 else None
        pct_from_high = ((c / float(sn["high_252"])) - 1.0) * 100.0 if sn.get("high_252") else None

        verdict = "APPROVE"
        mult = 1.0
        veto_note = ""
        if with_gemini:
            v = eval_fn(
                symbol=sym,
                close=c,
                ret_252_pct=(float(sn["ret_252"]) * 100.0) if sn.get("ret_252") is not None else None,
                rs_252_pct=(float(sn["rs_252"]) * 100.0) if sn.get("rs_252") is not None else None,
                pct_from_high=pct_from_high,
                stop_risk_pct=stop_risk_pct,
                avg_value_cr=sn.get("avg_val_20_cr"),
            )
            veto_checks.append(v)
            verdict = v.get("verdict", "APPROVE")
            mult = float(v.get("multiplier", 1.0))
            veto_note = v.get("summary", "")
            if verdict == "VETO" or mult <= 0.0:
                continue

        target_budget = slot_size * mult
        budget = min(target_budget, avail_cash)
        if budget < half_slot:
            continue
        rk = rank_map.get(sym)
        reason = f"rank #{rk} (12M {sn['ret_252']*100:.1f}%, RS {sn['rs_252']*100:.1f}%)"
        if with_gemini and veto_note:
            reason += f" | Gemini: {verdict}"
        limit_px = round(c * (1.0 + buy_limit_buffer_pct), 2)
        order_rec: dict[str, Any] = {
            "action": "BUY",
            "symbol": sym,
            "signal_date": as_of,
            "budget": round(budget, 2),
            "est_price": round(c, 2),
            "limit_price": limit_px,
            "est_qty": int(budget / limit_px) if limit_px > 0 else 0,
            "stop_ref": round(stop_ref, 2),
            "reason": reason,
            "rank": rk,
            "alloc_verdict": verdict,
        }
        if with_event_briefs:
            try:
                from .event_brief import build_event_brief

                bfn = brief_fn or build_event_brief
                s200 = sn.get("sma_200")
                ext_s200 = ((c / float(s200)) - 1.0) * 100.0 if (s200 and float(s200) > 0) else None
                order_rec["event_brief"] = bfn(
                    symbol=sym,
                    close=c,
                    ret_252_pct=(float(sn["ret_252"]) * 100.0) if sn.get("ret_252") is not None else None,
                    rs_252_pct=(float(sn["rs_252"]) * 100.0) if sn.get("rs_252") is not None else None,
                    pct_from_high=pct_from_high,
                    stop_risk_pct=stop_risk_pct,
                    avg_value_cr=sn.get("avg_val_20_cr"),
                    ext_sma200_pct=ext_s200,
                    heavy_down_days_10d=int(sn.get("heavy_down_days_10d", 0)),
                    as_of=as_of,
                    use_llm=True,
                )
            except Exception:
                pass
        new_pending.append(order_rec)
        avail_cash -= budget
        free_slots -= 1
        buys_queued += 1
        queued_syms.add(sym)

    # 9. Update all 5 ETF benchmarks (identical start corpus + matching monthly SIP deposits)
    bench_units: dict[str, dict[str, float]] = state.get("benchmark_units", {})
    bench_row: dict[str, float] = {}
    for etf in cfg.get("benchmarks", list(BENCHMARK_ETFS)):
        bdf = bench_frames.get(etf) if bench_frames is not None else _fetch_one_streamed(etf, years, None, net_counter, batch_sleep=0.0)
        if bdf is None or bdf.empty:
            continue
        bc = bdf["close"].dropna()
        if bc.empty:
            continue
        px = float(bc.iloc[-1])
        bar_date = bc.index[-1].date().isoformat()
        rec = bench_units.get(etf)
        if rec is None:
            if px <= 0:
                continue
            rec = bench_units[etf] = {
                "units": init_cap / px,
                "start_price": px,
                "contrib": init_cap,
                "nav_units": (init_cap / 100.0) if init_cap > 0 else 0.0,
            }
        else:
            factor = _adjustment_factor(bdf, rec.get("ref_date") or last_run, rec.get("ref_close") or rec.get("last_price"))
            rec["units"] = float(rec["units"]) / factor
            rec["start_price"] = float(rec["start_price"]) * factor
            rec.setdefault("contrib", init_cap)
            rec.setdefault("nav_units", (init_cap / 100.0) if init_cap > 0 else 0.0)
            if sip_deposited > 0 and px > 0:
                etf_val_pre = float(rec["units"]) * px
                etf_prev_nav = (etf_val_pre / float(rec["nav_units"])) if float(rec["nav_units"]) > 0 else 100.0
                rec["units"] = float(rec["units"]) + sip_deposited / px
                rec["nav_units"] = float(rec["nav_units"]) + sip_deposited / etf_prev_nav
                rec["contrib"] = float(rec["contrib"]) + sip_deposited
        rec.update({"last_price": px, "ref_date": bar_date, "ref_close": px})
        bench_row[etf] = round(float(bench_units[etf]["units"]) * px, 2)

    # 10. Append/update today's NAV row (idempotent for same date; deposit-proof unitized return)
    nav_now = (total_equity / nav_units) if nav_units > 0 else 100.0
    bot_ret_pct = (nav_now - 100.0) if nav_units > 0 else (((total_equity / total_contributed) - 1.0) * 100.0 if total_contributed > 0 else 0.0)
    nav_row = {
        "date": as_of,
        "bot_equity": round(total_equity, 2),
        "bot_nav": round(nav_now, 2),
        "bot_cash": round(cash, 2),
        "bot_invested": round(invested, 2),
        "bot_ret_pct": round(bot_ret_pct, 2),
        "bot_open_count": len(holdings),
        "benchmarks": bench_row,
    }
    if nav_history and nav_history[-1].get("date") == as_of:
        nav_history[-1] = nav_row
    else:
        nav_history.append(nav_row)

    # Save top 25 screened candidates for UI visibility
    screen_top = []
    for sym in passing_ranked[:25]:
        sn = snaps[sym]
        c = float(sn["close"])
        av = sn.get("atr_20")
        stop_ref = max(0.01, c - init_atr_mult * float(av)) if av is not None else None
        pct_from_high = ((c / float(sn["high_252"])) - 1.0) * 100.0 if sn.get("high_252") else None
        screen_top.append(
            {
                "rank": rank_map[sym],
                "symbol": sym,
                "close": round(c, 2),
                "ret_252_pct": round(float(sn["ret_252"]) * 100.0, 1),
                "rs_252_pct": round(float(sn["rs_252"]) * 100.0, 1),
                "ret_126_pct": round(float(sn["ret_126"]) * 100.0, 1),
                "pct_from_high": round(pct_from_high, 1) if pct_from_high is not None else None,
                "avg_val_20_cr": round(float(sn["avg_val_20_cr"]), 1),
                "stop_ref": round(stop_ref, 2) if stop_ref is not None else None,
                "held": sym in holdings,
            }
        )

    # Update live mark-to-market shadow returns on previously vetoed buys
    for vrec in veto_log:
        v_sym = vrec.get("symbol")
        v_skip = float(vrec.get("skip_price") or 0.0)
        if v_sym in fresh and v_skip > 0:
            v_close = float(snaps[v_sym]["close"])
            vrec["last_close"] = round(v_close, 2)
            vrec["return_since_pct"] = round(((v_close / v_skip) - 1.0) * 100.0, 2)

    est_tax_total = _estimate_net_tax(trades, stcg_rate, ltcg_rate)
    state.update(
        {
            "config": cfg,
            "cash": round(cash, 2),
            "total_contributed": round(total_contributed, 2),
            "nav_units": round(nav_units, 6),
            "realized_pnl": round(realized_pnl, 2),
            "est_tax_total": round(est_tax_total, 2),
            "total_costs": round(total_costs, 2),
            "last_run_date": as_of,
            "last_run_at": datetime.now().isoformat(timespec="seconds"),
            "last_universe_size": len(snaps),
            "last_universe_source": universe_source,
            "last_screen_passed": len(passing_ranked),
            "last_market_above_200": mkt_above_200,
            "last_nifty_close": nifty_close,
            "last_nifty_sma_200": nifty_sma_200,
            "holdings": holdings,
            "pending_orders": new_pending,
            "benchmark_units": bench_units,
            "last_screen_top": screen_top,
            "last_veto_checks": veto_checks,
            "veto_log": veto_log[-200:],
            "last_run_summary": (
                f"As of {as_of}: scanned {len(snaps)} stocks ({len(passing_ranked)} passed screen) | "
                f"filled {len(filled_today)} order(s), queued {len(new_pending)} for next open"
                + (f" | vetoed: {', '.join(vetoed_today)}" if vetoed_today else "")
                + (f" | limit missed: {', '.join(limit_missed)}" if limit_missed else "")
                + (f" | SIP +₹{round(sip_deposited):,}" if sip_deposited > 0 else "")
                + (" (Gemini veto ON)" if with_gemini else "")
                + (f" | price-adjusted: {', '.join(adjusted)}" if adjusted else "")
                + (f" | NO DATA for held: {', '.join(sorted(set(holdings) - fresh))}" if set(holdings) - fresh else "")
            ),
        }
    )

    _atomic_write_json(state_path, state)
    _atomic_write_json(nav_path, nav_history)
    _atomic_write_json(trades_path, trades)
    return load_bot_snapshot(base_dir=base_dir)


def _load_cached_df(sym: str) -> Optional[pd.DataFrame]:
    pq, pkl, _ = _cache_paths(sym)
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception:
            pass
    if pkl.exists():
        try:
            return pd.read_pickle(pkl)
        except Exception:
            pass
    return None


def replay_paper_bot(
    months: int = 3,
    universe: str = "totalmarket",
    initial_capital: float = 1_000_000.0,
    slot_size: float = 50_000.0,
    max_slots: int = 20,
    max_new_buys_per_day: int = 5,
    max_deployed_pct: float = 1.0,
    min_avg_value_cr: float = 10.0,
    near_high_pct: float = 0.80,
    exit_rank: int = 40,
    init_atr_mult: float = 4.0,
    trail_atr_mult: Optional[float] = 8.0,
    trim_above_pct: float = 0.10,
    trim_to_pct: float = 0.07,
    slippage: float = 0.001,
    commission: float = 0.0015,
    stcg_tax_rate: float = 0.20,
    ltcg_tax_rate: float = 0.125,
    sma200_exit_mode: str = "daily",
    strategy: str = "momentum_12m",
    strategy_obj: Optional[Any] = None,
    price_frames: Optional[dict[str, pd.DataFrame]] = None,
    bench_frames: Optional[dict[str, pd.DataFrame]] = None,
    nifty_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Strictly causal historical replay of the exact daily Paper Bot over the cached universe.

    Computes all indicators once into numpy arrays (so day t only ever reads index t, and signals
    queued at day t close fill at day t+1 open). Runs 751 stocks x 1Y in ~2-4 seconds locally.
    """
    if price_frames is not None:
        raw_syms = list(price_frames.keys())
        universe_source = "injected"
    else:
        raw_syms, universe_source = load_universe(universe)
    if nifty_df is None and price_frames is None:
        nifty_df = _load_cached_df("^NSEI")

    use_custom = strategy_obj is not None and strategy != "momentum_12m"
    if use_custom:
        from .strategies import CustomStrategy
        from .strategies.custom import eval_rule_series
        init_atr_mult = float(getattr(strategy_obj, "stop_atr_mult", init_atr_mult))
        raw_trail = getattr(strategy_obj, "trail_atr_mult", None)
        trail_atr_mult = float(raw_trail) if raw_trail is not None else None

    prepped: dict[str, pd.DataFrame] = {}
    for sym in raw_syms:
        df = price_frames.get(sym) if price_frames is not None else _load_cached_df(sym)
        if df is None or len(df) < 260:
            continue
        work = df.sort_index()
        if nifty_df is not None and "bench_close" not in work.columns:
            work = attach_benchmark(work, "^NSEI", years=10.0, bench_df=nifty_df)
        p = _prep_stock_frame(work)
        prev_c = p["close"].shift(1)
        ret1 = p["close"] / prev_c - 1.0
        span = (p["high"] - p["low"]).abs()
        is_lc = (span <= 1e-6 * p["close"]) & (ret1 <= -0.045)
        p["lc_today"] = is_lc.fillna(False).astype(bool)
        p["lc_10d"] = is_lc.rolling(10, min_periods=1).max().fillna(0).astype(bool)
        p["avg_val_20_cr"] = (p["close"] * p["volume"]).rolling(20, min_periods=20).mean() / 1e7
        if use_custom and strategy_obj is not None:
            from .strategies import CustomStrategy
            from .strategies.custom import eval_rule_series
            ind = strategy_obj.indicators(work)
            if isinstance(strategy_obj, CustomStrategy):
                ent = eval_rule_series(ind, strategy_obj.spec.entry).reindex(p.index).fillna(False).astype(bool)
                ex = (
                    eval_rule_series(ind, strategy_obj.spec.exit).reindex(p.index).fillna(False).astype(bool)
                    if strategy_obj.spec.exit is not None
                    else pd.Series(False, index=p.index, dtype=bool)
                )
            elif strategy_obj.key == "golden_cross":
                ent = (ind["sma_mid"] > ind["sma_long"]).reindex(p.index).fillna(False).astype(bool)
                ex = (ind["sma_mid"] < ind["sma_long"]).reindex(p.index).fillna(False).astype(bool)
            elif strategy_obj.key == "turtle":
                ent = (ind["close"] > ind["dc_entry_high"]).reindex(p.index).fillna(False).astype(bool)
                ex = (ind["close"] < ind["dc_exit_low"]).reindex(p.index).fillna(False).astype(bool)
            elif strategy_obj.key == "connors_rsi2":
                ent = ((ind["close"] > ind["sma_long"]) & (ind["rsi2"] < 10.0)).reindex(p.index).fillna(False).astype(bool)
                ex = (ind["close"] > ind["sma_exit"]).reindex(p.index).fillna(False).astype(bool)
            elif strategy_obj.key == "weekly_fractals":
                fl, fh = ind["w_frac_low"], ind["w_frac_high"]
                ent = ((ind["close"] > ind["sma_long"]) & (ind["low"] <= 1.02 * fl) & (ind["close"] >= 0.97 * fl) & (fh > 1.08 * ind["close"])).reindex(p.index).fillna(False).astype(bool)
                ex = (ind["high"] >= fh).reindex(p.index).fillna(False).astype(bool)
            else:
                ma_ok = (ind["close"] > ind["sma_short"]) & (ind["sma_short"] > ind["sma_mid"]) & (ind["sma_mid"] > ind["sma_long"])
                ent = (ma_ok & (ind["close"] > ind["prior_high"])).reindex(p.index).fillna(False).astype(bool)
                ex = (ind["close"] < ind["chandelier"]).reindex(p.index).fillna(False).astype(bool)
            p["_strat_entry"] = ent
            p["_strat_exit"] = ex
        prepped[sym] = p

    if not prepped:
        raise ValueError("No cached symbols with >= 260 bars available for Paper Bot replay.")

    all_dates = sorted({ts for df in prepped.values() for ts in df.index})
    end_ts = all_dates[-1]
    target_start = end_ts - pd.DateOffset(months=max(1, int(months)))
    sim_dates = [d for d in all_dates if d >= target_start]
    if len(sim_dates) < 5:
        raise ValueError("Insufficient cached bars for requested replay period.")

    n_days = len(sim_dates)
    sym_list = list(prepped.keys())
    date_strs = [ts.date().isoformat() for ts in sim_dates]

    f_cols = ("open", "close", "sma_50", "sma_100", "sma_200", "atr_20", "ret_126", "ret_252", "rs_126", "rs_252", "high_252", "avg_val_20_cr")
    arr: dict[str, dict[str, np.ndarray]] = {c: {} for c in f_cols}
    arr_lc10: dict[str, np.ndarray] = {}
    arr_lct: dict[str, np.ndarray] = {}
    arr_sent: dict[str, np.ndarray] = {}
    arr_sex: dict[str, np.ndarray] = {}
    for sym, df in prepped.items():
        al = df.reindex(sim_dates)
        for c in f_cols:
            arr[c][sym] = al[c].to_numpy(dtype=float, na_value=np.nan)
        arr_lc10[sym] = al["lc_10d"].fillna(False).to_numpy(dtype=bool)
        arr_lct[sym] = al["lc_today"].fillna(False).to_numpy(dtype=bool)
        if use_custom:
            arr_sent[sym] = al["_strat_entry"].fillna(False).to_numpy(dtype=bool)
            arr_sex[sym] = al["_strat_exit"].fillna(False).to_numpy(dtype=bool)
    # Free full DataFrames before simulation loop
    prepped.clear()

    # Load benchmark ETF closes aligned to sim_dates
    bench_aligned: dict[str, np.ndarray] = {}
    bench_units: dict[str, float] = {}
    for etf in BENCHMARK_ETFS:
        bdf = bench_frames.get(etf) if bench_frames is not None else _load_cached_df(etf)
        if bdf is None or bdf.empty:
            continue
        bc = bdf["close"].sort_index().reindex(sim_dates, method="ffill").to_numpy(dtype=float, na_value=np.nan)
        valid_i = np.flatnonzero(np.isfinite(bc))
        if len(valid_i) >= 1 and bc[valid_i[0]] > 0:
            bench_aligned[etf] = bc
            bench_units[etf] = initial_capital / float(bc[valid_i[0]])

    arr_o, arr_c, arr_s200, arr_a = arr["open"], arr["close"], arr["sma_200"], arr["atr_20"]
    arr_r126, arr_r252, arr_rs252, arr_h252, arr_val = (
        arr["ret_126"], arr["ret_252"], arr["rs_252"], arr["high_252"], arr["avg_val_20_cr"]
    )
    _isf = np.isfinite
    half_slot = slot_size * 0.5

    cash = float(initial_capital)
    realized_pnl = 0.0
    est_tax_total = 0.0
    total_costs = 0.0
    holdings: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    nav_history: list[dict[str, Any]] = []
    peak_eq = float(initial_capital)
    max_dd = 0.0

    for idx in range(n_days):
        ts = sim_dates[idx]
        d_str = date_strs[idx]

        # 1. Execute orders queued on previous close at today's open
        for o in pending:
            sym = o["symbol"]
            op = arr_o[sym][idx]
            if not _isf(op) or op <= 0:
                continue
            op_f = float(op)
            act = o["action"]
            if act == "SELL" and sym in holdings:
                h = holdings.pop(sym)
                qty = int(h["qty"])
                fp = op_f * (1.0 - slippage)
                gross = qty * fp
                fee = gross * commission
                net = gross - fee
                slip_c = qty * op_f * slippage
                pnl = net - float(h["cost"])
                hd = max(0, (ts - pd.Timestamp(h["entry_date"])).days)
                tax = max(0.0, pnl) * (ltcg_tax_rate if hd >= 365 else stcg_tax_rate)
                cash += net
                realized_pnl += pnl
                est_tax_total += tax
                total_costs += fee + slip_c
                trades.append({
                    "date": d_str, "action": "SELL", "symbol": sym, "qty": qty,
                    "price": round(fp, 2), "costs": round(fee + slip_c, 2),
                    "pnl": round(pnl, 2), "pnl_pct": round((pnl / float(h["cost"]) * 100.0) if h["cost"] else 0.0, 2),
                    "hold_days": hd, "reason": o["reason"], "est_tax": round(tax, 2),
                })
            elif act == "TRIM" and sym in holdings:
                h = holdings[sym]
                fp = op_f * (1.0 - slippage)
                qt = min(int(o["qty"]), int(h["qty"]) - 1)
                if qt >= 1:
                    gross = qt * fp
                    fee = gross * commission
                    net = gross - fee
                    slip_c = qt * op_f * slippage
                    frac = qt / int(h["qty"])
                    c_slice = float(h["cost"]) * frac
                    pnl = net - c_slice
                    hd = max(0, (ts - pd.Timestamp(h["entry_date"])).days)
                    tax = max(0.0, pnl) * (ltcg_tax_rate if hd >= 365 else stcg_tax_rate)
                    h["qty"] = int(h["qty"]) - qt
                    h["cost"] = float(h["cost"]) - c_slice
                    cash += net
                    realized_pnl += pnl
                    est_tax_total += tax
                    total_costs += fee + slip_c
                    trades.append({
                        "date": d_str, "action": "TRIM", "symbol": sym, "qty": qt,
                        "price": round(fp, 2), "costs": round(fee + slip_c, 2),
                        "pnl": round(pnl, 2), "pnl_pct": round((pnl / c_slice * 100.0) if c_slice else 0.0, 2),
                        "hold_days": hd, "reason": o["reason"], "est_tax": round(tax, 2),
                    })
            elif act == "BUY" and sym not in holdings:
                if arr_lct[sym][idx]:
                    continue
                bud = min(float(o["budget"]), cash)
                fp = op_f * (1.0 + slippage)
                qty = int(bud / (fp * (1.0 + commission)))
                if qty < 1:
                    continue
                gross = qty * fp
                fee = gross * commission
                cost = gross + fee
                slip_c = qty * op_f * slippage
                if cost > cash + 1e-6:
                    continue
                cash -= cost
                total_costs += fee + slip_c
                av = arr_a[sym][idx]
                istop = (
                    (max(0.01, fp - init_atr_mult * float(av)) if _isf(av) else fp * 0.85)
                    if init_atr_mult > 0
                    else 0.0
                )
                holdings[sym] = {
                    "qty": qty, "cost": cost, "avg_cost": cost / qty, "entry_date": d_str,
                    "highest_close": fp, "initial_stop": istop, "trail_stop": istop,
                    "last_close": float(arr_c[sym][idx]) if _isf(arr_c[sym][idx]) else fp,
                }
                trades.append({
                    "date": d_str, "action": "BUY", "symbol": sym, "qty": qty,
                    "price": round(fp, 2), "costs": round(fee + slip_c, 2),
                    "pnl": 0.0, "pnl_pct": 0.0, "hold_days": 0, "reason": o["reason"], "est_tax": 0.0,
                })
        pending.clear()

        # 2. Rank universe strictly on day idx close
        scores = {s: float(arr_r252[s][idx]) for s in sym_list if _isf(arr_r252[s][idx])}
        ranked = sorted(scores.keys(), key=lambda s: scores[s], reverse=True)
        rmap = {s: i + 1 for i, s in enumerate(ranked)}

        # 3. Update marks & trailing stops
        invested = 0.0
        for sym, h in holdings.items():
            cp = arr_c[sym][idx]
            if _isf(cp):
                cf = float(cp)
                h["last_close"] = cf
                if cf > h["highest_close"]:
                    h["highest_close"] = cf
                av = arr_a[sym][idx]
                if trail_atr_mult is not None and _isf(av):
                    cand = h["highest_close"] - trail_atr_mult * float(av)
                    if cand > h["trail_stop"]:
                        h["trail_stop"] = cand
            invested += int(h["qty"]) * float(h["last_close"])
        eq = cash + invested
        if eq > peak_eq:
            peak_eq = eq
        dd = (eq / peak_eq - 1.0) * 100.0 if peak_eq > 0 else 0.0
        if dd < max_dd:
            max_dd = dd

        # 4. Record NAV + 5 ETFs
        b_row: dict[str, float] = {}
        for etf, bc in bench_aligned.items():
            if _isf(bc[idx]):
                b_row[etf] = round(bench_units[etf] * float(bc[idx]), 2)
        nav_history.append({
            "date": d_str,
            "bot_equity": round(eq, 2),
            "bot_cash": round(cash, 2),
            "bot_invested": round(invested, 2),
            "bot_ret_pct": round((eq / initial_capital - 1.0) * 100.0, 2),
            "bot_open_count": len(holdings),
            "benchmarks": b_row,
        })

        # Do not queue new orders on final bar
        if idx == n_days - 1:
            break

        # 5. Queue exits & trims for next open
        is_m = (idx == 0) or (ts.year != sim_dates[idx - 1].year) or (ts.month != sim_dates[idx - 1].month)
        exited: set[str] = set()
        for sym, h in holdings.items():
            cp = arr_c[sym][idx]
            if not _isf(cp):
                continue
            cf = float(cp)
            rk = rmap.get(sym, 10_000)
            s200 = arr_s200[sym][idx]
            reason = None
            if cf < h["initial_stop"]:
                reason = "initial_stop"
            elif trail_atr_mult is not None and cf < h["trail_stop"]:
                reason = "chandelier_trail"
            elif use_custom and arr_sex[sym][idx]:
                reason = "strategy_exit"
            elif (not use_custom) and (sma200_exit_mode == "daily" or is_m) and _isf(s200) and cf < float(s200):
                reason = "below_sma200"
            elif (not use_custom) and is_m and rk > exit_rank:
                reason = f"rank_exit (#{rk})"
            if reason:
                pending.append({"action": "SELL", "symbol": sym, "reason": reason})
                exited.add(sym)
            elif eq > 0 and (int(h["qty"]) * cf) > trim_above_pct * eq:
                qt = int(((int(h["qty"]) * cf) - trim_to_pct * eq) / cf)
                if 1 <= qt < int(h["qty"]):
                    pending.append({"action": "TRIM", "symbol": sym, "qty": qt, "reason": "cap_trim"})

        # 6. Queue up to max_new_buys_per_day using exact local screen rules
        avail_cash = min(cash, max(0.0, eq * max_deployed_pct - invested))
        free_slots = max(0, max_slots - len([s for s in holdings if s not in exited]))
        queued_buys = 0
        for sym in ranked:
            if free_slots <= 0 or queued_buys >= max_new_buys_per_day or avail_cash < half_slot:
                break
            if sym in holdings:
                continue
            cp, s200, h252 = arr_c[sym][idx], arr_s200[sym][idx], arr_h252[sym][idx]
            r126, r252, rs252, val = arr_r126[sym][idx], arr_r252[sym][idx], arr_rs252[sym][idx], arr_val[sym][idx]
            if not (_isf(cp) and _isf(s200) and _isf(h252) and _isf(r126) and _isf(r252) and _isf(rs252) and _isf(val)):
                continue
            if arr_lc10[sym][idx] or float(val) < min_avg_value_cr:
                continue
            if use_custom:
                if not arr_sent[sym][idx] or arr_sex[sym][idx]:
                    continue
            else:
                if float(cp) <= float(s200) or float(cp) < near_high_pct * float(h252):
                    continue
                if float(r126) <= 0.0 or float(r252) <= 0.0 or float(rs252) <= 0.0:
                    continue
            bud = min(slot_size, avail_cash)
            if bud < half_slot:
                continue
            pending.append({
                "action": "BUY", "symbol": sym, "budget": bud,
                "reason": f"rank #{rmap[sym]} (12M {float(r252)*100:.1f}%)",
            })
            avail_cash -= bud
            free_slots -= 1
            queued_buys += 1

    final_eq = nav_history[-1]["bot_equity"]
    est_tax_total = _estimate_net_tax(trades, stcg_tax_rate, ltcg_tax_rate)
    unrealized = sum((float(h["last_close"]) - float(h["avg_cost"])) * int(h["qty"]) for h in holdings.values())
    bench_summary = []
    for etf, bc in bench_aligned.items():
        vi = np.flatnonzero(np.isfinite(bc))
        end_px = float(bc[vi[-1]])
        start_px = float(bc[vi[0]])
        val = bench_units[etf] * end_px
        bench_summary.append({
            "symbol": etf,
            "start_price": round(start_px, 2),
            "last_price": round(end_px, 2),
            "value": round(val, 2),
            "return_pct": round((val / initial_capital - 1.0) * 100.0, 2),
        })

    sells = [t for t in trades if t["action"] == "SELL"]
    wins = sum(1 for t in sells if t["pnl"] > 0)

    # Minimal per-stock attribution (realized + unrealized) for concentration check
    attrib: dict[str, dict[str, Any]] = {}
    for t in trades:
        if t["action"] not in ("SELL", "TRIM"):
            continue
        sym = t["symbol"]
        rec = attrib.setdefault(sym, {"symbol": sym, "total_pnl": 0.0, "trades": 0, "status": "closed"})
        rec["total_pnl"] += float(t["pnl"])
        if t["action"] == "SELL":
            rec["trades"] += 1
    for sym, h in holdings.items():
        unr = (float(h["last_close"]) - float(h["avg_cost"])) * int(h["qty"])
        rec = attrib.setdefault(sym, {"symbol": sym, "total_pnl": 0.0, "trades": 0, "status": "open"})
        rec["total_pnl"] += unr
        rec["status"] = "open"
    sorted_attrib = sorted(attrib.values(), key=lambda r: r["total_pnl"], reverse=True)
    for r in sorted_attrib:
        r["total_pnl"] = round(float(r["total_pnl"]), 2)
    net_gain = final_eq - initial_capital
    top5_sum = sum(r["total_pnl"] for r in sorted_attrib[:5])
    top5_share_pct = round((top5_sum / net_gain) * 100.0, 1) if net_gain > 0 else None

    return {
        "strategy": strategy_obj.key if use_custom and strategy_obj is not None else strategy,
        "universe": universe,
        "universe_source": universe_source,
        "universe_size": len(sym_list),
        "months": int(months),
        "start_date": date_strs[0],
        "end_date": date_strs[-1],
        "trading_days": n_days,
        "initial_capital": round(initial_capital, 2),
        "final_equity": round(final_eq, 2),
        "total_return_pct": round((final_eq / initial_capital - 1.0) * 100.0, 2),
        "after_tax_equity": round(final_eq - est_tax_total, 2),
        "after_tax_return_pct": round(((final_eq - est_tax_total) / initial_capital - 1.0) * 100.0, 2),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(unrealized, 2),
        "est_tax_total": round(est_tax_total, 2),
        "total_costs": round(total_costs, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "buys": sum(1 for t in trades if t["action"] == "BUY"),
        "sells": len(sells),
        "trims": sum(1 for t in trades if t["action"] == "TRIM"),
        "win_rate_pct": round((wins / len(sells) * 100.0) if sells else 0.0, 1),
        "open_positions": len(holdings),
        "top5_share_pct": top5_share_pct,
        "top_winners": sorted_attrib[:8],
        "bottom_losers": list(reversed(sorted_attrib[-5:])) if len(sorted_attrib) > 8 else [r for r in reversed(sorted_attrib) if r["total_pnl"] < 0][:5],
        "benchmarks": bench_summary,
        "nav_history": nav_history,
        "trades": list(reversed(trades[-100:])),
        "bias_note": "Uses current cached constituents — best for checking bot mechanics, turnover & cash usage. Forward Paper Bot runs remain the bias-free test.",
    }


def send_discord_notification(
    snap: dict[str, Any],
    webhook_url: Optional[str] = None,
    env_path: Path | None = None,
) -> bool:
    """Post a rich daily Paper Bot summary embed to a Discord webhook.

    Checks `webhook_url`, then `DISCORD_WEBHOOK_URL` env var (GitHub Actions secret),
    then project `.env`. Never raises on network failure so the daily ledger still saves.
    """
    import urllib.request
    from .llm import _read_project_env

    url = (webhook_url or os.environ.get("DISCORD_WEBHOOK_URL", "") or _read_project_env(env_path).get("DISCORD_WEBHOOK_URL", "")).strip()
    if not url:
        return False

    def _inr(v: float | int | None) -> str:
        if v is None:
            return "—"
        return f"₹{round(float(v)):,}"

    def _pct(v: float | None) -> str:
        if v is None:
            return "—"
        return f"{v:+.2f}%"

    def _clip(text: str, limit: int = 1000) -> str:
        return text if len(text) <= limit else text[: limit - 3] + "..."

    as_of = snap.get("last_run_date") or "—"
    ret_pct = float(snap.get("total_return_pct", 0.0))
    color = 0x16A34A if ret_pct >= 0 else 0xDC2626

    # Today's executed trades
    today_trades = [t for t in snap.get("trades", []) if t.get("date") == as_of]
    if today_trades:
        t_lines = []
        for t in today_trades[:12]:
            sym = t["symbol"].replace(".NS", "")
            if t["action"] == "BUY":
                t_lines.append(f"`BUY ` **{sym}** x{t['qty']} @ ₹{t['price']:.2f}")
            else:
                t_lines.append(f"`{t['action']:<4}` **{sym}** x{t['qty']} @ ₹{t['price']:.2f} ({_inr(t['pnl'])}, {t['reason']})")
        filled_txt = _clip("\n".join(t_lines))
    else:
        filled_txt = "No fills today."

    # Queued orders for next market open
    pending = snap.get("pending_orders", [])
    if pending:
        p_lines = []
        for o in pending[:12]:
            sym = o["symbol"].replace(".NS", "")
            verdict = o.get("alloc_verdict", "APPROVE")
            if o["action"] == "BUY":
                lim_s = f" @ limit ₹{o['limit_price']:.2f}" if o.get("limit_price") else ""
                stop_s = f" | stop ₹{o['stop_ref']:.0f}" if o.get("stop_ref") else ""
                p_lines.append(f"`BUY ` **{sym}** {_inr(o.get('budget'))} (~{o.get('est_qty', 0)} sh){lim_s}{stop_s} [{verdict}]")
                eb = o.get("event_brief")
                if isinstance(eb, dict) and (eb.get("risk_flags") or eb.get("summary")):
                    eb_v = eb.get("advisory_verdict", "APPROVE")
                    flags_s = ", ".join(eb.get("risk_flags", [])[:3])
                    tag = f" ({flags_s})" if flags_s else ""
                    if eb_v != "APPROVE" or flags_s:
                        p_lines.append(f"  ↳ ⚠️ Advisory `{eb_v}`{tag}: {str(eb.get('summary', ''))[:140]}")
            else:
                p_lines.append(f"`{o['action']:<4}` **{sym}** x{o.get('qty', 0)} | {o.get('reason', '')}")
        pending_txt = _clip("\n".join(p_lines))
    else:
        pending_txt = "None queued."

    # Benchmark comparison lines
    b_lines = []
    for b in snap.get("benchmarks", []):
        etf = b["symbol"].replace(".NS", "")
        diff = ret_pct - float(b.get("return_pct", 0.0))
        b_lines.append(f"**{etf}**: {_pct(b.get('return_pct'))} (bot {_pct(diff)})")
    bench_txt = _clip("\n".join(b_lines) if b_lines else "No benchmark data yet.")

    # Holdings snapshot (top 10 by weight)
    holdings = snap.get("holdings", [])
    if holdings:
        h_lines = [
            f"**{h['symbol'].replace('.NS', '')}** {_pct(h['unrealized_pnl_pct'])} ({h['weight_pct']:.1f}% | stop ₹{h['effective_stop']:.0f})"
            for h in holdings[:10]
        ]
        if len(holdings) > 10:
            h_lines.append(f"*… +{len(holdings) - 10} more open position(s)*")
        holdings_txt = _clip("\n".join(h_lines))
    else:
        holdings_txt = "100% cash (no open positions)."

    nifty_c = snap.get("last_nifty_close")
    nifty_s = snap.get("last_nifty_sma_200")
    above = snap.get("last_market_above_200")
    regime_txt = (
        f"Nifty 50: `{nifty_c}` vs SMA200 `{nifty_s}` (**{'ABOVE' if above else 'BELOW'}**)"
        if nifty_c is not None and nifty_s is not None
        else "Nifty 50: unavailable"
    )

    embed = {
        "title": f"Paper Bot Daily Update — {as_of}",
        "description": (
            f"Scanned **{snap.get('last_universe_size', 0)}** stocks "
            f"(**{snap.get('last_screen_passed', 0)}** passed screen)\n{regime_txt}"
        ),
        "color": color,
        "fields": [
            {
                "name": "Equity / Return",
                "value": (
                    f"**{_inr(snap.get('equity'))}** ({_pct(ret_pct)})\n"
                    f"After-tax: {_inr(snap.get('after_tax_equity'))} ({_pct(snap.get('after_tax_return_pct'))})"
                ),
                "inline": True,
            },
            {
                "name": "Cash / Deployed",
                "value": (
                    f"{_inr(snap.get('cash'))}\n"
                    f"{float(snap.get('deployed_pct', 0.0)):.1f}% invested ({len(holdings)}/{snap.get('config', {}).get('max_slots', 20)} slots)"
                ),
                "inline": True,
            },
            {
                "name": "P&L / Costs",
                "value": (
                    f"R: {_inr(snap.get('realized_pnl'))} | U: {_inr(snap.get('unrealized_pnl'))}\n"
                    f"Tax: {_inr(snap.get('est_tax_total'))} | Costs: {_inr(snap.get('total_costs'))}"
                ),
                "inline": False,
            },
            {"name": f"Filled Today ({len(today_trades)})", "value": filled_txt, "inline": False},
            {"name": f"Queued for Next Open ({len(pending)})", "value": pending_txt, "inline": False},
            {"name": f"Open Holdings ({len(holdings)})", "value": holdings_txt, "inline": False},
            {"name": "vs 5 Benchmark ETFs", "value": bench_txt, "inline": False},
        ],
        "footer": {"text": "stock-finder-trader • Scheduled Mon-Fri 5:47 PM IST"},
    }

    payload = json.dumps({"username": "Paper Bot", "embeds": [embed]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "stock-finder-trader/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception as exc:
        print(f"[warn] Discord notification failed: {exc}")
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily Rs 10L Paper-Trading Bot (Total Market 751).")
    parser.add_argument("--init", action="store_true", help="Initialize ledger (does not overwrite unless --reset)")
    parser.add_argument("--reset", action="store_true", help="Reset paper bot ledger to Rs 10L cash")
    parser.add_argument("--run", action="store_true", help="Execute daily post-close cycle")
    parser.add_argument("--no-discord", action="store_true", help="Skip sending Discord notification after --run")
    parser.add_argument("--test-discord", action="store_true", help="Send the latest snapshot to DISCORD_WEBHOOK_URL")
    parser.add_argument("--with-gemini", action="store_true", help="Enable Gemini Rs 50k/25k/0 veto gate on new BUY orders")
    parser.add_argument("--with-event-briefs", action="store_true", help="Attach advisory news/earnings/event briefs to queued BUY orders")
    parser.add_argument("--no-refresh-universe", action="store_true", help="Skip weekly NSE CSV check")
    parser.add_argument("--capital", type=float, default=1_000_000.0)
    parser.add_argument("--slot-size", type=float, default=50_000.0)
    parser.add_argument("--max-slots", type=int, default=20)
    parser.add_argument("--max-deployed-pct", type=float, default=1.0)
    args = parser.parse_args(argv)

    if args.init or args.reset:
        init_state(
            initial_capital=args.capital,
            slot_size=args.slot_size,
            max_slots=args.max_slots,
            max_deployed_pct=args.max_deployed_pct,
            reset=args.reset,
        )
        print(f"Initialized Paper Bot ledger in {PAPER_BOT_DIR}")
    if args.run:
        snap = run_daily(
            with_gemini=args.with_gemini,
            with_event_briefs=args.with_event_briefs,
            refresh_universe=not args.no_refresh_universe,
        )
        print(snap["last_run_summary"])
        print(
            f"Equity: Rs {snap['equity']:,.0f} ({snap['total_return_pct']:+.2f}%) | "
            f"Cash: Rs {snap['cash']:,.0f} | Holdings: {len(snap['holdings'])} | "
            f"Est Tax: Rs {snap['est_tax_total']:,.0f}"
        )
        for b in snap["benchmarks"]:
            print(f"  Benchmark {b['symbol']:<14} Rs {b['value']:>12,.0f} ({b['return_pct']:+.2f}%)")
        if not args.no_discord and send_discord_notification(snap):
            print("Sent Discord notification.")
    if args.test_discord:
        snap = load_bot_snapshot()
        ok = send_discord_notification(snap)
        if ok:
            print("Sent Discord notification.")
        else:
            print("Discord notification failed (check DISCORD_WEBHOOK_URL).")
            return 1
    if not (args.init or args.reset or args.run or args.test_discord):
        snap = load_bot_snapshot()
        print(snap["last_run_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
