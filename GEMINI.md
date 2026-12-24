# GEMINI.md — stock-analyzer Project Context

## 1. Purpose & Non-Negotiable Principles
Personal tool for analysing NSE (Indian) equities with causal technical analysis, honest portfolio backtesting/replay, dynamic AI strategy compilation, and monthly rebalance action sheets. Paper trading / decision support only.
- **No lookahead anywhere**: every evaluation sees only bars up to "today"; last `pivot_width` (5) pivot flags are masked on every slice; signals evaluated at close fill at next open.
- **Code computes; LLM only translates/adds qualitative edge**: never let an LLM predict raw OHLCV prices or `exec()` generated Python. Strategy Builder compiles plain English into strictly causal Pydantic-validated JSON rules run deterministically in Python. Any live qualitative news/governance veto gate can only be validated via forward paper trading.
- **Rule changes must earn their way in**: test across the 10Y Nifty 200 + Extras universe (fixed + unified + 24×3Y rolling windows, checking worst-case XIRR and NAV MaxDD) against `golden_cross_port` and Nifty 50 SIP before adopting.
- **Market filter is OFF by default**: 10Y Nifty 200 stress tests confirmed that forcing a falling Nifty 50 to block/exit strong stocks hurts compounding badly across multi-year cycles.

## 2. Local Environment (Windows)
- Path: `C:\dev\stock-analyzer` (not yet a git repo)
- Python venv: `.venv\Scripts\Activate.ps1`
- Backend: `uvicorn stock_analyzer.api:app --reload --host 127.0.0.1 --port 8000`
- Frontend: `cd frontend && npm run dev` (`http://localhost:5173`, Vite proxies `/analyze`, `/series`, `/chart`, `/replay`, `/strategies`, `/backtest`, `/finder`, `/research`, `/health`)
- Node/npm path (if not on shell PATH): `C:\Program Files\nodejs\npm.cmd`
- Tests: `pytest -v` (Windows sandbox blocks Starlette `TestClient` loopback socketpairs; run `-k "not api and not endpoint"` in sandbox or full suite locally).
- **Windows Application Control note**: `pyarrow` native DLLs may be blocked by WDAC/Smart App Control. Keep the automatic `.pkl` fallback in `stock_analyzer/data.py`, `stock_analyzer/research/dataset.py`, and `stock_analyzer/api.py`.
- **API keys / LLM**: LiteLLM (`litellm>=1.60`) in `stock_analyzer/llm.py` using `GEMINI_API_KEY` from `.env`. Default model: `gemini/gemini-3.5-flash-lite` (auto-normalizes `google:` prefix, sets `drop_params=True` and `LITELLM_LOCAL_MODEL_COST_MAP=True`), with automatic backup chain (`gemini/gemini-3.5-flash`, `gemini/gemini-2.5-flash`, `gemini/gemini-2.5-flash-lite`) on `503`/`429`/timeouts.

## 3. Codebase Map
- `stock_analyzer/config.py`: frozen `Config` dataclass (`long_ma=200`, `chandelier_mult=4.0`, `use_target=False`, `market_filter=False`).
- `stock_analyzer/data.py`: `normalize_symbol`, `fetch_ohlcv` (**incremental delta cache** fetching only `last_date - 3d → today`, with >1.5% split/bonus drift auto-refetch, offline fallback, and `.pkl` fallback), `attach_benchmark` (`^NSEI`).
- `stock_analyzer/universe.py`: `load_universe("nifty200" | "default30")`, `fetch_nifty200_symbols()`, merges `universe_nifty200.txt` (200 symbols) + `universe_extras.txt` (`AZAD`, `SAILIFE`). Local 10Y cache is ~22 MB total.
- `stock_analyzer/indicators.py`: pure-pandas causal SMA, EMA, Wilder RSI, MACD, ATR, Bollinger, OBV, pivots, Chandelier.
- `stock_analyzer/checks.py` & `signals.py`: weighted checks, confluence score, exit warnings, trade plan.
- `stock_analyzer/strategies/`: unified `Strategy` interface (`trend_breakout`, `turtle`, `connors_rsi2`, `golden_cross`) + declarative JSON `custom.py` (supports base indicators, 25 reused `research.features`, parameterized `sma_<N>`, `ema_<N>`, `rsi_<N>`, `atr_<N>`, `ret_<N>`, `high_<N>`, `low_<N>`, `vol_sma_<N>`, `rs_<N>`, causal calendar flags, and `right_mult`) + LiteLLM `builder.py`. Saved UI strategies in `data/custom_strategies/`: `momentum_12m.json`, `high_52w.json`, `momentum_12m_mkt.json`.
- `stock_analyzer/llm.py`: provider-agnostic LiteLLM wrapper with fallback chain and structured JSON validation.
- `stock_analyzer/replay.py`: causal bar-by-bar simulator (`investor`, `lots`, `all_in`, `risk`), supporting `strict_strategy_exit=True` and `sell_fraction=0.5` (half-sell on fresh exit transitions).
- `stock_analyzer/portfolio_backtest.py`: numpy-accelerated cross-sectional portfolio engine + CLI supporting `unified` (**starting corpus + monthly addition**, `target = equity / slots`, fill empty slots, top up winners `price > avg_cost`, cap trim `>10% → 7%`), **mutual-fund NAV per unit** (deposit-proof MaxDD & Sharpe), `per_stock` attribution, and `run_rolling_windows` (`24×3Y` vs identical-cashflow Nifty 50 SIP). Rate-limits `yfinance` (`1.5s` every 10 actual network fetches).
- `stock_analyzer/finder.py`: monthly rebalance Action Sheet reusing `monthly_deploy_plan()` and `load_universe_dfs()`.
- `stock_analyzer/research/`: kept backend-only for offline CLI validation (`test_rule()` out-of-sample split guard + `compute_features()` reused by custom strategies).
- `stock_analyzer/api.py`: FastAPI backend (`/analyze`, `/series`, `/chart`, `/replay`, `/strategies`, `/strategies/custom/*`, `/backtest/*`, `/finder/*`, `/research/*`, `/health`); every response passes through `_sanitize()`.
- `frontend/`: React 19 + Vite 6 + TypeScript 5 + `lightweight-charts` v5. Tabs: **Analyze**, **Replay**, **Backtest** (single selected strategy + sortable per-stock table + click-to-static-chart + Copy/Export JSON + 24×3Y rolling variance), **Finder**, **Strategy Builder**. (Legacy Claude narrative agent, Positions tab, and Research nav tab were removed.)

## 4. Current Investing / Deployment Model
- Unified deployment (`portfolio_backtest.py` & `finder.py`):
  - Only two money inputs: **starting corpus** and **monthly addition**.
  - `target per stock = current portfolio equity / 20 slots`.
  - Step 1: fill empty slots with highest-ranked unheld stocks passing entry (`amt = min(target, cash)`, stop if `< 0.5 * target`).
  - Step 2: top up held winners (`passes_entry` AND `price > avg_cost`, never average down!) when gap `amt >= 0.25 * target`.
  - Step 3: hold leftover cash.
  - Exits: sell **100%** on exit signal/stop; trim **`> 10% → 7%`** on rebalance dates to cap single-stock concentration.
- Always judge strategies using **mutual-fund NAV MaxDD**, **worst/median/best XIRR across 24 rolling 3Y windows**, and **identical-cashflow Nifty 50 SIP**.

## 5. Key Empirical Findings Established (Do Not Re-Derive)
- **30-stock 5Y single-stock tests** (earlier): `golden_cross` (PF 3.18, 1.25R, 99 avg bars) beat `trend_breakout` (PF 1.49), `turtle` (PF 1.31), and `connors_rsi2` (PF 0.95). *Time in trend beats entry precision.*
- **199-stock Nifty 200 + Extras, 9.06Y (`2017-11-30 → 2026-12-23`, fixed 20 slots)**:
  - `momentum_12m` (no market filter): **1,490.0% / 35.7% CAGR**, `-27.8%` MaxDD, **1.64 Sharpe**, 3.30 PF. Survived dropping top 5 winners (`1,175% / 32.4% CAGR` vs `411.6%` EW B&H) and beat Nifty & EW B&H in all 3 sub-periods (2018–20, 2020–22, 2023–26).
  - `golden_cross_port` (baseline): 990.8% / 30.2% CAGR, `-36.2%` MaxDD, 1.33 Sharpe.
  - `momentum_12m_mkt`: 923.5% / 29.3% CAGR, `-23.6%` MaxDD, 1.51 Sharpe.
  - `high_52w`: 541.6% / 22.8% CAGR, `-21.4%` MaxDD, 1.30 Sharpe (fell below EW B&H when top 5 removed).
  - Benchmarks: Nifty 50 `147.9%` (`10.5%` CAGR); current-list EW B&H `436.8%` (`~20.4%` CAGR — `~10%/yr` survivorship-bias gap!).
- **24 Rolling 3Y Windows (`₹10L` start + `₹1L/month`, `10% → 7%` cap trim, Nifty 200 + Extras)**:
  - **`momentum_12m` (20 slots)**: worst/med/best XIRR **`+19.5% / +45.4% / +70.7%`**, NAV MaxDD `-27.1% / -24.6%`, **24/24** beat Nifty SIP (`-0.5% / +10.1% / +15.7%`).
  - `momentum_12m_mkt_entry` (20 slots): `+12.5% / +43.9% / +66.4%`, NAV MaxDD **`-21.9% / -20.7%`**, 24/24.
  - `high_52w` (20 slots): `+8.8% / +27.5% / +38.6%`, NAV MaxDD `-18.8% / -16.9%`, 24/24.
  - **20 slots outperformed both 10 and 30 slots across every strategy.**
  - **3% SMA200 exit buffer (`0.97 * sma_200`) hurt performance** across both 30-stock and Nifty 200 tests — keep plain `close < sma_200`.

## 6. Current Priorities & Next Steps
1. **Monthly Finder / Action Sheet** (`stock_analyzer/finder.py` + UI **Finder** tab): concrete BUY / TOP_UP / TRIM / SELL orders using `monthly_deploy_plan()`.
2. **Gemini Qualitative Veto Gate** (`google-genai` + Google Search grounding): check the final 5–10 buy candidates from the Finder for earnings shocks, promoter pledges, demergers, and SEBI/governance red flags (`APPROVE / REDUCE_SIZE / VETO`).
3. **Forward Paper Ledger & Outcome Tracking** (SQLite/JSON): log monthly Finder actions + NAV + 20/60/120-bar forward outcomes (the only survivorship-bias-free validation).
4. **Benchmark & Tax Checks**: compare against **Nifty200 Momentum 30** index total return, model 20% Indian STCG tax on ~105-bar holds, and initialize `git` when ready.
