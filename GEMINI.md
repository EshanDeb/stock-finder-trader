# GEMINI.md — stock-finder-trader Project Context

## 1. Purpose & Non-Negotiable Principles
Personal tool for analysing NSE (Indian) equities with causal technical analysis, honest portfolio backtesting/replay, dynamic AI strategy compilation, a pure technical screener (`Finder`), and an autonomous hosted **₹10L Paper Bot** running daily on GitHub Actions with Discord notifications. Paper trading / decision support only.
- **No lookahead anywhere**: every evaluation sees only bars up to "today"; last `pivot_width` (5) pivot flags are masked on every slice; weekly fractals shift forward `+width` completed weeks + `+1 day`; signals evaluated at close fill at next open.
- **Code computes; LLM only translates/adds qualitative edge**: never let an LLM predict raw OHLCV prices or `exec()` generated Python. Strategy Builder compiles plain English into strictly causal Pydantic-validated JSON rules run deterministically in Python. Any live qualitative news/governance veto gate can only be validated via forward paper trading.
- **Rule changes must earn their way in**: test across the 10Y Nifty 200 + Extras universe (fixed + 24×3Y rolling windows, checking worst-case XIRR and NAV MaxDD) against `momentum_12m`, `golden_cross_port`, and Nifty 50 SIP before adopting. Never overfit to a 1Y window.
- **Market filter is OFF by default**: 10Y Nifty 200 stress tests confirmed that forcing a falling Nifty 50 to block/exit strong stocks hurts compounding badly across multi-year cycles.

## 2. Repo, Hosting & Local Environment (Windows)
- GitHub repo (public): `https://github.com/EshanDeb/stock-finder-trader` (`main`)
- Path: `C:\dev\stock-analyzer` | Python venv: `.venv\Scripts\Activate.ps1`
- Backend: `uvicorn stock_analyzer.api:app --reload --host 127.0.0.1 --port 8000` (serves built `frontend/dist/` at `/`)
- Frontend: `cd frontend && npm run dev` (`http://localhost:5173`, Vite proxies `/analyze`, `/series`, `/chart`, `/replay`, `/strategies`, `/backtest`, `/finder`, `/paper-bot`, `/research`, `/health`)
- Node/npm path (if not on shell PATH): `C:\Program Files\nodejs\npm.cmd`
- Tests: `pytest -v -k "not api and not endpoint"` (Windows sandbox blocks Starlette `TestClient` loopback socketpairs; full suite works locally).
- **Windows Application Control note**: `pyarrow` native DLLs may be blocked by WDAC/Smart App Control. Keep the automatic `.pkl` fallback in `stock_analyzer/data.py`, `stock_analyzer/research/dataset.py`, and `stock_analyzer/paper_bot.py`.
- **Hosted Paper Bot cron**: `.github/workflows/paper_bot.yml` runs Mon–Fri **5:47 PM IST** (`17 12 * * 1-5` UTC), caches `data/*.parquet` + `data/*.meta.json` (~22 MB for 751 stocks @ 2Y), executes `python -m stock_analyzer.paper_bot --run --no-discord`, commits `data/paper_bot/*.json` + `universe_totalmarket.txt` (with `concurrency: paper-bot` and `git pull --rebase --autostash origin main`), and posts a dedicated **`Send Discord notification`** step using GitHub Secret `DISCORD_WEBHOOK_URL`.
- **Zero-pull live UI sync**: `.env` sets `PAPER_BOT_GITHUB_REPO=EshanDeb/stock-finder-trader` (optional `PAPER_BOT_GITHUB_BRANCH=main`, `GITHUB_TOKEN` only for private repos); `Paper Bot` tab is **read-only** and auto-fetches `data/paper_bot/*.json` straight from `raw.githubusercontent.com` into memory.
- **API keys / LLM**: LiteLLM (`litellm>=1.60`) in `stock_analyzer/llm.py` using `GEMINI_API_KEY` from `.env`. Default model: `gemini/gemini-3.5-flash-lite` (auto-normalizes `google:` prefix, `drop_params=True`, `LITELLM_LOCAL_MODEL_COST_MAP=True`), with fallback chain (`gemini/gemini-3.5-flash`, `gemini/gemini-2.5-flash`, `gemini/gemini-2.5-flash-lite`) on `503`/`429`/timeouts.

## 3. Codebase Map
- `stock_analyzer/config.py`: frozen `Config` dataclass (`long_ma=200`, `chandelier_mult=4.0`, `use_target=False`, `market_filter=False`).
- `stock_analyzer/data.py`: `normalize_symbol`, `fetch_ohlcv` (incremental delta cache, `>1.5%` split/bonus drift auto-refetch, offline fallback, `.pkl` fallback), `attach_benchmark` (`^NSEI`).
- `stock_analyzer/universe.py`: `load_universe("totalmarket" | "nifty200" | "default30")`, `fetch_totalmarket_symbols()` (official NSE **751-stock** CSV, auto-refreshed weekly via `is_universe_stale(7.0)`), `fetch_nifty200_symbols()`, always merges `universe_extras.txt` (`AZAD`, `SAILIFE`). Verified `totalmarket` includes `SWIGGY`, `ETERNAL`, `SAILIFE`, `AZAD`, `GVT&D`, `CUPID` (and naturally excludes micro names like `BLISSGVS`, `RATNAVEER`).
- `stock_analyzer/indicators.py`: pure-pandas causal SMA, EMA, Wilder RSI, MACD, ATR, Bollinger, OBV, pivots, Chandelier, and strictly causal `weekly_fractals(df, width=2)` (uses `.to_numpy(dtype=float)` when shifting Friday→Saturday).
- `stock_analyzer/strategies/`: built-ins (`trend_breakout` 3/4 ATR, `turtle` 2 ATR + 10d low, `connors_rsi2` 3 ATR, `golden_cross` 3 ATR, `weekly_fractals` 3/6 ATR) + declarative JSON `custom.py` (supports base indicators, `w_frac_low`/`w_frac_high`, `close_pos`, `atr_contracting_10d`, 25 reused `research.features`, parameterized `sma/ema/rsi/atr/atr_lag/ret/high/low/vol_sma/rs_<N>`, causal calendar flags, `right_mult`) + LiteLLM `builder.py` (instructed to bake in initial stop + Chandelier trailing stop by default). Every `Strategy` exposes `stop_atr_mult` and `trail_atr_mult`, honored consistently across `replay.py`, `portfolio_backtest.py`, `paper_bot.py` (`replay_paper_bot`), and `StrategyBuilder`/`Backtest` UI badges. Saved custom specs in `data/custom_strategies/`: `momentum_12m.json`, `sma50_dynamic_bounce.json`, `donchian55_breakout.json`, `vcp_contraction_trend.json`.
- `stock_analyzer/llm.py`: provider-agnostic LiteLLM wrapper with fallback chain and structured JSON validation.
- `stock_analyzer/veto.py`: optional qualitative 3-bucket allocation gate (`APPROVE=1.0 / REDUCE_SIZE=0.5 / VETO=0.0`, mapping to ₹50k / ₹25k / ₹0). Currently uses LiteLLM without live Search grounding (`google-genai` not installed yet); prompt forbids hallucinating vetoes without live filings.
- `stock_analyzer/replay.py`: causal bar-by-bar simulator (`investor`, `lots`, `all_in`, `risk`), supporting `strict_strategy_exit=True` and `sell_fraction=0.5`.
- `stock_analyzer/portfolio_backtest.py`: numpy-accelerated cross-sectional portfolio engine + CLI supporting `unified` (**starting corpus + monthly addition**, `target = equity / slots`, fill empty slots, top up winners `price > avg_cost`, cap trim `>10% → 7%`), mutual-fund NAV per unit, `per_stock` attribution, and `run_rolling_windows` (`24×3Y` vs identical-cashflow Nifty 50 SIP).
- `stock_analyzer/paper_bot.py`: autonomous daily **₹10L Paper Bot** streaming 1 stock at a time (`<50 MB` RAM). Persists `data/paper_bot/{state,nav_history,trades}.json`. Includes:
  - Local Chartink-equivalent screen across **Total Market 751**: `avg_val_20_cr >= 10`, `close > SMA200`, `close >= 0.80 * high_252`, `ret_126 > 0`, `ret_252 > 0`, `rs_252 > 0`, `no_lc_10d` (no locked `O=H=L=C` down ≥4.5% bar in last 10 sessions).
  - Strictly causal next-open fills, fixed `₹50k` full / `₹25k` half slot (max 20 slots, max 5 new buys/day), `4 ATR` initial stop, `8 ATR` Chandelier trail, **daily** `below_sma200` exit, monthly `rank > 40` exit, `>10% → 7%` cap trim, slippage (`0.1%`) + commission (`0.15%`), and loss-offsetting Indian capital-gains tax (`_estimate_net_tax()`: **20% STCG / 12.5% LTCG** on net gains only).
  - Benchmarks all 5 ETFs with identical ₹10L start: `MOM30IETF.NS`, `NIFTYBEES.NS`, `JUNIORBEES.NS`, `MIDSMALL.NS`, `ALPHAETF.NS`.
  - Fast numpy `replay_paper_bot()` (726 stocks × 1M–1Y in ~26s) with minimal `top_winners` / `bottom_losers` / `top5_share_pct` attribution.
  - `fetch_github_snapshot()` (raw GitHub JSON sync into memory) and `send_discord_notification()` (rich color-coded embed, `--no-discord`, `--test-discord`).
- `stock_analyzer/finder.py`: simplified sortable technical screener (no order/cash clutter) reading directly from local cache (`totalmarket` default, `nifty200`, `default30`, or optional manual/Chartink paste list) with `avg_val_20_cr`, `lc_10d` badge, and `stop_risk_pct`.
- `stock_analyzer/research/`: backend-only offline CLI validation (`test_rule()` out-of-sample split guard + `compute_features()`).
- `stock_analyzer/api.py`: FastAPI backend (`/analyze`, `/series`, `/chart`, `/replay`, `/strategies`, `/strategies/custom/*`, `/backtest/*`, `/finder/*`, `/paper-bot/*`, `/research/*`, `/health`); every response passes through `_sanitize()`.
- `frontend/`: React 19 + Vite 6 + TypeScript 5 + `lightweight-charts` v5. Tabs: **Paper Bot** (read-only GitHub-synced dashboard, 5-ETF race + curve, queued orders, holdings, trades, Top 25 screen, Last/Next IST run bar), **Finder** (pure sortable screener), **Analyze**, **Replay**, **Backtest** (unified Strategy dropdown with Top-bar + Ranked Presets, 10Y portfolio backtest + 24×3Y rolling, plus **Replay Paper Bot** card with 5-ETF race & Top Winners/Losers attribution), **Strategy Builder**. Browser-level API cache in `api.ts` (`sa_apicache_v4:`) skips live lists (`/strategies`, `/strategies/custom/catalog`, `/backtest/universes`, `/paper-bot/*`).

## 4. Key Empirical Findings Established (Do Not Re-Derive)
- **30-stock 5Y single-stock tests**: `golden_cross` (PF 3.18) beat `trend_breakout` (PF 1.49), `turtle` (PF 1.31), and `connors_rsi2` (PF 0.95).
- **199-stock Nifty 200 + Extras, 9.06Y (`2017-11-30 → 2026-12-24`, fixed 20 slots, `10% → 7%` cap trim)**:
  - `momentum_12m` (baseline): **+1,560.0% / 36.3% CAGR**, `-26.4%` NAV DD, **1.62 Sharpe**, 2.61 PF (earlier run survived dropping top 5 winners and beat Nifty & EW B&H across all 3 sub-periods).
  - `golden_cross_port`: `990.8% / 30.2% CAGR`, `-36.2%` MaxDD, 1.33 Sharpe.
  - `momentum_12m_mkt`: `923.5% / 29.3% CAGR`, `-23.6%` MaxDD, 1.51 Sharpe (*hard Nifty 50 gate hurt compounding*).
  - `high_52w`: `541.6% / 22.8% CAGR`, `-21.4%` MaxDD, 1.30 Sharpe.
  - Benchmarks: Nifty 50 `147.9%` (`10.5%` CAGR); current-list EW B&H `~436.8–447.3%` (~`10%/yr` survivorship-bias gap!).
- **Entry Guardrails on `momentum_12m` (9Y Nifty 200 + 24×3Y rolling, motivated by `RATNAVEER.NS` -44.5% 3-day lower-circuit waterfall)**:
  - **`no_lc_10d`** (skip locked `O=H=L=C` down ≥4.5% in 10d): blocked only **11** entries in 9Y, lifted Win% `43.0% → 46.1%`, PF `2.61 → 2.80`, median 3Y XIRR `50.6% → 50.7%` (worst `22.0%` unchanged) — **KEEP**.
  - **`near_80`** (`close >= 0.80 * high_252`): best conservative filter — **48.0% Win%, 2.91 PF, 23.1% worst 3Y XIRR** (vs `22.0%` baseline), `-25.1%` DD; **clearly beat `near_85`** (`32.4%` CAGR, `21.0%` worst XIRR) and **`above_sma50`** (`30.7%` CAGR, `19.2%` worst XIRR — **REJECT `SMA50`!**).
- **Daily vs. Monthly `below_sma200` exit in `paper_bot.py` (`replay_paper_bot`, fixed ₹50k slot)**:
  - On 1Y windows, `monthly` looked slightly better (`+13.2%` vs `+10.5%` N200; `+58.5%` vs `+56.2%` TM750).
  - On **9Y Nifty 200**, **`daily` won decisively**: **+435.7% (+378.5% after-tax), `-31.3%` DD** vs `monthly` **+399.5% (+350.5% after-tax), `-37.3%` DD** — **KEEP `daily`!** *(9Y return is +435.7% vs +1,560% in `portfolio_backtest.py` because fixed ₹50k slots pile up cash as equity compounds.)*
- **Rejected mean-reversion tests (199 stocks, 9Y, causal)**:
  - `bollinger_lower_exit_mid` (`close < BB_low`, exit `>= BB_mid`, `0.25%/side`): raw **+11.9% avg / +2.2% median** (62.8% win, PF 1.14, -33.7% DD); with `> SMA200`: **+10.4% avg / +4.2% median** (63.8% win, PF 1.26, -20.1% DD) vs **+447.3% avg B&H**.
  - `weekly_fractals` (causal Bill Williams W-FRI width=2, 10Y): 50% @ FH + 6 ATR trail + 3 ATR stop scored avg `75.0%`, med `43.5%`, win `58.6%`, med PF `1.80` — high win rate on pullback swings, keeps cash idle in runaway trends.
- **24 Rolling 3Y Windows (`₹10L` start + `₹1L/mo`, `10% → 7%` cap trim)**: **20 slots beat 10 and 30 across all strategies**; 3% SMA200 exit buffer hurt — keep plain `close < sma_200`.
- **Rejected entry modifications on `momentum_12m` (9Y Nifty 200)**:
  - **Skip-1-month momentum (`ret_{12-1}`, `ret_{6-1}`)**: `ret_252` (`+1,557.0%`, `21.9%` worst 3Y XIRR) decisively beat `ret_12_1` (`+1,406.9%`, `15.8%` worst XIRR), `blend 12_1+6_1` (`+1,292.0%`, `13.6%`), and `ret_6_1` (`+894.5%`, `11.3%`) — **REJECT**.
  - **Relative volume `RVOL >= 2× / 3×`** (daily `< SMA200` harness): `momentum_12m` (`+1,333.6%`, `34.1%` CAGR, `2.85` PF) crushed best RVOL (`+970.8%`, `1.69` PF), `mom+2x` (`+924.9%`, `1.62` PF), and `mom+3x` (`+741.0%`, `1.42` PF) — **REJECT**.
  - **`sma50_dynamic_bounce` blend**: `0.933` daily correlation with `momentum_12m`; blending worsened every risk-adjusted metric vs `100% momentum_12m`.
- **Swing/Trend Candidates & Exit Sweep (9Y Nifty 200, daily `< SMA200` harness, `0.25%/side`, no max-hold cap)**:
  - **Controlled Donchian 55 exit sweep (fixed `4 ATR` initial stop)**: **`lo20` (`+750.0%`, `26.6%` CAGR, `-23.9%` DD, `1.51` Sharpe, `716` tr, `2.00` PF)** beat `6T+sma200` (`25.2%`, `-24.2%`, `1.43`), `8T+sma200` (`23.7%`, `-26.0%`, `1.32`), and `10T+sma200` (`24.4%`, `-25.4%`, `1.34`, `2.89` PF from lower turnover only). Kept as `donchian55_breakout.json` (`4 ATR` stop, `low_20` trailing channel).
  - **VCP deep audit (`4 ATR + 8 ATR trail + SMA200`)**: **`+348.4%`, `18.0%` CAGR, `-18.5%` DD, `1.38` Sharpe, `3.59` PF, `42.6%` idle cash, `31.4%` ROIC**, top-5 share `40.0%`; **survives dropping top-5 winner symbols (`+224.7%`, `13.9%` CAGR, `3.15` PF, `-17.8%` DD)**. Very bursty by year (`2018 -4.3%`, `2019 -5.7%`, `2021 +68.8%`, `2023 +54.4%`, `2024 +53.0%`, `2026 -8.6%`). Kept as `vcp_contraction_trend.json`.
  - Daily return correlations: `mom`–`don55` **`0.808`**, `mom`–`vcp` **`0.721`**, `don55`–`vcp` **`0.728`**.
- **Multi-Strategy Portfolio Construction (9Y + 24×3Y rolling, `₹10L + ₹1L/mo`)**:
  - **Shared-pool 20-slot waterfalls**: ALL lost badly to `100% mom` (`+1,333.8%`, `1.55` Sh, `20.8%` worst XIRR): `VCP→Don55` (`+652.9%`, `13.8%`), `VCP→Mom` (`+770.3%`, `19.8%`), `VCP→Don55→Mom` (`+733.8%`, `12.3%`, **`vcp -₹2.0L`**), `Mom→VCP→Don55` (`+651.5%`, `14.1%`, **`vcp -₹2.0L`**). Breakouts crowd out top `mom` picks and deduplication leaves VCP with leftover setups — **REJECT**.
  - **Proportional 20-total-slot independent sleeves** (`16/4`, `14/6`, `10/5/5`, `7/7/6`, no borrowing/dedup): ALL underperformed `100% mom (20)` on CAGR, MaxDD (`-31.2%` to `-33.6%` vs `-28.9%`), Sharpe, Calmar, ROIC, and worst 3Y XIRR (`12.2%–17.5%` vs `20.8%`) — squeezing sleeves to 4–14 slots caused concentration (`Mom 7` = `-41.6%` DD!) and erased VCP's cash buffer.
  - **Full-breadth `20`-slot independent sleeves** (`20/20` or `20/20/20` = 40–60 total positions): genuine diversification! (`Mom 30 slots` fell to `28.5%` / `1.47` Sh / `1.05` Calmar.) `50/25/25 (20/20/20)` achieved `29.7%` CAGR, **`-22.4%` 9Y DD** (`-20.6%` worst 3Y DD vs `-26.6%`), **`1.62` 9Y Sh** (`2.03` med 3Y Sh), **`1.33` Calmar** — **but worst 3Y XIRR STILL fell (`14.8%` vs `20.8%`)**. **Verdict:** keep live ₹10L Paper Bot on `100% momentum_12m (20 slots)`; park `donchian55_breakout` & `vcp_contraction_trend` for future larger-capital (`₹25L+`) full-breadth multi-sleeve accounts.

## 5. Current Status & Next Research Priorities
- **Live right now**: `EshanDeb/stock-finder-trader` GitHub Action + Discord webhook + live raw-GitHub UI sync all verified green. **Freeze live Paper Bot rules for 4–8 weeks** to collect unbiased forward data vs. `MOM30IETF`, `NIFTYBEES`, `JUNIORBEES`, `MIDSMALL`, `ALPHAETF`.
- **Untested high-value research ideas (test strictly offline on 10Y Nifty 200 before adopting)**:
  1. **Skip-1-Month Momentum** (`ret_{12-1} = P_{t-21}/P_{t-252}-1`, `ret_{6-1} = P_{t-21}/P_{t-126}-1`) vs. plain `ret_252`.
  2. **Equal-Risk ATR Position Sizing** (`qty = (Equity * Risk%) / (4 * ATR)`, capped at `₹50k` / `5%`) vs. flat `₹50k` (addresses `MENONBE` `-25.6%` stop vs `LAURUSLABS` `-11.3%` stop).
  3. **Market Breadth Soft Throttle** (`% of universe > SMA200 < 40%` → half-size buys instead of blocking completely).
  4. **Dynamic Compounding Slot Size** in `paper_bot.py` (`equity / 20` vs. fixed `₹50k`) once forward testing completes.
- **Optional engineering upgrades (not urgent)**:
  - Install `google-genai` to add live Google Search grounding to `stock_analyzer/veto.py`.
  - Add 3-attempt push retry + `git rebase --abort` safeguard in `.github/workflows/paper_bot.yml`.
