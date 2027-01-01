export interface StrategyInfo {
  key: string;
  name: string;
  description: string;
  exit_reasons: string[];
  stop_atr_mult?: number;
  trail_atr_mult?: number | null;
  default: boolean;
  custom?: boolean;
  hypothesis?: string;
}

export interface CustomStrategyDraftResponse {
  spec: Record<string, unknown>;
  human_summary: {
    entry: string;
    exit: string;
    trim: string | null;
    stop_atr_mult: number;
    trailing_chandelier_mult: number | null;
    max_bars: number | null;
  };
  fields_used: string[];
  warnings: string[];
  research_check: {
    status: string;
    message?: string;
    result?: {
      expr: string;
      verdict: string;
      train: { n: number; coverage: number; lift: number | null; good_rate: number; fwd_ret_60: number | null };
      test: { n: number; coverage: number; lift: number | null; good_rate: number; fwd_ret_60: number | null };
    };
  } | null;
  model: string;
}

export interface BacktestUniverseInfo {
  key: string;
  label: string;
  count: number;
  available: boolean;
}

export interface BacktestStockRow {
  symbol: string;
  trades: number;
  wins: number;
  win_rate: number;
  realized_pnl: number;
  unrealized_pnl: number;
  total_pnl: number;
  avg_pnl_pct: number;
  avg_bars_held: number;
  open_qty: number;
  last_close: number | null;
  status: "open" | "closed";
}

export interface BacktestRunResponse {
  strategy: string;
  mode: "unified" | "fixed" | "tranche";
  universe_source: string;
  universe_size: number;
  requested_symbols: number;
  skipped_symbols: number;
  slots_used: number;
  start_date: string;
  end_date: string;
  years: number;
  total_contributed: number;
  initial_capital?: number;
  monthly_addition?: number;
  final_equity: number;
  after_tax_equity?: number;
  after_tax_return_pct?: number;
  est_tax_total?: number;
  top5_share_pct?: number | null;
  slot_sizing?: string;
  paper_bot_rules?: boolean;
  benchmarks_summary?: Array<{
    symbol: string;
    start_date: string;
    start_price: number;
    last_price: number;
    value: number;
    return_pct: number;
    partial_history: boolean;
  }>;
  nav_history?: Array<{
    date: string;
    bot_equity: number;
    benchmarks: Record<string, number>;
  }>;
  nav_end?: number;
  total_return_pct: number;
  cagr_pct: number | null;
  xirr_pct: number | null;
  max_drawdown_pct: number;
  sharpe: number | null;
  round_trips: number;
  win_rate: number;
  profit_factor: number | null;
  avg_bars_held: number;
  open_positions: number;
  avg_cash_pct: number;
  total_costs: number;
  benchmark_return_pct: number | null;
  benchmark_cagr_pct: number | null;
  benchmark_xirr_pct: number | null;
  ew_bh_return_pct: number;
  survivorship_warning: string;
  per_stock: BacktestStockRow[];
  open_positions_detail: Array<{
    symbol: string;
    entry_date: string;
    entry_price: number;
    qty: number;
    cost: number;
    last_close: number;
    unrealized_pnl: number;
    unrealized_pnl_pct: number;
  }>;
  trade_count: number;
}

export interface BacktestRollingResponse {
  strategy: string;
  window_months: number;
  n_windows: number;
  n_slots: number;
  initial_capital: number;
  monthly_addition: number;
  universe_source: string;
  summary: {
    median_xirr_pct: number | null;
    worst_xirr_pct: number | null;
    best_xirr_pct: number | null;
    median_nav_dd_pct: number | null;
    worst_nav_dd_pct: number | null;
    best_nav_dd_pct: number | null;
    median_nifty_xirr_pct: number | null;
    worst_nifty_xirr_pct: number | null;
    best_nifty_xirr_pct: number | null;
    beats_nifty: number;
    total_windows: number;
  };
  windows: Array<{
    start_date: string;
    end_date: string;
    xirr_pct: number | null;
    nifty_sip_xirr_pct: number | null;
    nav_max_dd_pct: number;
    nav_end: number;
    sharpe: number | null;
    avg_cash_pct: number;
    beats_nifty: boolean | null;
  }>;
}

export interface BacktestStockChartResponse {
  symbol: string;
  strategy: string;
  bars: BarPoint[];
  trades: Array<{
    symbol: string;
    entry_date: string;
    exit_date: string;
    entry_price: number;
    exit_price: number;
    qty: number;
    pnl: number;
    pnl_pct: number;
    bars_held: number;
    reason: string;
  }>;
  open_positions: Array<{
    symbol: string;
    entry_date: string;
    entry_price: number;
    qty: number;
    cost: number;
    last_close: number;
    unrealized_pnl: number;
    unrealized_pnl_pct: number;
  }>;
}

export interface PaperBotHolding {
  symbol: string;
  qty: number;
  avg_cost: number;
  last_close: number;
  market_value: number;
  weight_pct: number;
  unrealized_pnl: number;
  unrealized_pnl_pct: number;
  entry_date: string | null;
  initial_stop: number;
  trail_stop: number;
  effective_stop: number;
  rank: number | null;
  alloc_verdict: string;
}

export interface PaperBotEventBrief {
  advisory_verdict: string;
  confidence: string;
  risk_flags: string[];
  summary: string;
  earnings?: { date: string; days_away: number } | null;
  earnings_backed?: string;
  headlines: { title: string; date: string; source: string; url: string }[];
  tape_flags?: { ext_sma200_pct?: number | null; heavy_down_days_10d?: number };
  model?: string | null;
  llm_used?: boolean;
}

export interface PaperBotPendingOrder {
  action: "BUY" | "SELL" | "TRIM";
  symbol: string;
  signal_date: string;
  budget?: number;
  qty?: number;
  est_qty?: number;
  est_price?: number;
  limit_price?: number;
  stop_ref?: number;
  reason: string;
  rank: number | null;
  alloc_verdict?: string;
  event_brief?: PaperBotEventBrief;
}

export interface PaperBotBenchmark {
  symbol: string;
  start_price: number | null;
  last_price: number | null;
  value: number;
  return_pct: number;
}

export interface PaperBotNavRow {
  date: string;
  bot_equity: number;
  bot_cash: number;
  bot_invested: number;
  bot_ret_pct: number;
  bot_open_count: number;
  benchmarks: Record<string, number>;
}

export interface PaperBotTrade {
  date: string;
  action: "BUY" | "SELL" | "TRIM";
  symbol: string;
  qty: number;
  price: number;
  gross: number;
  costs: number;
  net: number;
  pnl: number;
  pnl_pct: number;
  hold_days: number;
  reason: string;
  verdict: string;
  est_tax: number;
}

export interface PaperBotSnapshot {
  config: {
    universe: string;
    initial_capital: number;
    monthly_addition?: number;
    slot_sizing?: string;
    slot_size: number;
    half_slot_size: number;
    max_slots: number;
    max_deployed_pct: number;
    max_new_buys_per_day: number;
    exit_rank: number;
    min_avg_value_cr: number;
    near_high_pct: number;
    benchmarks: string[];
    strategy: string;
  };
  llm_configured?: boolean;
  sync_source?: string;
  sync_note?: string;
  last_run_date: string | null;
  last_run_at: string | null;
  last_run_summary: string;
  last_universe_size: number;
  last_universe_source: string | null;
  last_screen_passed: number;
  last_market_above_200: boolean | null;
  last_nifty_close: number | null;
  last_nifty_sma_200: number | null;
  equity: number;
  cash: number;
  invested: number;
  total_contributed?: number;
  nav?: number;
  effective_slot_size?: number;
  deployed_pct: number;
  total_return_pct: number;
  realized_pnl: number;
  unrealized_pnl: number;
  est_tax_total: number;
  total_costs: number;
  after_tax_equity: number;
  after_tax_return_pct: number;
  holdings: PaperBotHolding[];
  pending_orders: PaperBotPendingOrder[];
  benchmarks: PaperBotBenchmark[];
  nav_history: PaperBotNavRow[];
  trades: PaperBotTrade[];
  last_screen_top: Array<{
    rank: number;
    symbol: string;
    close: number;
    ret_252_pct: number;
    rs_252_pct: number;
    ret_126_pct: number;
    pct_from_high: number | null;
    avg_val_20_cr: number;
    stop_ref: number | null;
    held: boolean;
  }>;
  last_veto_checks: Array<{
    symbol: string;
    verdict: string;
    multiplier: number;
    confidence: string;
    risk_flags: string[];
    earnings_backed: string;
    summary: string;
    llm_used: boolean;
  }>;
  active_vetoes?: Array<{
    symbol: string;
    reason: string;
    added_at?: string;
    until?: string;
  }>;
  veto_log?: Array<{
    date: string;
    symbol: string;
    skip_price: number;
    limit_price?: number;
    last_close?: number;
    return_since_pct?: number;
    reason: string;
  }>;
}

export interface PaperBotBacktestResponse {
  strategy?: string;
  universe: string;
  universe_source: string;
  universe_size: number;
  months: number;
  start_date: string;
  end_date: string;
  trading_days: number;
  initial_capital: number;
  final_equity: number;
  total_return_pct: number;
  after_tax_equity: number;
  after_tax_return_pct: number;
  realized_pnl: number;
  unrealized_pnl: number;
  est_tax_total: number;
  total_costs: number;
  max_drawdown_pct: number;
  buys: number;
  sells: number;
  trims: number;
  win_rate_pct: number;
  open_positions: number;
  top5_share_pct?: number | null;
  top_winners?: Array<{ symbol: string; total_pnl: number; trades: number; status: "open" | "closed" }>;
  bottom_losers?: Array<{ symbol: string; total_pnl: number; trades: number; status: "open" | "closed" }>;
  benchmarks: PaperBotBenchmark[];
  nav_history: PaperBotNavRow[];
  trades: Array<{
    date: string;
    action: "BUY" | "SELL" | "TRIM";
    symbol: string;
    qty: number;
    price: number;
    costs: number;
    pnl: number;
    pnl_pct: number;
    hold_days: number;
    reason: string;
    est_tax: number;
  }>;
  bias_note: string;
}

export interface FinderHolding {
  symbol: string;
  qty: number;
  avg_cost: number;
}

export interface FinderAction {
  action: "SELL" | "TRIM" | "BUY" | "TOP_UP";
  symbol: string;
  qty: number;
  price: number;
  amount: number;
  rank: number | null;
  reason: string;
  stop_ref: number | null;
}

export interface FinderResponse {
  as_of: string | null;
  strategy: string;
  universe_source: string;
  universe_size: number;
  skipped_etfs?: string[];
  n_slots: number;
  exit_rank: number;
  warnings?: string[];
  cash: number;
  holdings_value: number;
  total_equity: number;
  target_per_slot: number;
  init_atr_mult: number;
  market_filter_used: boolean;
  market_above_200: boolean;
  nifty_close: number | null;
  nifty_sma_200: number | null;
  entries_allowed: boolean;
  actions: FinderAction[];
  held_status: Array<{
    symbol: string;
    qty: number;
    avg_cost: number;
    close: number;
    market_value: number;
    weight_pct: number;
    unrealized_pnl: number;
    pnl_pct: number;
    rank: number | null;
    passes_entry: boolean;
    status: "HOLD" | "TOP_UP" | "TRIM" | "SELL";
    reason: string;
  }>;
  ranked_top: Array<{
    rank: number;
    symbol: string;
    close: number | null;
    ret_252_pct: number | null;
    rs_252_pct: number | null;
    ret_126_pct: number | null;
    sma_200: number | null;
    pct_from_52w_high: number | null;
    avg_val_20_cr?: number | null;
    lc_10d?: boolean;
    stop_ref: number | null;
    stop_risk_pct?: number | null;
    passes_entry: boolean;
    held: boolean;
  }>;
}

export interface StrategyCompareResponse {
  symbol: string;
  start_date: string;
  end_date: string;
  sizing: string;
  candidate: { key: string; name: string; summary: ReplayResponse["summary"] };
  baseline: { key: string; name: string; summary: ReplayResponse["summary"] };
}

export interface CheckItem {
  name: string;
  group: string;
  passed: boolean | null;
  status: "PASS" | "FAIL" | "NA";
  detail: string;
  values: Record<string, unknown>;
}

export interface ExitSignalItem {
  name: string;
  active: boolean;
  detail: string;
}

export interface TradePlanData {
  entry: number;
  buy_stop_trigger: number;
  stop: number;
  stop_basis: string;
  risk_per_share: number;
  risk_pct: number;
  breakout_level: number | null;
  target: number;
  target_basis: string;
  reward_risk: number;
  expected_bars: number;
  time_stop: string;
  trailing_stop: string;
  exit_model: string;
  exit_rule?: string;
}

export interface SignalData {
  symbol: string;
  strategy: { key: string; name: string };
  as_of: string;
  bars: number;
  close: number;
  signal: "BUY" | "WAIT" | "SELL";
  reason: string;
  confidence: "HIGH" | "MEDIUM" | "LOW";
  confluence_score: number;
  layers: Record<string, boolean>;
  checks: CheckItem[];
  exit_signals: ExitSignalItem[];
  trade_plan: TradePlanData | null;
  notes: string[];
  config: Record<string, unknown>;
}

export interface BarPoint {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  sma_short?: number | null;
  sma_mid?: number | null;
  sma_long?: number | null;
  ema_short?: number | null;
  bb_upper?: number | null;
  bb_mid?: number | null;
  bb_lower?: number | null;
  prior_high?: number | null;
  chandelier?: number | null;
  pivot_high?: boolean;
  pivot_low?: boolean;
  vol_sma?: number | null;
  rsi?: number | null;
  macd?: number | null;
  macd_signal?: number | null;
  macd_hist?: number | null;
  obv?: number | null;
  bench_close?: number | null;
}

export interface SeriesResponse {
  symbol: string;
  strategy: { key: string; name: string };
  bars: BarPoint[];
  signal: SignalData;
  config: {
    short_ma: number;
    mid_ma: number;
    long_ma: number;
    breakout_lookback: number;
    chandelier_mult: number;
    rsi_low: number;
    rsi_high: number;
    volume_mult: number;
  };
}

export interface ReplayStep {
  time: string;
  close: number;
  signal: string;
  confidence: string;
  score: number;
  layers: Record<string, boolean>;
  triggers: string[];
  checks: Record<string, string>;
  exit_warnings: string[];
  actions: Array<Record<string, unknown>>;
  position: {
    lots: number;
    entry_time: string;
    last_add_time: string;
    avg_entry: number;
    qty: number;
    deployed: number;
    stop: number;
    initial_stop: number;
    unrealized_pnl: number;
    unrealized_pnl_pct: number;
    r_multiple: number;
  } | null;
  equity: number;
  pnl: number;
  deployed_peak: number;
}

export interface ReplayResponse {
  symbol: string;
  strategy: { key: string; name: string };
  start_index: number;
  start_date: string;
  end_date: string;
  bars: BarPoint[];
  steps: ReplayStep[];
  trades: Array<Record<string, unknown>>;
  summary: {
    capital_base: number;
    total_pnl: number;
    total_return_pct: number;
    realized_pnl: number;
    unrealized_pnl: number;
    total_bought: number;
    total_sold: number;
    peak_net_invested: number;
    xirr_pct: number | null;
    matched_bh_pnl: number;
    matched_bh_xirr_pct: number | null;
    trades: number;
    round_trips: number;
    wins: number;
    win_rate: number;
    profit_factor: number | null;
    avg_r: number;
    max_drawdown_pct: number;
    buy_hold_return_pct: number;
    open_position: ReplayStep["position"];
    sizing: string;
  };
}

export async function http<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (res.status === 204) {
    return undefined as T;
  }
  const ct = res.headers.get("content-type") || "";
  if (!ct.includes("application/json")) {
    const text = await res.text();
    throw new Error(
      `Expected JSON from ${url} (HTTP ${res.status}), got ${ct || "unknown content-type"}. ` +
        `Check that the FastAPI server is running on 127.0.0.1:8000 and Vite proxy includes this route. ` +
        `Snippet: ${text.slice(0, 120)}`
    );
  }
  const data = await res.json();
  if (!res.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : JSON.stringify(data);
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return data as T;
}

// Same-day browser cache (in-memory Map + sessionStorage fallback) so tab switches & refreshes are instant.
const _MEM_CACHE = new Map<string, unknown>();
const _CACHE_PREFIX = "sa_apicache_v5:";

function _todayKey(): string {
  return new Date().toISOString().slice(0, 10);
}

function _makeCacheKey(url: string, body?: unknown): string {
  return `${_CACHE_PREFIX}${_todayKey()}|${url}|${body === undefined ? "" : JSON.stringify(body)}`;
}

export function clearApiCache(substring?: string): void {
  for (const k of Array.from(_MEM_CACHE.keys())) {
    if (!substring || k.includes(substring)) {
      _MEM_CACHE.delete(k);
    }
  }
  try {
    for (let i = sessionStorage.length - 1; i >= 0; i--) {
      const k = sessionStorage.key(i);
      if (k && k.startsWith(_CACHE_PREFIX) && (!substring || k.includes(substring))) {
        sessionStorage.removeItem(k);
      }
    }
  } catch {
    // ignore storage access issues
  }
}

async function cachedHttp<T>(url: string, init?: RequestInit, cacheBody?: unknown): Promise<T> {
  const key = _makeCacheKey(url, cacheBody);
  if (_MEM_CACHE.has(key)) {
    return _MEM_CACHE.get(key) as T;
  }
  try {
    const raw = sessionStorage.getItem(key);
    if (raw) {
      const parsed = JSON.parse(raw) as T;
      _MEM_CACHE.set(key, parsed);
      return parsed;
    }
  } catch {
    // ignore corrupt/unavailable sessionStorage
  }

  const data = await http<T>(url, init);
  _MEM_CACHE.set(key, data);
  try {
    sessionStorage.setItem(key, JSON.stringify(data));
  } catch {
    // quota exceeded: in-memory Map still serves this tab instantly
  }
  return data;
}

export const api = {
  health: () =>
    http<{
      status: string;
      llm_configured?: boolean;
      llm_model?: string;
      strategies: string[];
    }>("/health"),
  strategies: () => http<{ strategies: StrategyInfo[]; default: string }>("/strategies"),
  customCatalog: () =>
    http<{
      catalog: {
        base_indicators: Record<string, string>;
        research_features: Record<string, string>;
        parameterized: Array<{ pattern: string; kind: string; min: number; max: number; description: string }>;
        operators: string[];
      };
      llm_configured: boolean;
      llm_model: string;
      builtin_keys: string[];
    }>("/strategies/custom/catalog"),
  draftStrategy: (body: {
    prompt: string;
    existing_key?: string;
    existing_spec?: Record<string, unknown>;
    run_research_check?: boolean;
    log_research?: boolean;
  }) =>
    http<CustomStrategyDraftResponse>("/strategies/custom/draft", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  getCustomStrategy: (key: string) =>
    http<{
      spec: Record<string, unknown>;
      human_summary: CustomStrategyDraftResponse["human_summary"];
      fields_used: string[];
    }>(`/strategies/custom/${encodeURIComponent(key)}`),
  saveCustomStrategy: async (spec: Record<string, unknown>) => {
    const res = await http<{
      saved: boolean;
      spec: Record<string, unknown>;
      human_summary: CustomStrategyDraftResponse["human_summary"];
      fields_used: string[];
      strategies: StrategyInfo[];
    }>("/strategies/custom", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ spec }),
    });
    clearApiCache("/strategies");
    return res;
  },
  deleteCustomStrategy: async (key: string) => {
    const res = await http<void>(`/strategies/custom/${encodeURIComponent(key)}`, { method: "DELETE" });
    clearApiCache("/strategies");
    return res;
  },
  compareCustomStrategy: (body: {
    symbol: string;
    spec: Record<string, unknown>;
    start: string;
    years?: number;
    sizing?: string;
    cash?: number;
    trim_amount?: number;
    sell_fraction?: number;
    strict_strategy_exit?: boolean;
    baseline?: string;
  }) =>
    http<StrategyCompareResponse>("/strategies/custom/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  series: (symbol: string, years: number, longMa: number, strategy: string) =>
    cachedHttp<SeriesResponse>(
      `/series/${encodeURIComponent(symbol)}?years=${years}&long_ma=${longMa}&strategy=${encodeURIComponent(strategy)}`
    ),
  replay: (params: Record<string, string | number | boolean>) => {
    const { symbol, ...rest } = params;
    const qs = new URLSearchParams(
      Object.entries(rest).map(([k, v]) => [k, String(v)])
    ).toString();
    return cachedHttp<ReplayResponse>(`/replay/${encodeURIComponent(String(symbol))}?${qs}`);
  },
  backtestUniverses: () =>
    http<{
      universes: BacktestUniverseInfo[];
      portfolio_presets: string[];
      portfolio_preset_labels?: Record<string, string>;
    }>("/backtest/universes"),
  backtestFetchNifty200: async () => {
    const res = await http<{ fetched: number; universes: BacktestUniverseInfo[] }>("/backtest/fetch-nifty200", {
      method: "POST",
    });
    clearApiCache("/backtest/universes");
    return res;
  },
  backtestRun: async (body: {
    strategy: string;
    use_ranked_preset: boolean;
    universe: string;
    years: number;
    mode: "unified" | "fixed" | "tranche";
    n_slots: number;
    capital: number;
    tranche_amount: number;
    monthly_addition?: number;
    trim_above_pct?: number | null;
    trim_to_pct?: number;
    top_up_winners?: boolean;
    slot_sizing?: "compounding" | "fixed";
    paper_bot_rules?: boolean;
    top_n_display?: number;
  }) => {
    // Always hit /backtest/run on click? Check cache, but note stock charts depend on backend _LAST_BACKTEST.
    clearApiCache("/backtest/stock/");
    return http<BacktestRunResponse>("/backtest/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },
  backtestRolling: (body: {
    strategy: string;
    use_ranked_preset: boolean;
    universe: string;
    years: number;
    n_slots: number;
    capital: number;
    monthly_addition: number;
    window_months?: number;
    n_windows?: number;
    trim_above_pct?: number | null;
    trim_to_pct?: number;
    top_up_winners?: boolean;
    slot_sizing?: "compounding" | "fixed";
    paper_bot_rules?: boolean;
    top_n_display?: number;
  }) =>
    cachedHttp<BacktestRollingResponse>(
      "/backtest/rolling",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
      body
    ),
  backtestExport: () => http<Record<string, unknown>>("/backtest/export"),
  backtestStockChart: (symbol: string, years: number) =>
    cachedHttp<BacktestStockChartResponse>(
      `/backtest/stock/${encodeURIComponent(symbol)}?years=${years}`
    ),
  finderRun: (body: {
    universe?: string;
    symbols_text: string;
    strategy: string;
    years?: number;
    cash: number;
    holdings: FinderHolding[];
    n_slots: number;
    exit_rank?: number;
    trim_above_pct?: number | null;
    trim_to_pct?: number;
    top_up_winners?: boolean;
    top_n_display?: number;
  }) =>
    cachedHttp<FinderResponse>(
      "/finder/run",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
      body
    ),
  paperBotStatus: (sync: boolean = true) => http<PaperBotSnapshot>(`/paper-bot/status?sync=${sync ? "true" : "false"}`),
  paperBotVeto: (body: { symbol: string; reason: string; days?: number }) =>
    http<{
      ok: boolean;
      symbol: string;
      active_vetoes: Record<string, { reason: string; added_at?: string; until?: string }>;
    }>("/paper-bot/veto", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  paperBotRemoveVeto: (symbol: string) =>
    http<{
      ok: boolean;
      symbol: string;
      active_vetoes: Record<string, { reason: string; added_at?: string; until?: string }>;
    }>(`/paper-bot/veto/${encodeURIComponent(symbol)}`, {
      method: "DELETE",
    }),
  paperBotRun: (body: { with_gemini: boolean; refresh_universe?: boolean }) =>
    http<PaperBotSnapshot>("/paper-bot/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  paperBotReset: (body: {
    initial_capital: number;
    slot_size: number;
    max_slots: number;
    max_deployed_pct: number;
  }) =>
    http<PaperBotSnapshot>("/paper-bot/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  paperBotBacktest: (body: {
    months: number;
    universe: string;
    strategy?: string;
    initial_capital: number;
    slot_size: number;
    max_slots: number;
    max_new_buys_per_day?: number;
    max_deployed_pct?: number;
  }) =>
    http<PaperBotBacktestResponse>("/paper-bot/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  researchStatus: () => http<Record<string, unknown>>("/research/status"),
  researchBuild: (body: Record<string, unknown>) =>
    http<Record<string, unknown>>("/research/build", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  researchFeatures: (split: string) =>
    http<{ split: string; features: Array<Record<string, unknown>> }>(
      `/research/features?split=${encodeURIComponent(split)}`
    ),
  researchFeature: (name: string, split: string) =>
    http<Record<string, unknown>>(
      `/research/feature/${encodeURIComponent(name)}?split=${encodeURIComponent(split)}`
    ),
  researchRule: (body: { expr: string; why: string; split: string; log: boolean }) =>
    http<Record<string, unknown>>("/research/rule", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  researchLog: () => http<{ entries: Array<Record<string, unknown>> }>("/research/log"),
  researchTrades: () => http<{ files: string[] }>("/research/trades"),
  researchLosses: (trades: string) =>
    http<Record<string, unknown>>(`/research/losses?trades=${encodeURIComponent(trades)}`),
};