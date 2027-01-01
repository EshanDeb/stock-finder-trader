import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  LineSeries,
  SeriesMarker,
  Time,
} from "lightweight-charts";
import {
  api,
  BacktestRollingResponse,
  BacktestRunResponse,
  BacktestStockChartResponse,
  BacktestStockRow,
  BacktestUniverseInfo,
  StrategyInfo,
} from "../api";

interface Props {
  strategies: StrategyInfo[];
  defaultStrategy?: string;
}

type SortKey = "total_pnl" | "win_rate" | "trades" | "avg_pnl_pct" | "avg_bars_held" | "symbol";

function fmtInr(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `₹${Math.round(v).toLocaleString("en-IN")}`;
}

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${v.toFixed(1)}%`;
}

function StaticBacktestChart({ data }: { data: BacktestStockChartResponse }) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el || data.bars.length === 0) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: 360,
      layout: { background: { type: ColorType.Solid, color: "#ffffff" }, textColor: "#1c1b18" },
      grid: { vertLines: { color: "#f0efe9" }, horzLines: { color: "#f0efe9" } },
      rightPriceScale: { borderColor: "#e5e4df" },
      timeScale: { borderColor: "#e5e4df" },
    });

    const candles = chart.addSeries(CandlestickSeries, {
      upColor: "#0ca30c",
      downColor: "#d03b3b",
      borderVisible: false,
      wickUpColor: "#0ca30c",
      wickDownColor: "#d03b3b",
    });
    candles.setData(
      data.bars.map((b) => ({
        time: b.time as Time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );

    const sma50 = chart.addSeries(LineSeries, { color: "#eb6834", lineWidth: 1, priceLineVisible: false });
    sma50.setData(
      data.bars
        .filter((b) => b.sma_mid !== null && b.sma_mid !== undefined)
        .map((b) => ({ time: b.time as Time, value: Number(b.sma_mid) }))
    );

    const sma200 = chart.addSeries(LineSeries, { color: "#4a3aa7", lineWidth: 1, priceLineVisible: false });
    sma200.setData(
      data.bars
        .filter((b) => b.sma_long !== null && b.sma_long !== undefined)
        .map((b) => ({ time: b.time as Time, value: Number(b.sma_long) }))
    );

    const markers: SeriesMarker<Time>[] = [];
    for (const t of data.trades) {
      markers.push({
        time: t.entry_date as Time,
        position: "belowBar",
        color: "#0ca30c",
        shape: "arrowUp",
        text: `BUY ${Math.round(t.entry_price)}`,
      });
      markers.push({
        time: t.exit_date as Time,
        position: "aboveBar",
        color: t.pnl >= 0 ? "#2a78d6" : "#d03b3b",
        shape: "arrowDown",
        text: `SELL ${t.pnl >= 0 ? "+" : ""}${Math.round(t.pnl_pct)}%`,
      });
    }
    for (const o of data.open_positions) {
      markers.push({
        time: o.entry_date as Time,
        position: "belowBar",
        color: "#0ca30c",
        shape: "arrowUp",
        text: `OPEN ${Math.round(o.entry_price)}`,
      });
    }
    markers.sort((a, b) => String(a.time).localeCompare(String(b.time)));
    createSeriesMarkers<Time>(candles, markers);
    chart.timeScale().fitContent();

    const ro = new ResizeObserver(() => {
      chart.applyOptions({ width: el.clientWidth });
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.remove();
    };
  }, [data]);

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <h3 style={{ margin: 0 }}>
          {data.symbol} — {data.strategy} Trades
        </h3>
        <span className="muted">
          {data.trades.length} closed · {data.open_positions.length} open
        </span>
      </div>
      <div ref={ref} style={{ width: "100%", height: 360, marginTop: 8 }} />
      {(data.trades.length > 0 || data.open_positions.length > 0) && (
        <table style={{ marginTop: 12 }}>
          <thead>
            <tr>
              <th>Entry Date</th>
              <th>Exit Date</th>
              <th>Entry ₹</th>
              <th>Exit ₹</th>
              <th>Qty</th>
              <th>PnL ₹</th>
              <th>PnL %</th>
              <th>Bars</th>
              <th>Reason</th>
            </tr>
          </thead>
          <tbody>
            {data.open_positions.map((o, i) => (
              <tr key={`open-${i}`}>
                <td>{o.entry_date}</td>
                <td><span className="badge good">OPEN</span></td>
                <td>{o.entry_price.toFixed(2)}</td>
                <td>{o.last_close.toFixed(2)}</td>
                <td>{o.qty}</td>
                <td style={{ color: o.unrealized_pnl >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                  {fmtInr(o.unrealized_pnl)}
                </td>
                <td>{fmtPct(o.unrealized_pnl_pct)}</td>
                <td>—</td>
                <td className="muted">unrealized</td>
              </tr>
            ))}
            {data.trades.map((t, i) => (
              <tr key={i}>
                <td>{t.entry_date}</td>
                <td>{t.exit_date}</td>
                <td>{t.entry_price.toFixed(2)}</td>
                <td>{t.exit_price.toFixed(2)}</td>
                <td>{t.qty}</td>
                <td style={{ color: t.pnl >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                  {fmtInr(t.pnl)}
                </td>
                <td>{fmtPct(t.pnl_pct)}</td>
                <td>{t.bars_held}</td>
                <td className="muted">{t.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

const ETF_COLORS: Record<string, string> = {
  "MOM30IETF.NS": "#eb6834",
  "NIFTYBEES.NS": "#4a3aa7",
  "JUNIORBEES.NS": "#0d9488",
  "MIDSMALL.NS": "#b45309",
  "ALPHAETF.NS": "#be185d",
};

function EquityCurveChart({ rows }: { rows: Array<{ date: string; bot_equity: number; benchmarks: Record<string, number> }> }) {
  const ref = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el || rows.length < 2) return;
    const chart = createChart(el, {
      width: el.clientWidth,
      height: 260,
      layout: { background: { type: ColorType.Solid, color: "#ffffff" }, textColor: "#1c1b18" },
      grid: { vertLines: { color: "#f0efe9" }, horzLines: { color: "#f0efe9" } },
      rightPriceScale: { borderColor: "#e5e4df" },
      timeScale: { borderColor: "#e5e4df" },
    });
    const bot = chart.addSeries(LineSeries, { color: "#2563eb", lineWidth: 2, title: "Strategy" });
    bot.setData(rows.map((r) => ({ time: r.date as Time, value: r.bot_equity })));
    for (const sym of Object.keys(ETF_COLORS)) {
      const pts = rows
        .filter((r) => r.benchmarks && r.benchmarks[sym] !== undefined)
        .map((r) => ({ time: r.date as Time, value: r.benchmarks[sym] }));
      if (pts.length >= 2) {
        chart
          .addSeries(LineSeries, { color: ETF_COLORS[sym], lineWidth: 1, title: sym.replace(/\.NS$/i, "") })
          .setData(pts);
      }
    }
    chart.timeScale().fitContent();
    const ro = new ResizeObserver(() => chart.applyOptions({ width: el.clientWidth }));
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.remove();
    };
  }, [rows]);
  return <div ref={ref} style={{ width: "100%", height: 260, marginTop: 10 }} />;
}

export default function Backtest({ strategies, defaultStrategy }: Props) {
  const [universes, setUniverses] = useState<BacktestUniverseInfo[]>([]);
  const [presets, setPresets] = useState<string[]>([]);
  const [presetLabels, setPresetLabels] = useState<Record<string, string>>({});
  const [universe, setUniverse] = useState<string>("nifty200");
  const [selectedStrategy, setSelectedStrategy] = useState<string>("momentum_12m");
  const [years, setYears] = useState<number>(10);
  const [slots, setSlots] = useState<number>(20);
  const [capital, setCapital] = useState<number>(1000000);
  const [monthlyAddition, setMonthlyAddition] = useState<number>(0);
  const [slotSizing, setSlotSizing] = useState<"compounding" | "fixed">("compounding");
  const [paperBotRules, setPaperBotRules] = useState<boolean>(true);
  const [capTrim, setCapTrim] = useState<boolean>(true);
  const [topUpWinners, setTopUpWinners] = useState<boolean>(false);

  const [result, setResult] = useState<BacktestRunResponse | null>(null);
  const [rolling, setRolling] = useState<BacktestRollingResponse | null>(null);
  const [selectedStock, setSelectedStock] = useState<BacktestStockChartResponse | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("total_pnl");
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [search, setSearch] = useState<string>("");
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean>(false);

  const chartAnchorRef = useRef<HTMLDivElement | null>(null);

  const refreshUniverses = () => {
    api
      .backtestUniverses()
      .then((res) => {
        setUniverses(res.universes);
        setPresets(res.portfolio_presets);
        setPresetLabels(res.portfolio_preset_labels || {});
        if (defaultStrategy && res.portfolio_presets.includes(defaultStrategy)) {
          setSelectedStrategy(defaultStrategy);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    refreshUniverses();
  }, []);

  const handleFetchNifty200 = async () => {
    setLoading("fetch");
    setError(null);
    try {
      const res = await api.backtestFetchNifty200();
      setUniverses(res.universes);
      setUniverse("nifty200");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const isPreset = presets.includes(selectedStrategy);
  const selectedStrategyLabel =
    presetLabels[selectedStrategy] ||
    strategies.find((s) => s.key === selectedStrategy)?.name ||
    selectedStrategy;

  const handleRun = async () => {
    setLoading("run");
    setError(null);
    setSelectedStock(null);
    try {
      const res = await api.backtestRun({
        strategy: selectedStrategy,
        use_ranked_preset: isPreset,
        universe,
        years,
        mode: "unified",
        n_slots: slots,
        capital,
        tranche_amount: monthlyAddition,
        monthly_addition: monthlyAddition,
        trim_above_pct: capTrim ? 0.10 : null,
        trim_to_pct: 0.07,
        top_up_winners: topUpWinners,
        slot_sizing: slotSizing,
        paper_bot_rules: paperBotRules,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const handleRolling = async () => {
    setLoading("rolling");
    setError(null);
    try {
      const res = await api.backtestRolling({
        strategy: selectedStrategy,
        use_ranked_preset: isPreset,
        universe,
        years: Math.max(years, 5),
        n_slots: slots,
        capital,
        monthly_addition: monthlyAddition || 100000,
        window_months: 36,
        n_windows: 24,
        trim_above_pct: capTrim ? 0.10 : null,
        trim_to_pct: 0.07,
        top_up_winners: topUpWinners,
        slot_sizing: slotSizing,
        paper_bot_rules: paperBotRules,
      });
      setRolling(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const handleSelectStock = async (sym: string) => {
    setLoading(`chart:${sym}`);
    setError(null);
    try {
      const data = await api.backtestStockChart(sym, years);
      setSelectedStock(data);
      setTimeout(() => chartAnchorRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const buildMarkdownSummary = (r: BacktestRunResponse): string => {
    const cxLabel = r.monthly_addition && r.monthly_addition > 0 ? "XIRR" : "CAGR";
    const cxVal = r.monthly_addition && r.monthly_addition > 0 ? r.xirr_pct : r.cagr_pct;
    const sorted = [...r.per_stock].sort((a, b) => b.total_pnl - a.total_pnl);
    const top = sorted.slice(0, 10);
    const bot = sorted.slice(-10).reverse();
    const lines = [
      `Backtest: ${r.strategy} (${r.slot_sizing || "compounding"}, paper_bot_rules=${r.paper_bot_rules ? "on" : "off"}, ${r.start_date} -> ${r.end_date})`,
      `Universe: ${r.universe_size} stocks (${r.universe_source}), ${r.slots_used} slots, skipped ${r.skipped_symbols}`,
      `Return: ${fmtPct(r.total_return_pct)} | After-Tax: ${fmtPct(r.after_tax_return_pct)} (Tax ${fmtInr(r.est_tax_total)}) | ${cxLabel}: ${fmtPct(cxVal)} | MaxDD: ${fmtPct(r.max_drawdown_pct)} | Sharpe: ${r.sharpe !== null ? r.sharpe.toFixed(2) : "—"}`,
      `Win Rate: ${fmtPct(r.win_rate)} | PF: ${r.profit_factor !== null ? r.profit_factor.toFixed(2) : "—"} | Avg Cash: ${fmtPct(r.avg_cash_pct)} | Round-trips: ${r.round_trips} | Costs: ${fmtInr(r.total_costs)}`,
      `Capital: contributed ${fmtInr(r.total_contributed)} -> final ${fmtInr(r.final_equity)} | Open: ${r.open_positions} | Top 5 Share: ${r.top5_share_pct ?? "—"}%`,
      `Benchmarks: Nifty 50 ${fmtPct(r.benchmark_return_pct)} (CAGR ${fmtPct(r.benchmark_cagr_pct)}, Matched XIRR ${fmtPct(r.benchmark_xirr_pct)}) | EW B&H ${fmtPct(r.ew_bh_return_pct)}`,
      "",
      "Top 10 Winners:",
      ...top.map((s) => `  ${s.symbol}: ${fmtInr(s.total_pnl)} (${s.trades} trades, ${fmtPct(s.win_rate)} win, ${s.status})`),
      "",
      "Bottom 10 Losers:",
      ...bot.map((s) => `  ${s.symbol}: ${fmtInr(s.total_pnl)} (${s.trades} trades, ${fmtPct(s.win_rate)} win, ${s.status})`),
    ];
    return lines.join("\n");
  };

  const handleCopySummary = async () => {
    if (!result) return;
    const text = buildMarkdownSummary(result);
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  const handleExportJson = async () => {
    setLoading("export");
    setError(null);
    try {
      const full = await api.backtestExport();
      const blob = new Blob([JSON.stringify(full, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `backtest_${result?.strategy || "run"}_${result?.end_date || "latest"}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) {
      setSortAsc((v) => !v);
    } else {
      setSortKey(k);
      setSortAsc(k === "symbol");
    }
  };

  const rows: BacktestStockRow[] = useMemo(() => {
    if (!result) return [];
    const q = search.trim().toUpperCase();
    const filtered = q ? result.per_stock.filter((r) => r.symbol.toUpperCase().includes(q)) : result.per_stock;
    return [...filtered].sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (typeof av === "string" && typeof bv === "string") {
        return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      return sortAsc ? Number(av) - Number(bv) : Number(bv) - Number(av);
    });
  }, [result, search, sortKey, sortAsc]);

  const nifty200Info = universes.find((u) => u.key === "nifty200");
  const fixedSlotSize = slots > 0 ? Math.round(capital / slots) : 0;

  return (
    <div>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <h3 style={{ margin: 0 }}>
            Backtest — <span style={{ color: "var(--sma20)" }}>{selectedStrategyLabel}</span>
          </h3>
          {nifty200Info && !nifty200Info.available && (
            <button type="button" onClick={handleFetchNifty200} disabled={loading !== null}>
              {loading === "fetch" ? "Fetching Nifty 200..." : "Fetch Nifty 200 List"}
            </button>
          )}
        </div>
        <p className="muted" style={{ marginTop: 4, marginBottom: 10 }}>
          Strictly causal portfolio simulator (day <em>t</em> close → day <em>t+1</em> open) with unitized{" "}
          <strong>NAV per unit</strong>, loss-offsetting STCG/LTCG tax estimate, <strong>5-ETF race curve</strong>, and clickable stock charts.
        </p>

        <div className="toolbar">
          <label className="muted">
            Universe{" "}
            <select value={universe} onChange={(e) => setUniverse(e.target.value)}>
              {universes.map((u) => (
                <option key={u.key} value={u.key}>{u.label}</option>
              ))}
            </select>
          </label>
          <label className="muted">
            Starting Corpus ₹{" "}
            <input type="number" min={0} value={capital} onChange={(e) => setCapital(Number(e.target.value))} style={{ width: 115 }} />
          </label>
          <label className="muted">
            Monthly Addition ₹{" "}
            <input type="number" min={0} value={monthlyAddition} onChange={(e) => setMonthlyAddition(Number(e.target.value))} style={{ width: 105 }} />
          </label>
          <label className="muted">
            Years{" "}
            <select value={years} onChange={(e) => setYears(Number(e.target.value))}>
              {[1, 2, 3, 5, 10].map((y) => (
                <option key={y} value={y}>{y}Y</option>
              ))}
            </select>
          </label>
          <label className="muted">
            Slots{" "}
            <select value={slots} onChange={(e) => setSlots(Number(e.target.value))}>
              {[10, 20, 30].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>
        </div>

        <div className="toolbar">
          <label className="muted">
            Slot Sizing{" "}
            <select value={slotSizing} onChange={(e) => setSlotSizing(e.target.value as "compounding" | "fixed")}>
              <option value="compounding">Compounding (equity / slots)</option>
              <option value="fixed">Fixed slot ({fmtInr(fixedSlotSize)} — Paper Bot)</option>
            </select>
          </label>
          <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={paperBotRules} onChange={(e) => setPaperBotRules(e.target.checked)} />
            Paper Bot rules (≥₹10Cr, 0.8× high, 6M&gt;0, no LC, daily SMA200, max 5/day)
          </label>
          <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={topUpWinners} onChange={(e) => setTopUpWinners(e.target.checked)} />
            Top up winners
          </label>
          <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={capTrim} onChange={(e) => setCapTrim(e.target.checked)} />
            Trim &gt;10% → 7%
          </label>
        </div>

        <div className="toolbar" style={{ marginBottom: 0 }}>
          <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            Strategy{" "}
            <select value={selectedStrategy} onChange={(e) => setSelectedStrategy(e.target.value)}>
              <optgroup label="Ranked Portfolio Presets">
                {presets.map((p) => (
                  <option key={p} value={p}>{presetLabels[p] || p}</option>
                ))}
              </optgroup>
              {strategies.filter((s) => s.custom && !presets.includes(s.key)).length > 0 && (
                <optgroup label="Custom Strategies">
                  {strategies
                    .filter((s) => s.custom && !presets.includes(s.key))
                    .map((s) => (
                      <option key={s.key} value={s.key}>{s.name}</option>
                    ))}
                </optgroup>
              )}
            </select>
          </label>
          {(() => {
            const info = strategies.find((s) => s.key === selectedStrategy);
            if (!info || isPreset) return null;
            return (
              <span className="badge">
                Stop: {(info.stop_atr_mult ?? 3) > 0 ? `${info.stop_atr_mult ?? 3} ATR` : "Rule"} · Trail:{" "}
                {info.trail_atr_mult !== null && info.trail_atr_mult !== undefined
                  ? `${info.trail_atr_mult} ATR Chandelier`
                  : "Channel / Rule exit"}
              </span>
            );
          })()}
          <button type="button" className="primary" onClick={handleRun} disabled={loading !== null}>
            {loading === "run" ? "Running Backtest..." : "Run Backtest"}
          </button>
          <button type="button" onClick={handleRolling} disabled={loading !== null}>
            {loading === "rolling" ? "Running 24×3Y..." : "Rolling Variance (24×3Y)"}
          </button>
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}

      {rolling && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
            <h3 style={{ margin: 0 }}>
              Rolling Variance: {rolling.strategy} ({rolling.n_windows} × {rolling.window_months}m windows, {rolling.n_slots} slots)
            </h3>
            <span className="badge good">
              Beat Nifty SIP in {rolling.summary.beats_nifty}/{rolling.summary.total_windows} windows
            </span>
          </div>
          <div className="tiles">
            <div className="tile">
              <div className="tile-label">Worst XIRR</div>
              <div className="tile-val" style={{ color: (rolling.summary.worst_xirr_pct ?? 0) >= 0 ? "var(--good)" : "var(--critical)" }}>
                {fmtPct(rolling.summary.worst_xirr_pct)}
              </div>
              <div className="muted">Nifty: {fmtPct(rolling.summary.worst_nifty_xirr_pct)}</div>
            </div>
            <div className="tile">
              <div className="tile-label">Median XIRR</div>
              <div className="tile-val">{fmtPct(rolling.summary.median_xirr_pct)}</div>
              <div className="muted">Nifty: {fmtPct(rolling.summary.median_nifty_xirr_pct)}</div>
            </div>
            <div className="tile">
              <div className="tile-label">Best XIRR</div>
              <div className="tile-val">{fmtPct(rolling.summary.best_xirr_pct)}</div>
              <div className="muted">Nifty: {fmtPct(rolling.summary.best_nifty_xirr_pct)}</div>
            </div>
            <div className="tile">
              <div className="tile-label">NAV MaxDD (Worst / Med / Best)</div>
              <div className="tile-val" style={{ fontSize: 15, color: "var(--critical)" }}>
                {fmtPct(rolling.summary.worst_nav_dd_pct)} / {fmtPct(rolling.summary.median_nav_dd_pct)} / {fmtPct(rolling.summary.best_nav_dd_pct)}
              </div>
            </div>
          </div>
        </div>
      )}

      {result && (
        <>
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
              <div>
                <h3 style={{ margin: 0 }}>
                  Results: {result.strategy} ({result.start_date} → {result.end_date})
                </h3>
                <span className="muted">
                  {result.universe_size} stocks from {result.universe_source} · {result.slots_used} slots ·{" "}
                  {result.slot_sizing === "fixed" ? "fixed slot" : "compounding"} ·{" "}
                  {result.paper_bot_rules ? "Paper Bot rules ON" : "raw strategy"}
                  {result.skipped_symbols > 0 ? ` · ${result.skipped_symbols} skipped (<260 bars)` : ""}
                  {result.top5_share_pct !== null && result.top5_share_pct !== undefined
                    ? ` · Top 5 share: ${fmtPct(result.top5_share_pct)}`
                    : ""}
                </span>
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <button type="button" onClick={handleCopySummary}>
                  {copied ? "Copied!" : "Copy Summary"}
                </button>
                <button type="button" onClick={handleExportJson} disabled={loading === "export"}>
                  {loading === "export" ? "Exporting..." : "Export JSON"}
                </button>
              </div>
            </div>

            <div className="tiles">
              <div className="tile">
                <div className="tile-label">Final Equity / Return</div>
                <div className="tile-val">{fmtInr(result.final_equity)}</div>
                <div style={{ fontSize: 12, color: result.total_return_pct >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                  {fmtPct(result.total_return_pct)}
                </div>
              </div>
              <div className="tile">
                <div className="tile-label">After-Tax Equity (Est.)</div>
                <div className="tile-val">{fmtInr(result.after_tax_equity)}</div>
                <div className="muted" style={{ fontSize: 12 }}>
                  {fmtPct(result.after_tax_return_pct)} · Tax {fmtInr(result.est_tax_total)}
                </div>
              </div>
              <div className="tile">
                <div className="tile-label">
                  {result.monthly_addition && result.monthly_addition > 0 ? "XIRR" : "CAGR"} (NAV: {result.nav_end !== undefined ? result.nav_end.toFixed(1) : "—"})
                </div>
                <div className="tile-val">{fmtPct(result.xirr_pct ?? result.cagr_pct)}</div>
              </div>
              <div className="tile">
                <div className="tile-label">NAV Max Drawdown</div>
                <div className="tile-val" style={{ color: "var(--critical)" }}>{fmtPct(result.max_drawdown_pct)}</div>
              </div>
              <div className="tile">
                <div className="tile-label">Sharpe</div>
                <div className="tile-val">{result.sharpe !== null ? result.sharpe.toFixed(2) : "—"}</div>
              </div>
              <div className="tile">
                <div className="tile-label">Win Rate / PF</div>
                <div className="tile-val">
                  {fmtPct(result.win_rate)} / {result.profit_factor !== null ? result.profit_factor.toFixed(2) : "—"}
                </div>
              </div>
              <div className="tile">
                <div className="tile-label">Avg Cash %</div>
                <div className="tile-val">{fmtPct(result.avg_cash_pct)}</div>
              </div>
              <div className="tile">
                <div className="tile-label">Trades / Costs</div>
                <div className="tile-val">{result.round_trips}</div>
                <div className="muted" style={{ fontSize: 12 }}>{fmtInr(result.total_costs)} · {result.open_positions} open</div>
              </div>
            </div>

            <div className="muted" style={{ marginTop: 6 }}>
              <strong>Benchmarks:</strong> Nifty 50 return {fmtPct(result.benchmark_return_pct)} (CAGR{" "}
              {fmtPct(result.benchmark_cagr_pct)}, Matched XIRR {fmtPct(result.benchmark_xirr_pct)}) · Equal-weight B&amp;H{" "}
              {fmtPct(result.ew_bh_return_pct)}
            </div>

            {result.benchmarks_summary && result.benchmarks_summary.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Benchmark ETF</th>
                      <th>Start</th>
                      <th>Value</th>
                      <th>Return %</th>
                      <th>Strategy vs ETF</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.benchmarks_summary.map((b) => {
                      const diff = b.partial_history ? null : result.total_return_pct - b.return_pct;
                      return (
                        <tr key={b.symbol}>
                          <td>
                            <span style={{ color: ETF_COLORS[b.symbol] || "#71717a" }}>●</span>{" "}
                            {b.symbol.replace(/\.NS$/i, "")}
                          </td>
                          <td className="muted" style={{ fontSize: 12 }}>
                            {b.start_date}
                            {b.partial_history && <span className="badge warning" style={{ marginLeft: 6 }}>partial</span>}
                          </td>
                          <td>{fmtInr(b.value)}</td>
                          <td style={{ color: b.return_pct >= 0 ? "var(--good)" : "var(--critical)" }}>{fmtPct(b.return_pct)}</td>
                          <td style={{ color: diff === null ? undefined : diff >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                            {diff === null ? "—" : fmtPct(diff)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {result.nav_history && result.nav_history.length >= 2 && (
              <EquityCurveChart rows={result.nav_history} />
            )}

            <div className="muted" style={{ color: "#8a5a00", marginTop: 8 }}>
              ⚠ {result.survivorship_warning}
            </div>
          </div>

          <div ref={chartAnchorRef}>
            {selectedStock && <StaticBacktestChart data={selectedStock} />}
          </div>

          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
              <h3 style={{ margin: 0 }}>Per-Stock Breakdown ({rows.length} traded — click any row for chart)</h3>
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter symbol..."
                style={{ width: 150 }}
              />
            </div>
            <table>
              <thead>
                <tr>
                  <th style={{ cursor: "pointer" }} onClick={() => toggleSort("symbol")}>Symbol</th>
                  <th>Status</th>
                  <th style={{ cursor: "pointer" }} onClick={() => toggleSort("trades")}>Trades</th>
                  <th style={{ cursor: "pointer" }} onClick={() => toggleSort("win_rate")}>Win%</th>
                  <th style={{ cursor: "pointer" }} onClick={() => toggleSort("total_pnl")}>Total PnL</th>
                  <th style={{ cursor: "pointer" }} onClick={() => toggleSort("avg_pnl_pct")}>Avg PnL%</th>
                  <th style={{ cursor: "pointer" }} onClick={() => toggleSort("avg_bars_held")}>Avg Bars</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr
                    key={r.symbol}
                    onClick={() => handleSelectStock(r.symbol)}
                    style={{
                      cursor: "pointer",
                      background: selectedStock?.symbol === r.symbol ? "#f2f6fb" : undefined,
                    }}
                  >
                    <td><strong>{r.symbol}</strong></td>
                    <td>
                      <span className={`badge ${r.status === "open" ? "good" : "neutral"}`}>{r.status}</span>
                    </td>
                    <td>{r.trades}</td>
                    <td>{r.trades > 0 ? fmtPct(r.win_rate) : "—"}</td>
                    <td style={{ color: r.total_pnl >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                      {fmtInr(r.total_pnl)}
                    </td>
                    <td>{r.trades > 0 ? fmtPct(r.avg_pnl_pct) : "—"}</td>
                    <td>{r.trades > 0 ? r.avg_bars_held.toFixed(1) : "—"}</td>
                    <td>
                      <button type="button" className="chip" disabled={loading === `chart:${r.symbol}`}>
                        {loading === `chart:${r.symbol}` ? "Loading..." : "Chart"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
