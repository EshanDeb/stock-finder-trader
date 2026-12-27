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
  PaperBotBacktestResponse,
  PaperBotNavRow,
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
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>
          {data.symbol} — Buy/Sell Markers ({data.strategy})
        </h3>
        <span className="muted">
          <span style={{ color: "#eb6834", fontWeight: 600 }}>SMA50</span> ·{" "}
          <span style={{ color: "#4a3aa7", fontWeight: 600 }}>SMA200</span>
        </span>
      </div>
      <div ref={ref} style={{ width: "100%", height: 360 }} />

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

const PB_BENCH_COLORS: Record<string, string> = {
  "MOM30IETF.NS": "#eb6834",
  "NIFTYBEES.NS": "#4a3aa7",
  "JUNIORBEES.NS": "#0d9488",
  "MIDSMALL.NS": "#b45309",
  "ALPHAETF.NS": "#be185d",
};

function PaperBotReplayChart({ rows }: { rows: PaperBotNavRow[] }) {
  const ref = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el || rows.length < 2) return;
    const chart = createChart(el, {
      width: el.clientWidth,
      height: 240,
      layout: { background: { type: ColorType.Solid, color: "#ffffff" }, textColor: "#1c1b18" },
      grid: { vertLines: { color: "#f0efe9" }, horzLines: { color: "#f0efe9" } },
      rightPriceScale: { borderColor: "#e5e4df" },
      timeScale: { borderColor: "#e5e4df" },
    });
    const bot = chart.addSeries(LineSeries, { color: "#2563eb", lineWidth: 2, title: "Paper Bot" });
    bot.setData(rows.map((r) => ({ time: r.date as Time, value: r.bot_equity })));
    for (const sym of Object.keys(PB_BENCH_COLORS)) {
      const pts = rows
        .filter((r) => r.benchmarks && r.benchmarks[sym] !== undefined)
        .map((r) => ({ time: r.date as Time, value: r.benchmarks[sym] }));
      if (pts.length >= 2) {
        chart
          .addSeries(LineSeries, { color: PB_BENCH_COLORS[sym], lineWidth: 1, title: sym.replace(/\.NS$/i, "") })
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
  return <div ref={ref} style={{ width: "100%", height: 240, marginTop: 10 }} />;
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
  const [monthlyAddition, setMonthlyAddition] = useState<number>(100000);
  const [capTrim, setCapTrim] = useState<boolean>(true);
  const [topUpWinners, setTopUpWinners] = useState<boolean>(true);

  const [result, setResult] = useState<BacktestRunResponse | null>(null);
  const [rolling, setRolling] = useState<BacktestRollingResponse | null>(null);
  const [pbReplay, setPbReplay] = useState<PaperBotBacktestResponse | null>(null);
  const [pbUniverse, setPbUniverse] = useState<string>("totalmarket");
  const [pbStrategy, setPbStrategy] = useState<string>("momentum_12m");
  const [pbMonths, setPbMonths] = useState<number>(12);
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

  const handlePaperBotReplay = async () => {
    setLoading("pbreplay");
    setError(null);
    try {
      const res = await api.paperBotBacktest({
        months: pbMonths,
        universe: pbUniverse,
        strategy: pbStrategy,
        initial_capital: capital,
        slot_size: Math.max(5000, Math.round(capital / Math.max(1, slots))),
        max_slots: slots,
        max_new_buys_per_day: 5,
        max_deployed_pct: 1.0,
      });
      setPbReplay(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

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
        monthly_addition: monthlyAddition,
        window_months: 36,
        n_windows: 24,
        trim_above_pct: capTrim ? 0.10 : null,
        trim_to_pct: 0.07,
        top_up_winners: topUpWinners,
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
    const cxLabel = r.mode === "tranche" ? "XIRR" : "CAGR";
    const cxVal = r.mode === "tranche" ? r.xirr_pct : r.cagr_pct;
    const sorted = [...r.per_stock].sort((a, b) => b.total_pnl - a.total_pnl);
    const top = sorted.slice(0, 10);
    const bot = sorted.slice(-10).reverse();
    const lines = [
      `Backtest: ${r.strategy} (${r.mode}, ${r.start_date} -> ${r.end_date})`,
      `Universe: ${r.universe_size} stocks (${r.universe_source}), ${r.slots_used} slots, skipped ${r.skipped_symbols}`,
      `Return: ${fmtPct(r.total_return_pct)} | ${cxLabel}: ${fmtPct(cxVal)} | MaxDD: ${fmtPct(r.max_drawdown_pct)} | Sharpe: ${r.sharpe !== null ? r.sharpe.toFixed(2) : "—"}`,
      `Win Rate: ${fmtPct(r.win_rate)} | PF: ${r.profit_factor !== null ? r.profit_factor.toFixed(2) : "—"} | Avg Cash: ${fmtPct(r.avg_cash_pct)} | Round-trips: ${r.round_trips} | Avg Bars: ${r.avg_bars_held.toFixed(1)} | Costs: ${fmtInr(r.total_costs)}`,
      `Capital: contributed ${fmtInr(r.total_contributed)} -> final ${fmtInr(r.final_equity)} | Open positions: ${r.open_positions}`,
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
      setTimeout(() => setCopied(false), 2000);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleExportJson = async () => {
    if (!result) return;
    setLoading("export");
    setError(null);
    try {
      const full = await api.backtestExport();
      const blob = new Blob([JSON.stringify(full, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `backtest_${result.strategy}_${result.mode}_${result.end_date}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc((v) => !v);
    else {
      setSortKey(key);
      setSortAsc(key === "symbol");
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

  return (
    <div>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <h3 style={{ margin: 0 }}>
            Portfolio Backtest —{" "}
            <span style={{ color: "var(--sma20)" }}>
              {selectedStrategyLabel}
            </span>
          </h3>
          {nifty200Info && !nifty200Info.available && (
            <button type="button" onClick={handleFetchNifty200} disabled={loading !== null}>
              {loading === "fetch" ? "Fetching Nifty 200..." : "Fetch Nifty 200 List"}
            </button>
          )}
        </div>
        <p className="muted" style={{ marginTop: 4, marginBottom: 10 }}>
          Unified deployment: <strong>target per stock = current portfolio value / slots</strong>. Adds monthly cash first, fills empty slots, tops up winners below target (never averages down), trims positions &gt;10% to 7%, and tracks a deposit-proof <strong>NAV per unit</strong>.
        </p>

        <div className="toolbar">
          <label className="muted">
            Universe{" "}
            <select value={universe} onChange={(e) => setUniverse(e.target.value)}>
              {universes.map((u) => (
                <option key={u.key} value={u.key}>
                  {u.label}
                </option>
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
              {[2, 3, 5, 10].map((y) => (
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
          <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={topUpWinners} onChange={(e) => setTopUpWinners(e.target.checked)} />
            Top up winners below target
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
              {strategies.filter((s) => !presets.includes(s.key)).length > 0 && (
                <optgroup label="Saved & Built-in Strategies">
                  {strategies
                    .filter((s) => !presets.includes(s.key))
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
                Stop: {info.stop_atr_mult ?? 3} ATR · Trail:{" "}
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

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <div>
            <h3 style={{ margin: 0 }}>Test Paper Bot Daily Screener (Causal Replay)</h3>
            <p className="muted" style={{ margin: "2px 0 0", fontSize: 12 }}>
              Re-runs the exact Paper Bot daily rules across your cached universe (day <em>t</em> close → day <em>t+1</em> open,{" "}
              <code>avg val ≥ ₹10 Cr</code>, <code>0.80× high</code>, <code>no_lc_10d</code>, 4/8 ATR stops, 20% STCG) vs. all 5 ETFs.
            </p>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <select value={pbStrategy} onChange={(e) => setPbStrategy(e.target.value)} aria-label="Replay strategy">
              <option value="momentum_12m">12M Relative Momentum (Paper Bot Default)</option>
              {strategies.filter((s) => s.key !== "momentum_12m").length > 0 && (
                <optgroup label="Saved & Built-in Strategies">
                  {strategies
                    .filter((s) => s.key !== "momentum_12m")
                    .map((s) => (
                      <option key={s.key} value={s.key}>{s.name}</option>
                    ))}
                </optgroup>
              )}
            </select>
            <select value={pbUniverse} onChange={(e) => setPbUniverse(e.target.value)}>
              {universes.length > 0 ? (
                universes.map((u) => (
                  <option key={u.key} value={u.key}>{u.label}</option>
                ))
              ) : (
                <>
                  <option value="totalmarket">Nifty Total Market + Extras (751)</option>
                  <option value="nifty200">Nifty 200 + Extras (202)</option>
                  <option value="default30">30-Stock List + Extras (32)</option>
                </>
              )}
            </select>
            <select value={pbMonths} onChange={(e) => setPbMonths(Number(e.target.value))}>
              <option value={1}>Last 1M</option>
              <option value={3}>Last 3M</option>
              <option value={6}>Last 6M</option>
              <option value={12}>Last 1Y</option>
            </select>
            <button type="button" onClick={handlePaperBotReplay} disabled={loading !== null}>
              {loading === "pbreplay" ? "Replaying..." : "Replay Paper Bot"}
            </button>
          </div>
        </div>

        {pbReplay && (
          <div style={{ marginTop: 12 }}>
            <div className="tiles">
              <div className="tile">
                <div className="tile-label">Final Equity</div>
                <div className="tile-val">{fmtInr(pbReplay.final_equity)}</div>
                <div style={{ fontSize: 12, color: pbReplay.total_return_pct >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                  {fmtPct(pbReplay.total_return_pct)}
                </div>
              </div>
              <div className="tile">
                <div className="tile-label">After-Tax Equity</div>
                <div className="tile-val">{fmtInr(pbReplay.after_tax_equity)}</div>
                <div className="muted" style={{ fontSize: 12 }}>{fmtPct(pbReplay.after_tax_return_pct)} · Tax {fmtInr(pbReplay.est_tax_total)}</div>
              </div>
              <div className="tile">
                <div className="tile-label">Max Drawdown</div>
                <div className="tile-val" style={{ color: "var(--critical)" }}>{fmtPct(pbReplay.max_drawdown_pct)}</div>
                <div className="muted" style={{ fontSize: 12 }}>{pbReplay.start_date} → {pbReplay.end_date} ({pbReplay.trading_days}d)</div>
              </div>
              <div className="tile">
                <div className="tile-label">Activity / Win%</div>
                <div className="tile-val">{pbReplay.buys}B / {pbReplay.sells}S / {pbReplay.trims}T</div>
                <div className="muted" style={{ fontSize: 12 }}>Win {fmtPct(pbReplay.win_rate_pct)} · Open {pbReplay.open_positions} · Costs {fmtInr(pbReplay.total_costs)}</div>
              </div>
            </div>

            <table style={{ marginTop: 10 }}>
              <thead>
                <tr>
                  <th>Benchmark ETF</th>
                  <th>Value</th>
                  <th>Return %</th>
                  <th>Bot vs ETF</th>
                </tr>
              </thead>
              <tbody>
                {pbReplay.benchmarks.map((b) => {
                  const diff = pbReplay.total_return_pct - b.return_pct;
                  return (
                    <tr key={b.symbol}>
                      <td><span style={{ color: PB_BENCH_COLORS[b.symbol] || "#71717a" }}>●</span> {b.symbol.replace(/\.NS$/i, "")}</td>
                      <td>{fmtInr(b.value)}</td>
                      <td style={{ color: b.return_pct >= 0 ? "var(--good)" : "var(--critical)" }}>{fmtPct(b.return_pct)}</td>
                      <td style={{ color: diff >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>{fmtPct(diff)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            <PaperBotReplayChart rows={pbReplay.nav_history} />

            {pbReplay.top_winners && pbReplay.top_winners.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <div style={{ fontSize: 12, marginBottom: 6 }}>
                  <strong>Trade Attribution</strong>
                  {pbReplay.top5_share_pct !== null && pbReplay.top5_share_pct !== undefined && (
                    <span className="muted"> · Top 5 share of net gain: <strong>{pbReplay.top5_share_pct.toFixed(1)}%</strong></span>
                  )}
                </div>
                <div className="grid-2" style={{ gap: 10 }}>
                  <table>
                    <thead>
                      <tr>
                        <th>Top Winners</th>
                        <th>PnL ₹</th>
                        <th>Exits</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pbReplay.top_winners.map((r) => (
                        <tr key={`w-${r.symbol}`}>
                          <td>{r.symbol.replace(/\.NS$/i, "")}</td>
                          <td style={{ color: r.total_pnl >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                            {fmtInr(r.total_pnl)}
                          </td>
                          <td>{r.trades}</td>
                          <td className="muted">{r.status}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {pbReplay.bottom_losers && pbReplay.bottom_losers.length > 0 && (
                    <table>
                      <thead>
                        <tr>
                          <th>Bottom Losers</th>
                          <th>PnL ₹</th>
                          <th>Exits</th>
                          <th>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {pbReplay.bottom_losers.map((r) => (
                          <tr key={`l-${r.symbol}`}>
                            <td>{r.symbol.replace(/\.NS$/i, "")}</td>
                            <td style={{ color: r.total_pnl >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                              {fmtInr(r.total_pnl)}
                            </td>
                            <td>{r.trades}</td>
                            <td className="muted">{r.status}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>
            )}

            <p className="muted" style={{ fontSize: 11, marginTop: 8, marginBottom: 0 }}>
              {pbReplay.bias_note} ({pbReplay.universe_size} stocks from {pbReplay.universe_source})
            </p>
          </div>
        )}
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
                  {result.universe_size} stocks from {result.universe_source} · {result.slots_used} slots
                  {result.skipped_symbols > 0 ? ` · ${result.skipped_symbols} skipped (<260 bars)` : ""}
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
                <div className="tile-label">Total Return</div>
                <div className="tile-val" style={{ color: result.total_return_pct >= 0 ? "var(--good)" : "var(--critical)" }}>
                  {fmtPct(result.total_return_pct)}
                </div>
              </div>
              <div className="tile">
                <div className="tile-label">XIRR (NAV: {result.nav_end !== undefined ? result.nav_end.toFixed(1) : "—"})</div>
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
                <div className="tile-label">Round-Trips</div>
                <div className="tile-val">{result.round_trips}</div>
              </div>
              <div className="tile">
                <div className="tile-label">Costs Paid</div>
                <div className="tile-val">{fmtInr(result.total_costs)}</div>
              </div>
            </div>

            <div className="muted">
              <strong>Benchmarks:</strong> Nifty 50 return {fmtPct(result.benchmark_return_pct)} (CAGR{" "}
              {fmtPct(result.benchmark_cagr_pct)}, Matched XIRR {fmtPct(result.benchmark_xirr_pct)}) · Equal-weight B&amp;H{" "}
              {fmtPct(result.ew_bh_return_pct)}
            </div>
            <div className="muted" style={{ color: "#8a5a00", marginTop: 4 }}>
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
