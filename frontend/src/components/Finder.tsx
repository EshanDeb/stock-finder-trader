import React, { useEffect, useMemo, useState } from "react";
import { api, BacktestUniverseInfo, FinderResponse, StrategyInfo } from "../api";

interface Props {
  strategies: StrategyInfo[];
  onOpenSymbol: (symbol: string) => void;
}

const SYMBOLS_KEY = "sa_finder_chartink_symbols_v1";

type SortKey =
  | "rank"
  | "symbol"
  | "close"
  | "ret_252_pct"
  | "rs_252_pct"
  | "ret_126_pct"
  | "pct_from_52w_high"
  | "avg_val_20_cr"
  | "stop_risk_pct";

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${v.toFixed(1)}%`;
}

export default function Finder({ strategies, onOpenSymbol }: Props) {
  const [presets, setPresets] = useState<string[]>([
    "momentum_12m",
    "momentum_12m_mkt_entry",
    "high_52w",
  ]);
  const [presetLabels, setPresetLabels] = useState<Record<string, string>>({});
  const [universes, setUniverses] = useState<BacktestUniverseInfo[]>([]);
  const [universe, setUniverse] = useState<string>("totalmarket");
  const [strategy, setStrategy] = useState<string>("momentum_12m");
  const [topN, setTopN] = useState<number>(50);
  const [passingOnly, setPassingOnly] = useState<boolean>(false);
  const [search, setSearch] = useState<string>("");
  const [sortKey, setSortKey] = useState<SortKey>("rank");
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [symbolsText, setSymbolsText] = useState<string>(() => {
    try {
      return localStorage.getItem(SYMBOLS_KEY) || "";
    } catch {
      return "";
    }
  });

  const [data, setData] = useState<FinderResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    api
      .backtestUniverses()
      .then((res) => {
        setPresets(res.portfolio_presets);
        setPresetLabels(res.portfolio_preset_labels || {});
        setUniverses(res.universes);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(SYMBOLS_KEY, symbolsText);
    } catch {
      // ignore storage quota
    }
  }, [symbolsText]);

  const isManual = universe === "manual";

  const runScan = async () => {
    if (isManual && !symbolsText.trim()) {
      setError("Paste at least one symbol when using Manual / Chartink mode.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.finderRun({
        universe: isManual ? undefined : universe,
        symbols_text: isManual ? symbolsText : "",
        strategy,
        years: 2,
        cash: 0,
        holdings: [],
        n_slots: 20,
        exit_rank: 40,
        top_n_display: topN,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setSortAsc((v) => !v);
    else {
      setSortKey(k);
      setSortAsc(k === "rank" || k === "symbol");
    }
  };

  const rows = useMemo(() => {
    if (!data) return [];
    const q = search.trim().toUpperCase();
    const filtered = data.ranked_top.filter((r) => {
      if (passingOnly && !r.passes_entry) return false;
      if (q && !r.symbol.toUpperCase().includes(q)) return false;
      return true;
    });
    return [...filtered].sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (typeof av === "string" && typeof bv === "string") {
        return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      const na = av === null || av === undefined ? -Infinity : Number(av);
      const nb = bv === null || bv === undefined ? -Infinity : Number(bv);
      return sortAsc ? na - nb : nb - na;
    });
  }, [data, search, passingOnly, sortKey, sortAsc]);

  const copyTickers = async () => {
    const text = rows.map((r) => r.symbol.replace(/\.NS$/i, "")).join(", ");
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const arrow = (k: SortKey) => (sortKey === k ? (sortAsc ? " ↑" : " ↓") : "");

  return (
    <div>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <div>
            <h3 style={{ margin: 0 }}>Stock Screener (Finder)</h3>
            <p className="muted" style={{ margin: "3px 0 0", fontSize: 12 }}>
              Ranked technical snapshot directly from your cached NSE data. For orders &amp; portfolio tracking, use the{" "}
              <strong>Paper Bot</strong> tab.
            </p>
          </div>
          <button
            type="button"
            className="primary"
            onClick={runScan}
            disabled={loading || (isManual && !symbolsText.trim())}
          >
            {loading ? "Scanning..." : "Scan Stocks"}
          </button>
        </div>

        <div className="toolbar" style={{ marginTop: 10, marginBottom: isManual ? 8 : 0 }}>
          <label className="muted">
            Universe{" "}
            <select value={universe} onChange={(e) => setUniverse(e.target.value)}>
              {universes.length > 0 ? (
                universes.map((u) => (
                  <option key={u.key} value={u.key}>{u.label}</option>
                ))
              ) : (
                <>
                  <option value="totalmarket">Nifty Total Market + Extras (753)</option>
                  <option value="nifty200">Nifty 200 + Extras</option>
                  <option value="default30">30-Stock List + Extras</option>
                </>
              )}
              <option value="manual">Manual / Custom list</option>
            </select>
          </label>
          <label className="muted">
            Strategy{" "}
            <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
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
          <label className="muted">
            Top{" "}
            <select value={topN} onChange={(e) => setTopN(Number(e.target.value))}>
              {[25, 50, 100].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>
          <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <input type="checkbox" checked={passingOnly} onChange={(e) => setPassingOnly(e.target.checked)} />
            Passing only
          </label>
        </div>

        {isManual && (
          <textarea
            value={symbolsText}
            onChange={(e) => setSymbolsText(e.target.value)}
            rows={3}
            placeholder="Optional: comma or newline separated NSE symbols (e.g. SWIGGY, ETERNAL, SAILIFE, AZAD)"
            style={{
              width: "100%",
              padding: "8px 10px",
              border: "1px solid var(--border)",
              borderRadius: 6,
              fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
              fontSize: 12,
              resize: "vertical",
            }}
          />
        )}
      </div>

      {error && <div className="error-box">{error}</div>}

      {data && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
            <div>
              <h3 style={{ margin: 0 }}>
                {data.strategy} — {rows.length} stocks (as of {data.as_of})
              </h3>
              <span className="muted" style={{ fontSize: 12 }}>
                {data.universe_size} ranked from {data.universe_source} · Nifty 50: {data.nifty_close ?? "—"} vs SMA200{" "}
                {data.nifty_sma_200 ?? "—"} ({data.market_above_200 ? "ABOVE" : "BELOW"})
              </span>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <input
                placeholder="Filter symbol..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                style={{ width: 140 }}
              />
              <button type="button" onClick={copyTickers} disabled={rows.length === 0}>
                {copied ? "Copied!" : "Copy Tickers"}
              </button>
            </div>
          </div>

          <table>
            <thead>
              <tr>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("rank")}>Rank{arrow("rank")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("symbol")}>Symbol{arrow("symbol")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("close")}>Close{arrow("close")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("ret_252_pct")}>12M Ret{arrow("ret_252_pct")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("rs_252_pct")}>12M RS{arrow("rs_252_pct")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("ret_126_pct")}>6M Ret{arrow("ret_126_pct")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("pct_from_52w_high")}>vs 52W High{arrow("pct_from_52w_high")}</th>
                <th>SMA200</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("avg_val_20_cr")}>20D Val{arrow("avg_val_20_cr")}</th>
                <th>Stop ({data.init_atr_mult} ATR)</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("stop_risk_pct")}>Risk%{arrow("stop_risk_pct")}</th>
                <th>Entry</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.symbol}>
                  <td><strong>#{r.rank}</strong></td>
                  <td>
                    <button
                      type="button"
                      className="chip"
                      onClick={() => onOpenSymbol(r.symbol.replace(/\.NS$/i, ""))}
                    >
                      {r.symbol}
                    </button>
                    {r.lc_10d && (
                      <span className="badge critical" style={{ marginLeft: 4 }} title="Locked lower circuit in last 10 sessions">
                        LC
                      </span>
                    )}
                  </td>
                  <td>{r.close !== null ? `₹${r.close.toFixed(2)}` : "—"}</td>
                  <td>{fmtPct(r.ret_252_pct)}</td>
                  <td style={{ color: (r.rs_252_pct ?? 0) >= 0 ? "var(--good)" : "var(--critical)" }}>
                    {fmtPct(r.rs_252_pct)}
                  </td>
                  <td>{fmtPct(r.ret_126_pct)}</td>
                  <td>{fmtPct(r.pct_from_52w_high)}</td>
                  <td>{r.sma_200 !== null ? `₹${r.sma_200.toFixed(2)}` : "—"}</td>
                  <td className="muted">
                    {r.avg_val_20_cr !== undefined && r.avg_val_20_cr !== null ? `₹${r.avg_val_20_cr.toFixed(1)} Cr` : "—"}
                  </td>
                  <td>{r.stop_ref !== null ? `₹${r.stop_ref.toFixed(2)}` : "—"}</td>
                  <td style={{ color: (r.stop_risk_pct ?? 0) > 20 ? "var(--critical)" : undefined }}>
                    {fmtPct(r.stop_risk_pct)}
                  </td>
                  <td>
                    <span className={`badge ${r.passes_entry ? "pass" : "neutral"}`}>
                      {r.passes_entry ? "PASS" : "WAIT"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
