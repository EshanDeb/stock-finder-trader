import React, { useEffect, useRef, useState } from "react";
import { ColorType, createChart, LineSeries, Time } from "lightweight-charts";
import { api, PaperBotNavRow, PaperBotSnapshot } from "../api";

interface Props {
  onOpenSymbol: (symbol: string) => void;
}

const BENCH_COLORS: Record<string, string> = {
  "MOM30IETF.NS": "#eb6834",
  "NIFTYBEES.NS": "#4a3aa7",
  "JUNIORBEES.NS": "#0d9488",
  "MIDSMALL.NS": "#b45309",
  "ALPHAETF.NS": "#be185d",
};

function fmtInr(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `₹${Math.round(v).toLocaleString("en-IN")}`;
}

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const sign = v > 0 ? "+" : "";
  return `${sign}${v.toFixed(2)}%`;
}

function badgeForAction(a: string): string {
  if (a === "BUY" || a === "APPROVE") return "good";
  if (a === "TRIM" || a === "REDUCE_SIZE") return "warning";
  if (a === "SELL" || a === "VETO") return "critical";
  return "neutral";
}

function EquityCurve({ rows, benchmarks }: { rows: PaperBotNavRow[]; benchmarks: string[] }) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el || rows.length < 2) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: 280,
      layout: { background: { type: ColorType.Solid, color: "#ffffff" }, textColor: "#1c1b18" },
      grid: { vertLines: { color: "#f0efe9" }, horzLines: { color: "#f0efe9" } },
      rightPriceScale: { borderColor: "#e5e4df" },
      timeScale: { borderColor: "#e5e4df" },
    });

    const botLine = chart.addSeries(LineSeries, { color: "#2563eb", lineWidth: 2, title: "Paper Bot" });
    botLine.setData(rows.map((r) => ({ time: r.date as Time, value: r.bot_equity })));

    for (const sym of benchmarks) {
      const pts = rows
        .filter((r) => r.benchmarks && r.benchmarks[sym] !== undefined)
        .map((r) => ({ time: r.date as Time, value: r.benchmarks[sym] }));
      if (pts.length >= 2) {
        const s = chart.addSeries(LineSeries, {
          color: BENCH_COLORS[sym] || "#71717a",
          lineWidth: 1,
          title: sym.replace(/\.NS$/i, ""),
        });
        s.setData(pts);
      }
    }
    chart.timeScale().fitContent();

    const ro = new ResizeObserver(() => chart.applyOptions({ width: el.clientWidth }));
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.remove();
    };
  }, [rows, benchmarks]);

  if (rows.length < 2) {
    return (
      <p className="muted" style={{ margin: "8px 0 0" }}>
        Equity curve appears after at least 2 daily runs ({rows.length} day logged so far).
      </p>
    );
  }
  return <div ref={ref} style={{ width: "100%", height: 280, marginTop: 10 }} />;
}

function formatLastRun(iso: string | null | undefined, marketDate: string | null | undefined): string {
  if (!iso && !marketDate) return "Not run yet";
  if (!iso) return `Market bar: ${marketDate}`;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return `${iso}${marketDate ? ` (bar ${marketDate})` : ""}`;
  const formatted = d.toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: true,
  });
  return `${formatted} IST${marketDate ? ` (bar ${marketDate})` : ""}`;
}

function getNextScheduledRun(): string {
  // Cron: 17 12 * * 1-5 UTC = 5:47 PM IST, Monday-Friday
  const now = new Date();
  const next = new Date(now);
  next.setUTCHours(12, 17, 0, 0);
  if (next.getTime() <= now.getTime()) {
    next.setUTCDate(next.getUTCDate() + 1);
  }
  while (next.getUTCDay() === 0 || next.getUTCDay() === 6) {
    next.setUTCDate(next.getUTCDate() + 1);
  }
  const formatted = next.toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    weekday: "short",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: true,
  });
  return `${formatted} IST`;
}

export default function PaperBot({ onOpenSymbol }: Props) {
  const [snap, setSnap] = useState<PaperBotSnapshot | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [showScreen, setShowScreen] = useState<boolean>(false);
  const [vetoTarget, setVetoTarget] = useState<string | null>(null);
  const [vetoReason, setVetoReason] = useState<string>("");
  const [vetoBusy, setVetoBusy] = useState<string | null>(null);

  const toVetoList = (map: Record<string, { reason: string; added_at?: string; until?: string }>) =>
    Object.entries(map)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([symbol, rec]) => ({ symbol, ...rec }));

  const handleConfirmVeto = async (sym: string) => {
    setVetoBusy(sym);
    setError(null);
    try {
      const res = await api.paperBotVeto({
        symbol: sym,
        reason: vetoReason.trim() || "manual red-flag veto",
        days: 7,
      });
      setVetoTarget(null);
      setVetoReason("");
      // Update immediately from GitHub Contents API response (avoids raw.githubusercontent CDN lag!)
      setSnap((prev) => (prev ? { ...prev, active_vetoes: toVetoList(res.active_vetoes) } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setVetoBusy(null);
    }
  };

  const handleRemoveVeto = async (sym: string) => {
    setVetoBusy(sym);
    setError(null);
    try {
      const res = await api.paperBotRemoveVeto(sym);
      setSnap((prev) => (prev ? { ...prev, active_vetoes: toVetoList(res.active_vetoes) } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setVetoBusy(null);
    }
  };

  const loadStatus = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.paperBotStatus(true);
      setSnap(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadStatus();
  }, []);

  return (
    <div>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <div>
            <h3 style={{ margin: 0 }}>Paper Bot — Autonomous ₹{((snap?.config.initial_capital ?? 1000000) / 100000).toFixed(0)}L Portfolio</h3>
            <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>
              {snap?.last_run_summary || "Loading ledger..."}
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <span className="badge neutral">Read-only · GitHub Actions</span>
            <button type="button" onClick={loadStatus} disabled={loading}>
              {loading ? "Refreshing..." : "Refresh"}
            </button>
          </div>
        </div>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 16,
            marginTop: 10,
            padding: "8px 10px",
            borderRadius: 6,
            background: "var(--surface-alt, #f6f5f2)",
            border: "1px solid var(--border)",
            fontSize: 12,
          }}
        >
          <span>
            <strong>Last run:</strong> {formatLastRun(snap?.last_run_at, snap?.last_run_date)}
          </span>
          <span>
            <strong>Next scheduled run:</strong> {getNextScheduledRun()}
          </span>
          <span className="muted">
            {snap?.sync_note || "Auto-fetches latest ledger from GitHub (set PAPER_BOT_GITHUB_REPO in .env)."}
          </span>
        </div>

        <p className="muted" style={{ marginTop: 8, marginBottom: 0, fontSize: 12 }}>
          Universe: <strong>Nifty Total Market (751 + Extras)</strong>, auto-refreshed weekly · Local screen:{" "}
          <code>avg value ≥ ₹{snap?.config.min_avg_value_cr ?? 10} Cr/day</code>, <code>close &gt; SMA200</code>,{" "}
          <code>≥ {Math.round((snap?.config.near_high_pct ?? 0.8) * 100)}% of 52W high</code>, <code>ret 6M/12M &gt; 0</code>,{" "}
          <code>no_lc_10d</code> · Slot: <strong>{(100 / Math.max(1, snap?.config.max_slots ?? 20)).toFixed(0)}% of equity</strong> (max cap 10% → 7%) · Monthly SIP: <strong>+{fmtInr(snap?.config.monthly_addition ?? 50000)}/mo</strong> · <code>BUY</code> uses <strong>GTT limit</strong> (fills only if next day trades ≤ limit price; veto any red-flag buy before 5:45 PM IST).
        </p>
      </div>

      {error && <div className="error-box">{error}</div>}

      {snap && (
        <>
          <div className="card">
            <div className="tiles">
              <div className="tile">
                <div className="tile-label">Bot Equity (NAV: {snap.nav !== undefined ? snap.nav.toFixed(1) : "100.0"})</div>
                <div className="tile-val">{fmtInr(snap.equity)}</div>
                <div style={{ fontSize: 12, color: snap.total_return_pct >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                  {fmtPct(snap.total_return_pct)}
                  {snap.total_contributed !== undefined && snap.total_contributed > snap.config.initial_capital && (
                    <span className="muted" style={{ fontWeight: 400 }}> · in: {fmtInr(snap.total_contributed)}</span>
                  )}
                </div>
              </div>
              <div className="tile">
                <div className="tile-label">After-Tax Equity (Est.)</div>
                <div className="tile-val">{fmtInr(snap.after_tax_equity)}</div>
                <div className="muted" style={{ fontSize: 12 }}>
                  {fmtPct(snap.after_tax_return_pct)} · Tax {fmtInr(snap.est_tax_total)}
                </div>
              </div>
              <div className="tile">
                <div className="tile-label">Cash / Deployed</div>
                <div className="tile-val">{fmtInr(snap.cash)}</div>
                <div className="muted" style={{ fontSize: 12 }}>
                  {snap.deployed_pct.toFixed(1)}% invested · {snap.holdings.length}/{snap.config.max_slots} slots
                  {snap.effective_slot_size !== undefined && (
                    <> · {fmtInr(snap.effective_slot_size)}/slot ({(100 / Math.max(1, snap.config.max_slots)).toFixed(0)}%)</>
                  )}
                </div>
              </div>
              <div className="tile">
                <div className="tile-label">Realized / Unrealized</div>
                <div className="tile-val" style={{ color: (snap.realized_pnl + snap.unrealized_pnl) >= 0 ? "var(--good)" : "var(--critical)" }}>
                  {fmtInr(snap.realized_pnl + snap.unrealized_pnl)}
                </div>
                <div className="muted" style={{ fontSize: 12 }}>
                  R: {fmtInr(snap.realized_pnl)} · U: {fmtInr(snap.unrealized_pnl)} · Costs: {fmtInr(snap.total_costs)}
                </div>
              </div>
            </div>

            <div style={{ marginTop: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                <strong>
                  Benchmark Race (Identical {fmtInr(snap.config.initial_capital)} Start
                  {(snap.config.monthly_addition ?? 0) > 0 ? ` + ${fmtInr(snap.config.monthly_addition)}/mo SIP` : ""})
                </strong>
                <span className="muted" style={{ fontSize: 12 }}>
                  Nifty 50: {snap.last_nifty_close ?? "—"} vs SMA200 {snap.last_nifty_sma_200 ?? "—"}
                  {snap.last_market_above_200 !== null ? (snap.last_market_above_200 ? " (ABOVE)" : " (BELOW)") : ""}
                </span>
              </div>
              <table style={{ marginTop: 6 }}>
                <thead>
                  <tr>
                    <th>Portfolio / ETF</th>
                    <th>Start ₹</th>
                    <th>Last ₹</th>
                    <th>Current Value</th>
                    <th>Return %</th>
                    <th>vs Bot</th>
                  </tr>
                </thead>
                <tbody>
                  <tr style={{ fontWeight: 600 }}>
                    <td><span style={{ color: "#2563eb" }}>●</span> Paper Bot (momentum_12m)</td>
                    <td>—</td>
                    <td>—</td>
                    <td>{fmtInr(snap.equity)}</td>
                    <td style={{ color: snap.total_return_pct >= 0 ? "var(--good)" : "var(--critical)" }}>{fmtPct(snap.total_return_pct)}</td>
                    <td>—</td>
                  </tr>
                  {snap.benchmarks.map((b) => {
                    const diff = snap.total_return_pct - b.return_pct;
                    return (
                      <tr key={b.symbol}>
                        <td>
                          <span style={{ color: BENCH_COLORS[b.symbol] || "#71717a" }}>●</span>{" "}
                          {b.symbol.replace(/\.NS$/i, "")}
                        </td>
                        <td>{b.start_price !== null ? b.start_price.toFixed(2) : "—"}</td>
                        <td>{b.last_price !== null ? b.last_price.toFixed(2) : "—"}</td>
                        <td>{fmtInr(b.value)}</td>
                        <td style={{ color: b.return_pct >= 0 ? "var(--good)" : "var(--critical)" }}>{fmtPct(b.return_pct)}</td>
                        <td style={{ color: diff >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>{fmtPct(diff)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <EquityCurve rows={snap.nav_history} benchmarks={snap.config.benchmarks} />
            </div>
          </div>

          <div className="card">
            <h3>Queued Orders — Next Day GTT / Exit ({snap.pending_orders.length})</h3>
            {snap.pending_orders.length === 0 ? (
              <p className="muted" style={{ margin: 0 }}>No pending orders queued.</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>Action</th>
                    <th>Symbol</th>
                    <th>Verdict</th>
                    <th>Est. Qty / Budget</th>
                    <th>Limit / Est. ₹</th>
                    <th>Stop Ref</th>
                    <th>Reason</th>
                    <th>Veto</th>
                  </tr>
                </thead>
                <tbody>
                  {snap.pending_orders.map((o, i) => {
                    const isVetoed = (snap.active_vetoes || []).some((v) => v.symbol === o.symbol);
                    return (
                      <React.Fragment key={`${o.symbol}-${o.action}-${i}`}>
                        <tr style={{ opacity: isVetoed ? 0.55 : 1 }}>
                          <td><span className={`badge ${badgeForAction(o.action)}`}>{o.action}</span></td>
                          <td>
                            <button type="button" className="chip" onClick={() => onOpenSymbol(o.symbol.replace(/\.NS$/i, ""))}>
                              {o.symbol}
                            </button>
                          </td>
                          <td>
                            <span className={`badge ${badgeForAction(isVetoed ? "VETO" : (o.alloc_verdict || "APPROVE"))}`}>
                              {isVetoed ? "VETO" : (o.alloc_verdict || "APPROVE")}
                            </span>
                          </td>
                          <td>
                            {o.action === "BUY"
                              ? `${fmtInr(o.budget)} (~${o.est_qty ?? 0} sh)`
                              : `${o.qty ?? 0} sh`}
                          </td>
                          <td>
                            {(o.limit_price ?? o.est_price) !== undefined
                              ? `₹${(o.limit_price ?? o.est_price)!.toFixed(2)}`
                              : "—"}
                          </td>
                          <td style={{ color: o.stop_ref ? "var(--critical)" : undefined }}>
                            {o.stop_ref ? `₹${o.stop_ref.toFixed(2)}` : "—"}
                          </td>
                          <td className="muted">{o.reason}</td>
                          <td style={{ whiteSpace: "nowrap" }}>
                            {o.action === "BUY" && (
                              isVetoed ? (
                                <button
                                  type="button"
                                  className="chip"
                                  disabled={vetoBusy === o.symbol}
                                  onClick={() => handleRemoveVeto(o.symbol)}
                                >
                                  Undo
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  className="chip"
                                  style={{ color: "var(--critical)", borderColor: "var(--critical)" }}
                                  disabled={vetoBusy === o.symbol}
                                  onClick={() => {
                                    setVetoTarget(vetoTarget === o.symbol ? null : o.symbol);
                                    setVetoReason("");
                                  }}
                                >
                                  Veto
                                </button>
                              )
                            )}
                          </td>
                        </tr>
                        {o.action === "BUY" && o.event_brief && (
                          <tr>
                            <td colSpan={8} style={{ background: o.event_brief.advisory_verdict === "APPROVE" ? "#f8fafc" : "#fffbeb", paddingTop: 6, paddingBottom: 8 }}>
                              <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap", fontSize: 12 }}>
                                <span className={`badge ${badgeForAction(o.event_brief.advisory_verdict)}`}>
                                  Advisory: {o.event_brief.advisory_verdict}
                                </span>
                                {o.event_brief.risk_flags.map((rf) => (
                                  <span key={rf} className="badge" style={{ background: "#fef3c7", color: "#92400e" }}>
                                    {rf}
                                  </span>
                                ))}
                                <span className="muted" style={{ flex: 1, minWidth: 200 }}>
                                  {o.event_brief.summary}
                                </span>
                              </div>
                              {o.event_brief.headlines && o.event_brief.headlines.length > 0 && (
                                <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginTop: 4, fontSize: 11 }}>
                                  {o.event_brief.headlines.slice(0, 3).map((h, hi) => (
                                    <a
                                      key={hi}
                                      href={h.url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="muted"
                                      style={{ textDecoration: "underline" }}
                                    >
                                      [{h.date}] {h.title}
                                      {h.source ? ` (${h.source})` : ""}
                                    </a>
                                  ))}
                                </div>
                              )}
                            </td>
                          </tr>
                        )}
                        {o.action === "BUY" && vetoTarget === o.symbol && (
                          <tr>
                            <td colSpan={8} style={{ background: "#fff7f7" }}>
                              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                                <span style={{ fontSize: 12 }}>
                                  Skip <strong>{o.symbol}</strong> for 7 days:
                                </span>
                                <input
                                  value={vetoReason}
                                  onChange={(e) => setVetoReason(e.target.value)}
                                  placeholder="Reason (e.g. high pledge, auditor quit, SEBI notice)"
                                  style={{ flex: 1, minWidth: 220 }}
                                />
                                <button
                                  type="button"
                                  className="primary"
                                  style={{ background: "var(--critical)", borderColor: "var(--critical)" }}
                                  disabled={vetoBusy === o.symbol}
                                  onClick={() => handleConfirmVeto(o.symbol)}
                                >
                                  {vetoBusy === o.symbol ? "Saving..." : "Confirm Veto"}
                                </button>
                                <button type="button" onClick={() => setVetoTarget(null)}>Cancel</button>
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>

          {((snap.active_vetoes && snap.active_vetoes.length > 0) || (snap.veto_log && snap.veto_log.length > 0)) && (
            <div className="card">
              <h3>Manual Vetoes &amp; Shadow Scorecard</h3>
              {snap.active_vetoes && snap.active_vetoes.length > 0 && (
                <table style={{ marginBottom: snap.veto_log && snap.veto_log.length > 0 ? 12 : 0 }}>
                  <thead>
                    <tr>
                      <th>Symbol</th>
                      <th>Reason</th>
                      <th>Until</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {snap.active_vetoes.map((v) => (
                      <tr key={v.symbol}>
                        <td><strong>{v.symbol}</strong></td>
                        <td className="muted">{v.reason}</td>
                        <td className="muted">{v.until || "—"}</td>
                        <td>
                          <button
                            type="button"
                            className="chip"
                            disabled={vetoBusy === v.symbol}
                            onClick={() => handleRemoveVeto(v.symbol)}
                          >
                            Remove
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              {snap.veto_log && snap.veto_log.length > 0 && (
                <table>
                  <thead>
                    <tr>
                      <th>Skipped Date</th>
                      <th>Symbol</th>
                      <th>Skip Price</th>
                      <th>Latest Close</th>
                      <th>Since Veto</th>
                      <th>Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {snap.veto_log.map((vl, i) => (
                      <tr key={`${vl.symbol}-${vl.date}-${i}`}>
                        <td>{vl.date}</td>
                        <td><strong>{vl.symbol}</strong></td>
                        <td>₹{vl.skip_price.toFixed(2)}</td>
                        <td>{vl.last_close !== undefined ? `₹${vl.last_close.toFixed(2)}` : "—"}</td>
                        <td style={{ color: (vl.return_since_pct ?? 0) <= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                          {vl.return_since_pct !== undefined ? fmtPct(vl.return_since_pct) : "—"}
                        </td>
                        <td className="muted">{vl.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}

          {snap.last_veto_checks.length > 0 && (
            <div className="card">
              <h3>Last Gemini Allocation Checks ({snap.last_veto_checks.length})</h3>
              <table>
                <thead>
                  <tr>
                    <th>Symbol</th>
                    <th>Verdict</th>
                    <th>Size</th>
                    <th>Confidence</th>
                    <th>Earnings Backed</th>
                    <th>Flags / Summary</th>
                  </tr>
                </thead>
                <tbody>
                  {snap.last_veto_checks.map((v, i) => (
                    <tr key={`${v.symbol}-${i}`}>
                      <td><strong>{v.symbol}</strong></td>
                      <td><span className={`badge ${badgeForAction(v.verdict)}`}>{v.verdict}</span></td>
                      <td>{Math.round(v.multiplier * 100)}%</td>
                      <td>{v.confidence}</td>
                      <td>{v.earnings_backed}</td>
                      <td className="muted">
                        {v.risk_flags.length > 0 ? `[${v.risk_flags.join(", ")}] ` : ""}
                        {v.summary}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="card">
            <h3>Open Holdings ({snap.holdings.length})</h3>
            {snap.holdings.length === 0 ? (
              <p className="muted" style={{ margin: 0 }}>No open positions yet (100% cash).</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>Symbol</th>
                    <th>Qty</th>
                    <th>Avg Cost</th>
                    <th>Last Close</th>
                    <th>Value</th>
                    <th>Weight</th>
                    <th>Unrealized P&amp;L</th>
                    <th>Effective Stop</th>
                    <th>Rank</th>
                    <th>Verdict</th>
                  </tr>
                </thead>
                <tbody>
                  {snap.holdings.map((h) => (
                    <tr key={h.symbol}>
                      <td>
                        <button type="button" className="chip" onClick={() => onOpenSymbol(h.symbol.replace(/\.NS$/i, ""))}>
                          {h.symbol}
                        </button>
                      </td>
                      <td>{h.qty}</td>
                      <td>₹{h.avg_cost.toFixed(2)}</td>
                      <td>₹{h.last_close.toFixed(2)}</td>
                      <td>{fmtInr(h.market_value)}</td>
                      <td>{h.weight_pct.toFixed(1)}%</td>
                      <td style={{ color: h.unrealized_pnl >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                        {fmtInr(h.unrealized_pnl)} ({fmtPct(h.unrealized_pnl_pct)})
                      </td>
                      <td style={{ color: "var(--critical)" }}>₹{h.effective_stop.toFixed(2)}</td>
                      <td>{h.rank ?? "—"}</td>
                      <td><span className={`badge ${badgeForAction(h.alloc_verdict)}`}>{h.alloc_verdict}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="card">
            <h3>Trade Log ({snap.trades.length})</h3>
            {snap.trades.length === 0 ? (
              <p className="muted" style={{ margin: 0 }}>No executed trades yet. Queued orders fill on the next trading day&apos;s open.</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>Date</th>
                    <th>Action</th>
                    <th>Symbol</th>
                    <th>Qty</th>
                    <th>Fill ₹</th>
                    <th>Costs</th>
                    <th>PnL ₹</th>
                    <th>Hold Days</th>
                    <th>Est. Tax</th>
                    <th>Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {snap.trades.slice(0, 50).map((t, i) => (
                    <tr key={`${t.date}-${t.symbol}-${t.action}-${i}`}>
                      <td>{t.date}</td>
                      <td><span className={`badge ${badgeForAction(t.action)}`}>{t.action}</span></td>
                      <td>{t.symbol}</td>
                      <td>{t.qty}</td>
                      <td>₹{t.price.toFixed(2)}</td>
                      <td className="muted">{fmtInr(t.costs)}</td>
                      <td style={{ color: t.pnl >= 0 ? "var(--good)" : "var(--critical)", fontWeight: 600 }}>
                        {t.action === "BUY" ? "—" : `${fmtInr(t.pnl)} (${fmtPct(t.pnl_pct)})`}
                      </td>
                      <td>{t.action === "BUY" ? "—" : t.hold_days}</td>
                      <td className="muted">{t.est_tax > 0 ? fmtInr(t.est_tax) : "—"}</td>
                      <td className="muted">{t.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h3 style={{ margin: 0 }}>
                Latest Local Screen Survivors ({snap.last_screen_passed} / {snap.last_universe_size})
              </h3>
              <button type="button" onClick={() => setShowScreen((v) => !v)}>
                {showScreen ? "Hide Top 25" : "Show Top 25"}
              </button>
            </div>
            {showScreen && snap.last_screen_top.length > 0 && (
              <table style={{ marginTop: 10 }}>
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Symbol</th>
                    <th>Close</th>
                    <th>12M Ret</th>
                    <th>RS vs Nifty</th>
                    <th>vs 52W High</th>
                    <th>20D Value</th>
                    <th>4 ATR Stop</th>
                  </tr>
                </thead>
                <tbody>
                  {snap.last_screen_top.map((r) => (
                    <tr key={r.symbol}>
                      <td>#{r.rank}</td>
                      <td>
                        <button type="button" className="chip" onClick={() => onOpenSymbol(r.symbol.replace(/\.NS$/i, ""))}>
                          {r.symbol}{r.held ? " ★" : ""}
                        </button>
                      </td>
                      <td>₹{r.close.toFixed(2)}</td>
                      <td>{fmtPct(r.ret_252_pct)}</td>
                      <td>{fmtPct(r.rs_252_pct)}</td>
                      <td>{fmtPct(r.pct_from_high)}</td>
                      <td>₹{r.avg_val_20_cr.toFixed(1)} Cr</td>
                      <td>{r.stop_ref ? `₹${r.stop_ref.toFixed(2)}` : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </>
      )}
    </div>
  );
}
