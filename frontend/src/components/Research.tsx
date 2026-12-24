import React, { useEffect, useState } from "react";
import { api } from "../api";

export default function Research() {
  const [status, setStatus] = useState<Record<string, unknown> | null>(null);
  const [split, setSplit] = useState<"stock" | "time">("stock");
  const [features, setFeatures] = useState<Array<Record<string, unknown>>>([]);
  const [selectedFeat, setSelectedFeat] = useState<Record<string, unknown> | null>(null);
  const [logEntries, setLogEntries] = useState<Array<Record<string, unknown>>>([]);

  const [expr, setExpr] = useState("");
  const [why, setWhy] = useState("");
  const [recordLog, setRecordLog] = useState(false);
  const [ruleResult, setRuleResult] = useState<Record<string, unknown> | null>(null);

  const [buildYears, setBuildYears] = useState(5);
  const [buildHorizon, setBuildHorizon] = useState(60);
  const [buildTarget, setBuildTarget] = useState(15);
  const [buildMaxDd, setBuildMaxDd] = useState(7);

  const [tradeFiles, setTradeFiles] = useState<string[]>([]);
  const [selectedTrades, setSelectedTrades] = useState("");
  const [losses, setLosses] = useState<Record<string, unknown> | null>(null);
  const [showLossTrades, setShowLossTrades] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshAll = async (sp: "stock" | "time" = split) => {
    try {
      const [st, lg, tf] = await Promise.all([
        api.researchStatus(),
        api.researchLog(),
        api.researchTrades(),
      ]);
      setStatus(st);
      setLogEntries(lg.entries);
      setTradeFiles(tf.files);
      if (st.has_dataset) {
        const fRes = await api.researchFeatures(sp);
        setFeatures(fRes.features);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    refreshAll(split);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [split]);

  // Poll build job while running
  useEffect(() => {
    const job = status?.job as { status?: string } | undefined;
    if (job?.status !== "running") return;
    const id = setInterval(() => {
      refreshAll(split);
    }, 2000);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status, split]);

  const handleBuild = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      await api.researchBuild({
        universe: "universe.txt",
        years: buildYears,
        horizon: buildHorizon,
        target_pct: buildTarget / 100,
        max_dd_pct: buildMaxDd / 100,
      });
      await refreshAll(split);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleInspectFeature = async (name: string) => {
    try {
      const res = await api.researchFeature(name, split);
      setSelectedFeat(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleTestRule = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const res = await api.researchRule({ expr, why, split, log: recordLog });
      setRuleResult(res);
      if (recordLog) {
        const lg = await api.researchLog();
        setLogEntries(lg.entries);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleLoadLosses = async (file: string) => {
    setSelectedTrades(file);
    if (!file) {
      setLosses(null);
      return;
    }
    try {
      const res = await api.researchLosses(file);
      setLosses(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const meta = status?.meta as Record<string, unknown> | undefined;
  const baseRates = (status?.base_rates as Record<string, { train?: number; test?: number }> | undefined)?.[split];
  const job = status?.job as { status?: string; error?: string } | undefined;

  return (
    <div>
      {error && <div className="error-box">{error}</div>}

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <h3 style={{ margin: 0 }}>Research Dataset</h3>
          <div>
            <span className="muted" style={{ marginRight: 6 }}>Split:</span>
            <button type="button" className={`chip ${split === "stock" ? "active" : ""}`} onClick={() => setSplit("stock")}>
              By Stock
            </button>{" "}
            <button type="button" className={`chip ${split === "time" ? "active" : ""}`} onClick={() => setSplit("time")}>
              By Time
            </button>
          </div>
        </div>

        {meta ? (
          <div className="tiles" style={{ marginTop: 10 }}>
            <div className="tile">
              <div className="tile-label">Bars / Stocks / Years</div>
              <div className="tile-val">
                {Number(meta.rows).toLocaleString()} / {String(meta.stocks)} / {String(meta.years)}Y
              </div>
            </div>
            <div className="tile">
              <div className="tile-label">Label Rule &amp; Base Rate</div>
              <div className="tile-val">{(Number(meta.base_rate) * 100).toFixed(1)}%</div>
              <div className="muted">
                +{Math.round(Number(meta.target_pct) * 100)}% before -{Math.round(Number(meta.max_dd_pct) * 100)}% in{" "}
                {String(meta.horizon)}d
              </div>
            </div>
            <div className="tile">
              <div className="tile-label">Train / Test ({split})</div>
              <div className="tile-val">
                {baseRates?.train != null ? `${(baseRates.train * 100).toFixed(1)}%` : "-"} /{" "}
                {baseRates?.test != null ? `${(baseRates.test * 100).toFixed(1)}%` : "-"}
              </div>
            </div>
          </div>
        ) : (
          <p className="muted">No dataset built yet. Use the form below to build from universe.txt.</p>
        )}

        <form className="toolbar" onSubmit={handleBuild} style={{ marginTop: 8 }}>
          <label className="muted">
            Years <input type="number" value={buildYears} onChange={(e) => setBuildYears(Number(e.target.value))} style={{ width: 65 }} />
          </label>
          <label className="muted">
            Horizon <input type="number" value={buildHorizon} onChange={(e) => setBuildHorizon(Number(e.target.value))} style={{ width: 65 }} />
          </label>
          <label className="muted">
            Target % <input type="number" value={buildTarget} onChange={(e) => setBuildTarget(Number(e.target.value))} style={{ width: 65 }} />
          </label>
          <label className="muted">
            Max DD % <input type="number" value={buildMaxDd} onChange={(e) => setBuildMaxDd(Number(e.target.value))} style={{ width: 65 }} />
          </label>
          <button type="submit" disabled={job?.status === "running"}>
            {job?.status === "running" ? "Building..." : "Rebuild Dataset"}
          </button>
          {job?.error && <span style={{ color: "var(--critical)" }}>{job.error}</span>}
        </form>
      </div>

      <div className="card">
        <h3>Rule Tester</h3>
        <form onSubmit={handleTestRule}>
          <div className="toolbar">
            <input
              placeholder="Pandas query (e.g. rs_6m > 0.3 and atr_pct < 3)"
              value={expr}
              onChange={(e) => setExpr(e.target.value)}
              style={{ flex: 1, minWidth: 260 }}
              required
            />
            <input
              placeholder="Hypothesis (why)"
              value={why}
              onChange={(e) => setWhy(e.target.value)}
              style={{ width: 220 }}
            />
            <label className="muted">
              <input type="checkbox" checked={recordLog} onChange={(e) => setRecordLog(e.target.checked)} /> Record to log
            </label>
            <button type="submit" className="primary">
              Test Rule
            </button>
          </div>
        </form>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginBottom: 10 }}>
          {features.map((f) => {
            const fname = String(f.feature);
            return (
              <button
                key={fname}
                type="button"
                className="chip"
                title={String(f.description || "")}
                onClick={() => setExpr((prev) => (prev ? `${prev} and ${fname}` : fname))}
              >
                {fname}
              </button>
            );
          })}
        </div>

        {ruleResult && (
          <div className="tiles">
            <div className="tile">
              <div className="tile-label">Verdict</div>
              <div className="tile-val">{String(ruleResult.verdict)}</div>
            </div>
            <div className="tile">
              <div className="tile-label">Train Lift (n)</div>
              <div className="tile-val">
                {String((ruleResult.train as Record<string, unknown>)?.lift ?? "NA")}x (
                {String((ruleResult.train as Record<string, unknown>)?.n ?? 0)})
              </div>
            </div>
            <div className="tile">
              <div className="tile-label">Test Lift (n)</div>
              <div className="tile-val">
                {String((ruleResult.test as Record<string, unknown>)?.lift ?? "NA")}x (
                {String((ruleResult.test as Record<string, unknown>)?.n ?? 0)})
              </div>
            </div>
          </div>
        )}
      </div>

      {features.length > 0 && (
        <div className="card">
          <h3>Feature Ranking ({split} split)</h3>
          <table>
            <thead>
              <tr>
                <th>Feature</th>
                <th>Description</th>
                <th>Train Spread</th>
                <th>Test Spread</th>
                <th>Stable Buckets</th>
              </tr>
            </thead>
            <tbody>
              {features.map((f) => {
                const name = String(f.feature);
                return (
                  <tr
                    key={name}
                    onClick={() => handleInspectFeature(name)}
                    style={{ cursor: "pointer" }}
                  >
                    <td>
                      <strong>{name}</strong>
                    </td>
                    <td className="muted">{String(f.description || "")}</td>
                    <td>{Number(f.train_spread).toFixed(3)}</td>
                    <td>
                      <strong>{Number(f.test_spread).toFixed(3)}</strong>
                    </td>
                    <td>
                      {Number(f.stable_count) > 0 ? (
                        <span className="badge good">{String(f.stable_count)} stable</span>
                      ) : (
                        <span className="muted">0</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          {selectedFeat && (
            <div style={{ marginTop: 14 }}>
              <h4>
                Buckets: {String(selectedFeat.feature)}{" "}
                <span className="muted">({String(selectedFeat.description || "")})</span>
              </h4>
              <table>
                <thead>
                  <tr>
                    <th>Bucket</th>
                    <th>Train (n)</th>
                    <th>Train Lift</th>
                    <th>Test (n)</th>
                    <th>Test Lift</th>
                    <th>Stable</th>
                  </tr>
                </thead>
                <tbody>
                  {((selectedFeat.buckets as Array<Record<string, unknown>>) || []).map((b) => {
                    const tr = b.train as { n: number; lift: number | null };
                    const te = b.test as { n: number; lift: number | null };
                    return (
                      <tr key={String(b.bucket)}>
                        <td>{String(b.bucket)}</td>
                        <td>{tr.n}</td>
                        <td>
                          <span className="bar-wrap">
                            <span>{tr.lift != null ? `${tr.lift.toFixed(2)}x` : "-"}</span>
                            {tr.lift != null && (
                              <span
                                className="bar-fill train"
                                style={{ width: Math.min(120, Math.round(tr.lift * 50)) }}
                              />
                            )}
                          </span>
                        </td>
                        <td>{te.n}</td>
                        <td>
                          <span className="bar-wrap">
                            <span>{te.lift != null ? `${te.lift.toFixed(2)}x` : "-"}</span>
                            {te.lift != null && (
                              <span
                                className="bar-fill test"
                                style={{ width: Math.min(120, Math.round(te.lift * 50)) }}
                              />
                            )}
                          </span>
                        </td>
                        <td>{b.stable ? <span className="badge good">STABLE</span> : ""}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      <div className="card">
        <h3>Research Log ({logEntries.length})</h3>
        {logEntries.length === 0 ? (
          <p className="muted">No logged hypotheses yet.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Condition</th>
                <th>Hypothesis</th>
                <th>Train Lift</th>
                <th>Test Lift</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody>
              {logEntries.map((e, i) => (
                <tr
                  key={i}
                  style={{ cursor: "pointer" }}
                  onClick={() => {
                    setExpr(String(e.expr || ""));
                    setWhy(String(e.why || ""));
                  }}
                >
                  <td>
                    <code>{String(e.expr || "")}</code>
                  </td>
                  <td>{String(e.why || "")}</td>
                  <td>{String((e.train as Record<string, unknown>)?.lift ?? "-")}</td>
                  <td>{String((e.test as Record<string, unknown>)?.lift ?? "-")}</td>
                  <td>
                    <span className="badge neutral">{String(e.verdict || "")}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="card">
        <div className="toolbar">
          <h3 style={{ margin: 0 }}>Loss Taxonomy</h3>
          <select value={selectedTrades} onChange={(e) => handleLoadLosses(e.target.value)}>
            <option value="">Select backtest trades CSV...</option>
            {tradeFiles.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </div>
        {losses && (
          <>
            <table>
              <thead>
                <tr>
                  <th>Category</th>
                  <th>Meaning</th>
                  <th>Count</th>
                  <th>Total P&amp;L</th>
                  <th>Avg Bars</th>
                </tr>
              </thead>
              <tbody>
                {((losses.categories as Array<Record<string, unknown>>) || []).map((c) => (
                  <tr key={String(c.category)}>
                    <td>
                      <strong>{String(c.category)}</strong>
                    </td>
                    <td className="muted">{String(c.meaning)}</td>
                    <td>{String(c.count)}</td>
                    <td>{Number(c.total_pnl).toLocaleString()}</td>
                    <td>{String(c.avg_bars)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <button
              type="button"
              style={{ marginTop: 10 }}
              onClick={() => setShowLossTrades((v) => !v)}
            >
              {showLossTrades ? "Hide trades" : `Show trades (${String(losses.total_trades)})`}
            </button>
            {showLossTrades && (
              <table style={{ marginTop: 8 }}>
                <thead>
                  <tr>
                    <th>Symbol</th>
                    <th>Entry</th>
                    <th>Exit</th>
                    <th>Bars</th>
                    <th>P&amp;L</th>
                    <th>Category</th>
                  </tr>
                </thead>
                <tbody>
                  {((losses.trades as Array<Record<string, unknown>>) || []).map((t, i) => (
                    <tr key={i}>
                      <td>{String(t.symbol)}</td>
                      <td>{String(t.entry_time)}</td>
                      <td>{String(t.exit_time)}</td>
                      <td>{String(t.bars_held)}</td>
                      <td>{Number(t.pnl).toLocaleString()}</td>
                      <td>{String(t.category)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </>
        )}
      </div>
    </div>
  );
}
