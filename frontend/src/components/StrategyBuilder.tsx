import React, { useEffect, useState } from "react";
import {
  api,
  CustomStrategyDraftResponse,
  StrategyCompareResponse,
  StrategyInfo,
} from "../api";

interface Props {
  symbol: string;
  strategies: StrategyInfo[];
  onStrategiesChange: (list: StrategyInfo[]) => void;
  onUseStrategy: (key: string, tab: "analyze" | "replay") => void;
}

const STARTER_PROMPTS = [
  "Strong relative strength trend: buy when rs_6m > 0.05 and close > sma_100 and rvol_20 < 0.45. Exit when close crosses below sma_100. 3 ATR safety stop.",
  "Slow breakout: buy when close crosses above high_50 with volume_surge. Trail with 3.5 ATR chandelier and exit below sma_50.",
  "Pullback inside uptrend: buy when golden_cross is true, close > sma_200, and rsi_10 < 40. Exit when rsi_10 > 70 or close < sma_50.",
];

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${v.toFixed(1)}%`;
}

function fmtInr(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `₹${Math.round(v).toLocaleString("en-IN")}`;
}

export default function StrategyBuilder({
  symbol,
  strategies,
  onStrategiesChange,
  onUseStrategy,
}: Props) {
  const [prompt, setPrompt] = useState<string>("");
  const [llmConfigured, setLlmConfigured] = useState<boolean>(false);
  const [llmModel, setLlmModel] = useState<string>("");
  const [catalogInfo, setCatalogInfo] = useState<{
    baseCount: number;
    featureCount: number;
    paramCount: number;
  } | null>(null);

  const [draft, setDraft] = useState<CustomStrategyDraftResponse | null>(null);
  const [specText, setSpecText] = useState<string>("");
  const [showJson, setShowJson] = useState<boolean>(false);
  const [refiningKey, setRefiningKey] = useState<string | null>(null);

  const [compareSym, setCompareSym] = useState<string>(symbol);
  const [compareStart, setCompareStart] = useState<string>("2023-01-01");
  const [compareRes, setCompareRes] = useState<StrategyCompareResponse | null>(null);

  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [presets, setPresets] = useState<string[]>(["momentum_12m", "momentum_12m_frama_half"]);
  const [presetLabels, setPresetLabels] = useState<Record<string, string>>({});
  const [showLegacy, setShowLegacy] = useState<boolean>(false);

  useEffect(() => {
    setCompareSym(symbol);
  }, [symbol]);

  useEffect(() => {
    api
      .backtestUniverses()
      .then((res) => {
        setPresets(res.portfolio_presets);
        setPresetLabels(res.portfolio_preset_labels || {});
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    api
      .customCatalog()
      .then((res) => {
        setLlmConfigured(res.llm_configured);
        setLlmModel(res.llm_model);
        setCatalogInfo({
          baseCount: Object.keys(res.catalog.base_indicators).length,
          featureCount: Object.keys(res.catalog.research_features).length,
          paramCount: res.catalog.parameterized.length,
        });
      })
      .catch(() => {});
  }, []);

  const customStrategies = strategies.filter((s) => s.custom);
  const legacyStrategies = strategies.filter((s) => !s.custom && !presets.includes(s.key));
  const customByKey = new Map(customStrategies.map((s) => [s.key, s]));
  const activeRows = [
    ...presets.map((k) => {
      const customMatch = customByKey.get(k);
      return {
        key: k,
        name: presetLabels[k] || customMatch?.name || k,
        kind: k === "momentum_12m" ? "Live Paper Bot" : "Preset",
        stopLabel: "4 ATR / 8 ATR",
        description:
          k === "momentum_12m"
            ? "12M return > 0, RS vs Nifty > 0, above SMA200, monthly top-20 rank (exit >40 or <SMA200)."
            : k === "momentum_12m_frama_half"
            ? "Same 12M momentum rules with 0.5× slot size on new buys when FRAMA(26, 1.5) is not green."
            : customMatch?.description || "Ranked portfolio preset",
        custom: customMatch,
      };
    }),
    ...customStrategies
      .filter((s) => !presets.includes(s.key))
      .map((s) => ({
        key: s.key,
        name: s.name,
        kind: "Custom",
        stopLabel: `${(s.stop_atr_mult ?? 3) > 0 ? `${s.stop_atr_mult ?? 3} ATR` : "Rule"} / ${
          s.trail_atr_mult !== null && s.trail_atr_mult !== undefined ? `${s.trail_atr_mult} ATR` : "Rule exit"
        }`,
        description: s.description,
        custom: s,
      })),
  ];

  const parseCurrentSpec = (): Record<string, unknown> => {
    const parsed = JSON.parse(specText);
    if (!parsed || typeof parsed !== "object") {
      throw new Error("Strategy spec JSON must be an object");
    }
    return parsed as Record<string, unknown>;
  };

  const handleDraft = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!prompt.trim()) return;
    setLoading("draft");
    setError(null);
    setNotice(null);
    setCompareRes(null);
    try {
      let existingSpec: Record<string, unknown> | undefined;
      if (refiningKey && specText.trim()) {
        try {
          existingSpec = parseCurrentSpec();
        } catch {
          existingSpec = undefined;
        }
      }
      const res = await api.draftStrategy({
        prompt: prompt.trim(),
        existing_key: refiningKey || undefined,
        existing_spec: existingSpec,
        run_research_check: true,
        log_research: true,
      });
      setDraft(res);
      setSpecText(JSON.stringify(res.spec, null, 2));
      setNotice(`Drafted using ${res.model}. Review the rules and compare against Golden Cross before saving.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const handleSave = async () => {
    setLoading("save");
    setError(null);
    setNotice(null);
    try {
      const spec = parseCurrentSpec();
      const res = await api.saveCustomStrategy(spec);
      onStrategiesChange(res.strategies);
      const savedKey = String(res.spec.key || "");
      setRefiningKey(savedKey);
      setNotice(`Saved "${String(res.spec.name || savedKey)}" — it is now available in Analyze and Replay.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const handleCompare = async () => {
    setLoading("compare");
    setError(null);
    try {
      const spec = parseCurrentSpec();
      const res = await api.compareCustomStrategy({
        symbol: compareSym.trim().toUpperCase(),
        spec,
        start: compareStart,
        years: 5,
        sizing: "investor",
        cash: 100000,
        trim_amount: 0,
        sell_fraction: 0.5,
        strict_strategy_exit: true,
        baseline: "golden_cross",
      });
      setCompareRes(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const handleLoadForRefine = async (key: string) => {
    setLoading(`load:${key}`);
    setError(null);
    setNotice(null);
    setCompareRes(null);
    try {
      const res = await api.getCustomStrategy(key);
      setDraft({
        spec: res.spec,
        human_summary: res.human_summary,
        fields_used: res.fields_used,
        warnings: [],
        research_check: null,
        model: llmModel,
      });
      setSpecText(JSON.stringify(res.spec, null, 2));
      setRefiningKey(key);
      setPrompt("");
      setNotice(`Loaded "${String(res.spec.name || key)}". Enter changes below to refine it with AI or edit the JSON directly.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(null);
    }
  };

  const handleDelete = async (key: string) => {
    setError(null);
    setNotice(null);
    try {
      await api.deleteCustomStrategy(key);
      const updated = await api.strategies();
      onStrategiesChange(updated.strategies);
      if (refiningKey === key) {
        setRefiningKey(null);
      }
      setNotice(`Deleted custom strategy "${key}".`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const rc = draft?.research_check;

  return (
    <div>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <h3 style={{ margin: 0 }}>AI Strategy Builder</h3>
          <span className={`badge ${llmConfigured ? "good" : "warning"}`}>
            {llmConfigured ? `LiteLLM Ready · ${llmModel}` : `Set GEMINI_API_KEY in .env (${llmModel || "gemini/gemini-3.5-flash-lite"})`}
          </span>
        </div>
        <p className="muted" style={{ marginTop: 6, marginBottom: 10 }}>
          Compile a plain-English idea once into a strictly causal JSON rule — then run it deterministically in Analyze and Replay with zero LLM cost per run.
          {catalogInfo &&
            ` Access to ${catalogInfo.baseCount} indicators, ${catalogInfo.featureCount} research features, and ${catalogInfo.paramCount} parameterized patterns (e.g. sma_100, rsi_10, high_50, rs_126).`}
        </p>

        {!llmConfigured && (
          <div className="error-box" style={{ background: "#fef6e0", color: "#8a5a00", borderColor: "#f2d68b" }}>
            LLM drafting is not configured yet. Add <code>GEMINI_API_KEY</code> to <code>.env</code> (and keep{" "}
            <code>LLM_MODEL=gemini/gemini-3.5-flash-lite</code>). You can still edit or save JSON specs manually below.
          </div>
        )}

        <div className="toolbar" style={{ marginBottom: 8 }}>
          {STARTER_PROMPTS.map((p, idx) => (
            <button
              key={idx}
              type="button"
              className="chip"
              onClick={() => {
                setRefiningKey(null);
                setPrompt(p);
              }}
            >
              Example {idx + 1}
            </button>
          ))}
          {refiningKey && (
            <button
              type="button"
              className="chip active"
              onClick={() => {
                setRefiningKey(null);
                setNotice("Switched back to new strategy mode.");
              }}
            >
              Refining: {refiningKey} ×
            </button>
          )}
        </div>

        <form onSubmit={handleDraft}>
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            rows={3}
            placeholder={
              refiningKey
                ? `Describe how to modify "${refiningKey}" (e.g., "tighten exit to sma_50 and add rsi < 70 filter")...`
                : "Describe your strategy rules in plain English (entry, exit, stop/trailing, optional trim note)..."
            }
            style={{
              width: "100%",
              padding: "9px 11px",
              border: "1px solid var(--border)",
              borderRadius: 6,
              fontFamily: "inherit",
              fontSize: 13,
              resize: "vertical",
              marginBottom: 10,
            }}
          />
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <button type="submit" className="primary" disabled={loading !== null || !prompt.trim()}>
              {loading === "draft" ? "Drafting..." : refiningKey ? "Refine with AI" : "Draft Strategy"}
            </button>
            <button type="button" onClick={() => setShowJson((v) => !v)}>
              {showJson ? "Hide JSON Spec" : "Show / Edit JSON Spec"}
            </button>
          </div>
        </form>
      </div>

      {error && <div className="error-box">{error}</div>}
      {notice && (
        <div
          className="card"
          style={{ background: "#f2fbf2", borderColor: "#b8e6b8", color: "#1d6e1d", padding: "10px 14px" }}
        >
          {notice}
        </div>
      )}

      {(draft || showJson) && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <h3 style={{ margin: 0 }}>
              {draft ? `${String(draft.spec.name || draft.spec.key)} (${String(draft.spec.key || "")})` : "Manual JSON Spec"}
            </h3>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button type="button" className="primary" onClick={handleSave} disabled={loading !== null || !specText.trim()}>
                {loading === "save" ? "Saving..." : "Save Strategy"}
              </button>
            </div>
          </div>

          {draft && (
            <>
              {Boolean(draft.spec.hypothesis) && (
                <p className="muted" style={{ marginTop: 6 }}>
                  <strong>Hypothesis:</strong> {String(draft.spec.hypothesis)}
                </p>
              )}
              <div className="grid-2" style={{ marginTop: 10 }}>
                <div className="tile">
                  <div className="tile-label">Entry Rule</div>
                  <div style={{ fontWeight: 600, marginTop: 4 }}>{draft.human_summary.entry}</div>
                </div>
                <div className="tile">
                  <div className="tile-label">Exit & Risk</div>
                  <div style={{ fontWeight: 600, marginTop: 4 }}>{draft.human_summary.exit}</div>
                  <div className="muted" style={{ marginTop: 4 }}>
                    Safety stop: {draft.human_summary.stop_atr_mult > 0 ? `${draft.human_summary.stop_atr_mult} ATR` : "Rule-managed (no ATR stop)"}
                    {draft.human_summary.trailing_chandelier_mult
                      ? ` · Trail: ${draft.human_summary.trailing_chandelier_mult} ATR Chandelier`
                      : ""}
                    {draft.human_summary.max_bars ? ` · Time stop: ${draft.human_summary.max_bars} bars` : ""}
                  </div>
                </div>
              </div>

              {draft.human_summary.trim && (
                <div className="muted" style={{ marginBottom: 8 }}>
                  <strong>Trim note (investor mode):</strong> {draft.human_summary.trim}
                </div>
              )}

              {draft.fields_used.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 10 }}>
                  {draft.fields_used.map((f) => (
                    <span key={f} className="badge neutral" style={{ textTransform: "none" }}>
                      {f}
                    </span>
                  ))}
                </div>
              )}

              {draft.warnings.map((w, i) => (
                <div key={i} className="muted" style={{ color: "#8a5a00", marginBottom: 4 }}>
                  ⚠ {w}
                </div>
              ))}

              {rc && rc.status === "ok" && rc.result && (
                <div className="tile" style={{ marginTop: 10 }}>
                  <div className="tile-label">Backend Research OOS Check ({rc.result.verdict})</div>
                  <div className="muted" style={{ fontFamily: "monospace", margin: "4px 0" }}>
                    {rc.result.expr}
                  </div>
                  <div style={{ display: "flex", gap: 18, flexWrap: "wrap", fontSize: 13 }}>
                    <span>
                      <strong>Train:</strong> n={rc.result.train.n}, lift={rc.result.train.lift ?? "—"}, good=
                      {fmtPct(rc.result.train.good_rate * 100)}
                    </span>
                    <span>
                      <strong>Test (OOS):</strong> n={rc.result.test.n}, lift={rc.result.test.lift ?? "—"}, good=
                      {fmtPct(rc.result.test.good_rate * 100)}
                    </span>
                  </div>
                </div>
              )}
              {rc && rc.status !== "ok" && rc.message && (
                <div className="muted" style={{ marginTop: 8 }}>
                  Research OOS check: {rc.message}
                </div>
              )}
            </>
          )}

          {showJson && (
            <textarea
              value={specText}
              onChange={(e) => setSpecText(e.target.value)}
              rows={14}
              spellCheck={false}
              style={{
                width: "100%",
                marginTop: 10,
                padding: 10,
                fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
                fontSize: 12,
                border: "1px solid var(--border)",
                borderRadius: 6,
              }}
            />
          )}

          <div style={{ borderTop: "1px solid var(--border)", marginTop: 14, paddingTop: 12 }}>
            <div className="toolbar" style={{ marginBottom: 8 }}>
              <strong style={{ fontSize: 13 }}>Quick Compare vs. Golden Cross (Buy ₹1L · Sell 50% on strategy exit)</strong>
              <input
                value={compareSym}
                onChange={(e) => setCompareSym(e.target.value.toUpperCase())}
                style={{ width: 120 }}
                aria-label="Compare symbol"
              />
              <input
                type="date"
                value={compareStart}
                onChange={(e) => setCompareStart(e.target.value)}
                aria-label="Compare start date"
              />
              <button type="button" onClick={handleCompare} disabled={loading !== null || !specText.trim()}>
                {loading === "compare" ? "Comparing..." : "Run Compare"}
              </button>
            </div>

            {compareRes && (
              <table>
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>XIRR</th>
                    <th>Matched B&H XIRR</th>
                    <th>Total PnL</th>
                    <th>Peak Deployed</th>
                    <th>Trades / Round-trips</th>
                    <th>Win Rate</th>
                    <th>Profit Factor</th>
                  </tr>
                </thead>
                <tbody>
                  {[compareRes.candidate, compareRes.baseline].map((side) => (
                    <tr key={side.key}>
                      <td>
                        <strong>{side.name}</strong>
                      </td>
                      <td>{fmtPct(side.summary.xirr_pct)}</td>
                      <td>{fmtPct(side.summary.matched_bh_xirr_pct)}</td>
                      <td>{fmtInr(side.summary.total_pnl)}</td>
                      <td>{fmtInr(side.summary.peak_net_invested)}</td>
                      <td>
                        {side.summary.trades} / {side.summary.round_trips}
                      </td>
                      <td>{fmtPct(side.summary.win_rate)}</td>
                      <td>{side.summary.profit_factor !== null ? side.summary.profit_factor.toFixed(2) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
          <h3 style={{ margin: 0 }}>Your Strategies ({activeRows.length})</h3>
          {legacyStrategies.length > 0 && (
            <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12 }}>
              <input type="checkbox" checked={showLegacy} onChange={(e) => setShowLegacy(e.target.checked)} />
              Show legacy built-ins ({legacyStrategies.length})
            </label>
          )}
        </div>
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Type</th>
              <th>Stop / Trail</th>
              <th>Description</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {activeRows.map((row) => (
              <tr key={row.key}>
                <td>
                  <strong>{row.name}</strong>
                  <div className="muted" style={{ fontFamily: "monospace", fontSize: 11 }}>{row.key}</div>
                </td>
                <td style={{ whiteSpace: "nowrap" }}>
                  <span className="badge">{row.kind}</span>
                </td>
                <td style={{ whiteSpace: "nowrap", fontSize: 12 }}>
                  <span className="badge">{row.stopLabel}</span>
                </td>
                <td className="muted">{row.description}</td>
                <td style={{ whiteSpace: "nowrap" }}>
                  {row.custom ? (
                    <>
                      <button type="button" className="chip" onClick={() => onUseStrategy(row.key, "replay")}>
                        Replay
                      </button>{" "}
                      <button type="button" className="chip" onClick={() => onUseStrategy(row.key, "analyze")}>
                        Analyze
                      </button>{" "}
                      <button type="button" className="chip" onClick={() => handleLoadForRefine(row.key)}>
                        Refine
                      </button>{" "}
                      <button type="button" className="chip" onClick={() => handleDelete(row.key)}>
                        Delete
                      </button>
                    </>
                  ) : (
                    <span className="muted" style={{ fontSize: 12 }}>Use in Backtest / Finder</span>
                  )}
                </td>
              </tr>
            ))}
            {showLegacy &&
              legacyStrategies.map((s) => (
                <tr key={s.key} style={{ opacity: 0.72 }}>
                  <td>
                    <strong>{s.name}</strong>
                    <div className="muted" style={{ fontFamily: "monospace", fontSize: 11 }}>{s.key}</div>
                  </td>
                  <td style={{ whiteSpace: "nowrap" }}>
                    <span className="badge">Legacy</span>
                  </td>
                  <td style={{ whiteSpace: "nowrap", fontSize: 12 }}>
                    <span className="badge">
                      {(s.stop_atr_mult ?? 3) > 0 ? `${s.stop_atr_mult ?? 3} ATR` : "Rule"} /{" "}
                      {s.trail_atr_mult !== null && s.trail_atr_mult !== undefined
                        ? `${s.trail_atr_mult} ATR`
                        : "Rule exit"}
                    </span>
                  </td>
                  <td className="muted">{s.description}</td>
                  <td style={{ whiteSpace: "nowrap" }}>
                    <button type="button" className="chip" onClick={() => onUseStrategy(s.key, "replay")}>
                      Replay
                    </button>{" "}
                    <button type="button" className="chip" onClick={() => onUseStrategy(s.key, "analyze")}>
                      Analyze
                    </button>
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
