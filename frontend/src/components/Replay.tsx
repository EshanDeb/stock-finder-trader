import React, { useEffect, useState } from "react";
import { api, ReplayResponse, StrategyInfo } from "../api";
import ReplayChart from "./ReplayChart";

interface Props {
  symbol: string;
  strategy: string;
  strategies: StrategyInfo[];
  onSymbolChange: (sym: string) => void;
  onStrategyChange: (key: string) => void;
}

function isoMonthsAgo(months: number): string {
  const d = new Date();
  d.setMonth(d.getMonth() - months);
  return d.toISOString().slice(0, 10);
}

export default function Replay({ symbol, strategy, strategies, onSymbolChange, onStrategyChange }: Props) {
  const [startDate, setStartDate] = useState<string>(() => isoMonthsAgo(12));
  const [monthsPreset, setMonthsPreset] = useState<number>(12);
  const [sizing, setSizing] = useState<"investor" | "lots" | "all_in" | "risk">("all_in");
  const [cash, setCash] = useState<number>(50000);
  const [trimAmount, setTrimAmount] = useState<number>(0);
  const [sellFraction, setSellFraction] = useState<number>(1.0);
  const [strictExit, setStrictExit] = useState<boolean>(true);
  const [maxLots, setMaxLots] = useState<number>(3);
  const [cooldown, setCooldown] = useState<number>(5);
  const [riskPct, setRiskPct] = useState<number>(2);
  const [showIgnored, setShowIgnored] = useState<boolean>(false);

  const [data, setData] = useState<ReplayResponse | null>(null);
  const [cursor, setCursor] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<number>(4);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const applyPreset = (m: number) => {
    setMonthsPreset(m);
    setStartDate(isoMonthsAgo(m));
  };

  const runReplay = async () => {
    setPlaying(false);
    setLoading(true);
    setError(null);
    const years = Math.max(2, Math.ceil(monthsPreset / 12) + 1);
    try {
      const res = await api.replay({
        symbol,
        start: startDate,
        years,
        cash,
        trim_amount: trimAmount,
        sell_fraction: sizing === "investor" ? sellFraction : 1,
        strict_strategy_exit: strictExit,
        sizing,
        max_lots: maxLots,
        add_cooldown_bars: cooldown,
        risk_pct: riskPct / 100,
        strategy,
      });
      setData(res);
      setCursor(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!playing || !data) return;
    const interval = setInterval(() => {
      setCursor((c) => {
        if (c >= data.steps.length - 1) {
          setPlaying(false);
          return c;
        }
        return c + 1;
      });
    }, Math.max(40, Math.round(600 / speed)));
    return () => clearInterval(interval);
  }, [playing, speed, data]);

  const step = data?.steps[cursor];
  const finished = data ? cursor >= data.steps.length - 1 : false;

  const events: Array<{ time: string; action: Record<string, unknown> }> = [];
  let ignoredCount = 0;
  if (data) {
    for (let i = cursor; i >= 0; i--) {
      const st = data.steps[i];
      for (const act of st.actions) {
        if (act.type === "IGNORED") {
          ignoredCount += 1;
          if (!showIgnored) continue;
        }
        events.push({ time: st.time, action: act });
      }
    }
  }

  return (
    <div>
      <div className="card">
        <div className="toolbar">
          <label className="muted">
            Symbol{" "}
            <input
              value={symbol}
              onChange={(e) => onSymbolChange(e.target.value.toUpperCase())}
              placeholder="e.g. RELIANCE"
              style={{ width: 130 }}
            />
          </label>
          <label className="muted">
            Strategy{" "}
            <select value={strategy} onChange={(e) => onStrategyChange(e.target.value)}>
              {strategies.length === 0 ? (
                <option value={strategy}>{strategy}</option>
              ) : (
                <>
                  {strategies.filter((s) => s.custom).length > 0 && (
                    <optgroup label="Your Strategies">
                      {strategies
                        .filter((s) => s.custom)
                        .map((s) => (
                          <option key={s.key} value={s.key}>{s.name}</option>
                        ))}
                    </optgroup>
                  )}
                  {strategies.filter((s) => !s.custom).length > 0 && (
                    <optgroup label="Legacy Built-ins">
                      {strategies
                        .filter((s) => !s.custom)
                        .map((s) => (
                          <option key={s.key} value={s.key}>{s.name}</option>
                        ))}
                    </optgroup>
                  )}
                </>
              )}
            </select>
          </label>
        </div>

        <div className="toolbar">
          <strong>Start:</strong>
          {[
            [1, "1M"],
            [3, "3M"],
            [6, "6M"],
            [12, "1Y"],
            [24, "2Y"],
          ].map(([m, lbl]) => (
            <button
              key={String(lbl)}
              type="button"
              className={`chip ${monthsPreset === m ? "active" : ""}`}
              onClick={() => applyPreset(Number(m))}
            >
              {lbl}
            </button>
          ))}
          <input
            type="date"
            value={startDate}
            onChange={(e) => {
              setStartDate(e.target.value);
              const diffMonths = Math.max(
                1,
                Math.ceil((Date.now() - new Date(e.target.value).getTime()) / (30.4 * 86400 * 1000))
              );
              setMonthsPreset(diffMonths);
            }}
          />
          <span className="muted" style={{ marginLeft: 8 }}>Mode:</span>
          {(
            [
              ["all_in", "Fixed Corpus (1 Slot)"],
              ["lots", "Lots (Capped)"],
              ["risk", "Risk-based"],
              ["investor", "Unlimited SIP"],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              className={`chip ${sizing === k ? "active" : ""}`}
              onClick={() => setSizing(k)}
            >
              {lbl}
            </button>
          ))}
        </div>

        <p className="muted" style={{ fontSize: 12, marginTop: -4, marginBottom: 8 }}>
          {sizing === "all_in" &&
            "Fixed corpus (matches 1 Paper Bot slot): never adds extra cash, honors initial & trailing stops, sells 100% on exit, and re-compounds only realized cash."}
          {sizing === "lots" &&
            "Bounded pyramiding: buys up to Max lots × Per-lot ₹ only when closing higher, and honors initial & trailing stops."}
          {sizing === "risk" &&
            "Fixed corpus sized from Risk % divided by entry-to-stop distance (capped by available cash); honors initial & trailing stops."}
          {sizing === "investor" && (
            <span style={{ color: "var(--warning, #8a5a00)" }}>
              Unlimited SIP mode injects a fresh tranche on every BUY signal (no cash limit) and skips initial/trailing stops — deployed capital can balloon sharply.
            </span>
          )}
        </p>

        <div className="toolbar">
          <label className="muted">
            {sizing === "investor" ? "Buy tranche ₹" : sizing === "lots" ? "Per-lot ₹" : "Corpus ₹"}{" "}
            <input
              type="number"
              value={cash}
              onChange={(e) => setCash(Number(e.target.value))}
              style={{ width: 105 }}
            />
          </label>
          {sizing === "investor" && (
            <>
              <label className="muted">
                Sell on exit{" "}
                <select
                  value={sellFraction}
                  onChange={(e) => setSellFraction(Number(e.target.value))}
                >
                  <option value={0.5}>50% (half)</option>
                  <option value={1}>100% (all)</option>
                </select>
              </label>
              <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <input
                  type="checkbox"
                  checked={strictExit}
                  onChange={(e) => setStrictExit(e.target.checked)}
                />
                Strategy exits only
              </label>
              {!strictExit && (
                <label className="muted">
                  Trim ₹{" "}
                  <input
                    type="number"
                    value={trimAmount}
                    min={0}
                    onChange={(e) => setTrimAmount(Number(e.target.value))}
                    style={{ width: 95 }}
                  />
                </label>
              )}
              <label className="muted">
                Cooldown bars{" "}
                <input
                  type="number"
                  value={cooldown}
                  min={0}
                  max={100}
                  onChange={(e) => setCooldown(Number(e.target.value))}
                  style={{ width: 65 }}
                />
              </label>
            </>
          )}
          {sizing === "lots" && (
            <>
              <label className="muted">
                Max lots{" "}
                <input
                  type="number"
                  value={maxLots}
                  min={1}
                  max={20}
                  onChange={(e) => setMaxLots(Number(e.target.value))}
                  style={{ width: 65 }}
                />
              </label>
              <label className="muted">
                Cooldown bars{" "}
                <input
                  type="number"
                  value={cooldown}
                  min={0}
                  max={100}
                  onChange={(e) => setCooldown(Number(e.target.value))}
                  style={{ width: 65 }}
                />
              </label>
            </>
          )}
          {sizing === "risk" && (
            <label className="muted">
              Risk %{" "}
              <input
                type="number"
                step="0.5"
                value={riskPct}
                min={0.5}
                max={10}
                onChange={(e) => setRiskPct(Number(e.target.value))}
                style={{ width: 70 }}
              />
            </label>
          )}
          <button type="button" className="primary" onClick={runReplay} disabled={loading}>
            {loading ? "Simulating..." : "Replay"}
          </button>
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}

      {data && step && (
        <>
          <div className="card">
            <div className="toolbar">
              <button type="button" onClick={() => setCursor((c) => Math.max(0, c - 1))}>
                ◀ Step
              </button>
              <button
                type="button"
                className="primary"
                onClick={() => {
                  if (finished) setCursor(0);
                  setPlaying((p) => !p);
                }}
              >
                {playing ? "Pause" : finished ? "Restart" : cursor > 0 ? "Resume" : "Play"}
              </button>
              <button
                type="button"
                onClick={() => setCursor((c) => Math.min(data.steps.length - 1, c + 1))}
              >
                Step ▶
              </button>
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setCursor(0);
                }}
              >
                Restart
              </button>
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setCursor(data.steps.length - 1);
                }}
              >
                Skip to end
              </button>
              <span className="muted" style={{ marginLeft: 8 }}>Speed:</span>
              {[1, 2, 4, 8, 16].map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`chip ${speed === s ? "active" : ""}`}
                  onClick={() => setSpeed(s)}
                >
                  {s}x
                </button>
              ))}
              <span style={{ marginLeft: "auto", fontWeight: 600 }}>
                day {cursor + 1}/{data.steps.length} ({step.time})
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={Math.max(0, data.steps.length - 1)}
              value={cursor}
              onChange={(e) => {
                setPlaying(false);
                setCursor(Number(e.target.value));
              }}
              style={{ width: "100%", marginBottom: 10 }}
            />
            <ReplayChart
              bars={data.bars}
              steps={data.steps}
              startIndex={data.start_index}
              cursor={cursor}
            />
          </div>

          <div className="grid-3">
            <div className="card">
              <h3>Today ({step.time})</h3>
              <div>
                <span className={`badge ${step.signal.toLowerCase()}`}>{step.signal}</span>{" "}
                <strong>{step.close.toFixed(2)}</strong>{" "}
                <span className="muted">
                  ({step.confidence}, {(step.score * 100).toFixed(0)}%)
                </span>
              </div>
              <div className="layer-row">
                {Object.entries(step.layers).map(([k, ok]) => (
                  <span key={k} className={`layer-box ${ok ? "ok" : "no"}`}>
                    {ok ? "✓" : "✗"} {k}
                  </span>
                ))}
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                {Object.entries(step.checks).map(([name, status]) => (
                  <span key={name} className={`badge ${status.toLowerCase()}`}>
                    {name}: {status}
                  </span>
                ))}
              </div>
              {step.exit_warnings.length > 0 && (
                <div className="muted" style={{ marginTop: 8, color: "var(--critical)" }}>
                  Exit warnings: {step.exit_warnings.join(", ")}
                </div>
              )}
            </div>

            <div className="card">
              <h3>Position</h3>
              {step.position ? (
                <div>
                  <div>
                    Tranches: <strong>{step.position.lots}</strong> | Qty:{" "}
                    <strong>{step.position.qty}</strong>
                  </div>
                  <div>
                    Avg entry: <strong>{step.position.avg_entry.toFixed(2)}</strong> | Cost basis:{" "}
                    <strong>₹{step.position.deployed.toLocaleString()}</strong>
                  </div>
                  <div>
                    Ref stop: <strong style={{ color: "var(--critical)" }}>{step.position.stop.toFixed(2)}</strong>
                  </div>
                  <div>
                    Unrealised:{" "}
                    <strong
                      style={{
                        color: step.position.unrealized_pnl >= 0 ? "var(--good)" : "var(--critical)",
                      }}
                    >
                      {step.position.unrealized_pnl >= 0 ? "+" : ""}
                      ₹{step.position.unrealized_pnl.toFixed(2)} ({step.position.unrealized_pnl_pct.toFixed(2)}%)
                    </strong>
                  </div>
                </div>
              ) : (
                <p className="muted">Flat (no open position)</p>
              )}
            </div>

            <div className="card">
              <h3>{finished ? "Result" : "Running Totals"}</h3>
              <div>
                Total P&amp;L:{" "}
                <strong
                  style={{
                    color:
                      (finished ? data.summary.total_pnl : step.pnl) >= 0
                        ? "var(--good)"
                        : "var(--critical)",
                  }}
                >
                  ₹{(finished ? data.summary.total_pnl : step.pnl).toLocaleString()}
                </strong>
                {finished && ` (${data.summary.total_return_pct.toFixed(2)}% on ₹${data.summary.capital_base.toLocaleString()})`}
              </div>
              {finished && (
                <>
                  {data.summary.sizing === "investor" && (
                    <>
                      <div>
                        <strong>XIRR:</strong>{" "}
                        {data.summary.xirr_pct != null ? `${data.summary.xirr_pct.toFixed(2)}%` : "N/A"} |{" "}
                        <strong>Same-Cashflow B&amp;H:</strong>{" "}
                        {data.summary.matched_bh_xirr_pct != null
                          ? `${data.summary.matched_bh_xirr_pct.toFixed(2)}%`
                          : "N/A"}{" "}
                        (₹{data.summary.matched_bh_pnl.toLocaleString()})
                      </div>
                      <div className="muted">
                        Peak cash needed: ₹{data.summary.peak_net_invested.toLocaleString()} | Bought: ₹
                        {data.summary.total_bought.toLocaleString()} | Sold: ₹
                        {data.summary.total_sold.toLocaleString()}
                      </div>
                    </>
                  )}
                  <div>Buy &amp; Hold (period): {data.summary.buy_hold_return_pct.toFixed(2)}%</div>
                  <div>
                    Executions: {data.summary.trades} | Full exits: {data.summary.round_trips} | Win%:{" "}
                    {data.summary.win_rate.toFixed(1)}%
                  </div>
                  <div>
                    PF: {data.summary.profit_factor === null ? "∞" : data.summary.profit_factor.toFixed(2)} | Avg R:{" "}
                    {data.summary.avg_r.toFixed(2)} | Max DD: {data.summary.max_drawdown_pct.toFixed(2)}%
                  </div>
                </>
              )}
            </div>
          </div>

          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <h3 style={{ margin: 0 }}>Event Log (newest first)</h3>
              {ignoredCount > 0 && (
                <label className="muted" style={{ fontSize: 12, display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <input
                    type="checkbox"
                    checked={showIgnored}
                    onChange={(e) => setShowIgnored(e.target.checked)}
                  />
                  Show ignored ({ignoredCount})
                </label>
              )}
            </div>
            {events.length === 0 ? (
              <p className="muted" style={{ marginTop: 8 }}>No events yet.</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th style={{ width: 110 }}>Date</th>
                    <th style={{ width: 95 }}>Event</th>
                    <th>Details</th>
                  </tr>
                </thead>
                <tbody>
                  {events.map((ev, i) => (
                    <tr key={i}>
                      <td>{ev.time}</td>
                      <td>
                        <span
                          className={`badge ${
                            ev.action.type === "BUY"
                              ? "good"
                              : ev.action.type === "SELL"
                              ? "critical"
                              : ev.action.type === "TRIM" || ev.action.type === "SIGNAL"
                              ? "warning"
                              : "neutral"
                          }`}
                        >
                          {String(ev.action.type)}
                        </span>
                      </td>
                      <td className="muted">{JSON.stringify(ev.action)}</td>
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