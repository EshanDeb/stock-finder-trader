import React from "react";
import { SignalData } from "../api";

interface Props {
  signal: SignalData;
}

export default function TradePlan({ signal }: Props) {
  const tp = signal.trade_plan;
  return (
    <div className="card">
      <h3>{tp ? "Trade Plan" : "Exit Conditions"}</h3>
      {tp ? (
        <div>
          <div className="tiles">
            <div className="tile">
              <div className="tile-label">Entry</div>
              <div className="tile-val">{tp.entry.toFixed(2)}</div>
              <div className="muted">Trigger: {tp.buy_stop_trigger.toFixed(2)}</div>
            </div>
            <div className="tile">
              <div className="tile-label">Stop ({tp.stop_basis})</div>
              <div className="tile-val" style={{ color: "var(--critical)" }}>
                {tp.stop.toFixed(2)}
              </div>
              <div className="muted">Risk: {tp.risk_pct.toFixed(2)}%</div>
            </div>
            <div className="tile">
              <div className="tile-label">Target ({tp.target_basis})</div>
              <div className="tile-val" style={{ color: "var(--good)" }}>
                {tp.target.toFixed(2)}
              </div>
              <div className="muted">R:R {tp.reward_risk.toFixed(2)}</div>
            </div>
            <div className="tile">
              <div className="tile-label">Est. Horizon</div>
              <div className="tile-val">{tp.expected_bars} bars</div>
              <div className="muted">Model: {tp.exit_model}</div>
            </div>
          </div>
          {tp.breakout_level !== null && (
            <div className="muted">Breakout level: {tp.breakout_level.toFixed(2)}</div>
          )}
          {tp.exit_rule ? (
            <div style={{ marginTop: 6 }}>
              <strong>Exit rule:</strong> {tp.exit_rule}
            </div>
          ) : (
            <>
              <div className="muted" style={{ marginTop: 6 }}>
                <strong>Trailing:</strong> {tp.trailing_stop}
              </div>
              <div className="muted">
                <strong>Time stop:</strong> {tp.time_stop}
              </div>
            </>
          )}
        </div>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Condition</th>
              <th>Status</th>
              <th>Detail</th>
            </tr>
          </thead>
          <tbody>
            {signal.exit_signals.map((e) => (
              <tr key={e.name}>
                <td>{e.name}</td>
                <td>
                  <span className={`badge ${e.active ? "critical" : "neutral"}`}>
                    {e.active ? "ACTIVE" : "OK"}
                  </span>
                </td>
                <td className="muted">{e.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
