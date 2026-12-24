import React from "react";
import { SignalData } from "../api";

interface Props {
  signal: SignalData;
}

export default function SignalCard({ signal }: Props) {
  const verdictClass = signal.signal.toLowerCase();
  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
        <div>
          <span className={`badge verdict-big ${verdictClass}`}>{signal.signal}</span>
          <span style={{ marginLeft: 12, fontWeight: 700, fontSize: 18 }}>
            {signal.symbol}
          </span>
          <span className="muted" style={{ marginLeft: 8 }}>
            as of {signal.as_of} ({signal.strategy.name})
          </span>
        </div>
      </div>

      <div style={{ display: "flex", gap: 18, marginTop: 12, flexWrap: "wrap" }}>
        <div>
          <span className="muted">Close </span>
          <strong>{signal.close.toFixed(2)}</strong>
        </div>
        <div>
          <span className="muted">Confidence </span>
          <strong>{signal.confidence}</strong>
        </div>
        <div>
          <span className="muted">Score </span>
          <strong>{(signal.confluence_score * 100).toFixed(0)}%</strong>
        </div>
        <div>
          <span className="muted">Bars </span>
          <strong>{signal.bars}</strong>
        </div>
      </div>

      <p style={{ margin: "10px 0 6px" }}>{signal.reason}</p>

      <div className="layer-row">
        {Object.entries(signal.layers).map(([k, ok]) => (
          <div key={k} className={`layer-box ${ok ? "ok" : "no"}`}>
            {ok ? "✓" : "✗"} {k}
          </div>
        ))}
      </div>

      {signal.notes.length > 0 && (
        <ul style={{ margin: "8px 0 0", paddingLeft: 18 }} className="muted">
          {signal.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
