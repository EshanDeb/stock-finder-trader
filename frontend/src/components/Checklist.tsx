import React from "react";
import { CheckItem } from "../api";

interface Props {
  checks: CheckItem[];
}

const STANDARD_ORDER = ["regime", "trigger", "confirmation", "context", "risk"];

export default function Checklist({ checks }: Props) {
  const groups = Array.from(
    new Set([
      ...STANDARD_ORDER.filter((g) => checks.some((c) => c.group === g)),
      ...checks.map((c) => c.group),
    ])
  );

  return (
    <div className="card">
      <h3>Checklist</h3>
      {groups.map((grp) => {
        const items = checks.filter((c) => c.group === grp);
        return (
          <div key={grp} style={{ marginBottom: 12 }}>
            <div
              style={{
                fontWeight: 700,
                fontSize: 12,
                textTransform: "uppercase",
                color: "var(--muted)",
                marginBottom: 4,
              }}
            >
              {grp}
            </div>
            <table>
              <thead>
                <tr>
                  <th style={{ width: 190 }}>Check</th>
                  <th style={{ width: 80 }}>Status</th>
                  <th>Detail</th>
                </tr>
              </thead>
              <tbody>
                {items.map((c) => (
                  <tr key={c.name}>
                    <td>{c.name}</td>
                    <td>
                      <span className={`badge ${c.status.toLowerCase()}`}>{c.status}</span>
                    </td>
                    <td>{c.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      })}
    </div>
  );
}
