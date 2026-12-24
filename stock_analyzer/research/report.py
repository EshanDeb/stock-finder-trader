"""Self-contained HTML report generators for features and loss taxonomy per §16."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .analysis import conditional_rates, feature_summary, loss_taxonomy


def render_features_html(
    ds: pd.DataFrame,
    split: str = "stock",
    bucket_edges: Optional[dict[str, list[float]]] = None,
    out_path: Optional[Path] = None,
) -> str:
    summary = feature_summary(ds, split=split, bucket_edges=bucket_edges)

    rank_rows = []
    for r in summary:
        badge = f"<span class='badge good'>{r['stable_count']} stable</span>" if r["stable_count"] > 0 else "<span class='badge'>0</span>"
        rank_rows.append(
            f"<tr><td><b>{html.escape(r['feature'])}</b></td>"
            f"<td>{html.escape(r['description'])}</td>"
            f"<td>{r['train_spread']:.3f}</td>"
            f"<td><b>{r['test_spread']:.3f}</b></td>"
            f"<td>{badge}</td></tr>"
        )

    detail_sections = []
    for r in summary:
        cr = conditional_rates(ds, r["feature"], split=split, bucket_edges=bucket_edges)
        b_rows = []
        for b in cr["buckets"]:
            tl = b["train"]["lift"]
            el = b["test"]["lift"]
            tw = min(100, int((tl or 0) * 50))
            ew = min(100, int((el or 0) * 50))
            st = "<span class='badge good'>STABLE</span>" if b["stable"] else ""
            b_rows.append(
                f"<tr><td>{html.escape(b['bucket'])}</td>"
                f"<td>{b['train']['n']}</td><td>{'' if tl is None else f'{tl:.2f}x'} "
                f"<div class='bar train' style='width:{tw}px'></div></td>"
                f"<td>{b['test']['n']}</td><td>{'' if el is None else f'{el:.2f}x'} "
                f"<div class='bar test' style='width:{ew}px'></div></td>"
                f"<td>{st}</td></tr>"
            )
        detail_sections.append(
            f"<h3>{html.escape(r['feature'])}</h3><p class='muted'>{html.escape(r['description'])}</p>"
            f"<table><thead><tr><th>Bucket</th><th>Train n</th><th>Train Lift</th><th>Test n</th><th>Test Lift</th><th>Stable</th></tr></thead>"
            f"<tbody>{''.join(b_rows)}</tbody></table>"
        )

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Research Features ({html.escape(split)} split)</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1040px;margin:24px auto;padding:0 16px;color:#1f2937;background:#fcfcfb}}
table{{width:100%;border-collapse:collapse;margin:12px 0 24px;font-size:13px}}
th,td{{border-bottom:1px solid #e5e7eb;padding:6px 8px;text-align:left}}
th{{background:#f3f4f6}}
.bar{{display:inline-block;height:8px;border-radius:3px;vertical-align:middle;margin-left:6px}}
.bar.train{{background:#2a78d6}} .bar.test{{background:#eb6834}}
.badge{{padding:2px 6px;border-radius:4px;font-size:11px;background:#e5e7eb}}
.badge.good{{background:#dcfce7;color:#166534}}
.muted{{color:#6b7280;font-size:13px;margin:2px 0 8px}}
</style></head><body>
<h1>Feature Ranking ({html.escape(split)} split)</h1>
<table><thead><tr><th>Feature</th><th>Description</th><th>Train Spread</th><th>Test Spread</th><th>Stable</th></tr></thead>
<tbody>{''.join(rank_rows)}</tbody></table>
<h2>Per-Feature Bucket Breakdowns</h2>
{''.join(detail_sections)}
</body></html>"""

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc, encoding="utf-8")
    return doc


def render_losses_html(
    trades: pd.DataFrame,
    ds: pd.DataFrame,
    out_path: Optional[Path] = None,
) -> str:
    tax = loss_taxonomy(trades, ds)
    cat_rows = [
        f"<tr><td><b>{html.escape(c['category'])}</b></td><td>{html.escape(c['meaning'])}</td>"
        f"<td>{c['count']}</td><td>{c['total_pnl']:,.2f}</td><td>{c['avg_bars']:.1f}</td></tr>"
        for c in tax["categories"]
    ]
    tr_rows = [
        f"<tr><td>{html.escape(t['symbol'])}</td><td>{html.escape(t['entry_time'])}</td><td>{html.escape(t['exit_time'])}</td>"
        f"<td>{t['bars_held']}</td><td>{t['pnl']:,.2f}</td><td>{html.escape(t['category'])}</td></tr>"
        for t in tax["trades"]
    ]
    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Loss Taxonomy Report</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1040px;margin:24px auto;padding:0 16px;color:#1f2937;background:#fcfcfb}}
table{{width:100%;border-collapse:collapse;margin:12px 0 24px;font-size:13px}}
th,td{{border-bottom:1px solid #e5e7eb;padding:6px 8px;text-align:left}}
th{{background:#f3f4f6}}
</style></head><body>
<h1>Loss Taxonomy ({tax['total_trades']} trades)</h1>
<table><thead><tr><th>Category</th><th>Meaning</th><th>Count</th><th>Total PnL</th><th>Avg Bars</th></tr></thead>
<tbody>{''.join(cat_rows)}</tbody></table>
<h2>Trades (Worst First)</h2>
<table><thead><tr><th>Symbol</th><th>Entry</th><th>Exit</th><th>Bars</th><th>PnL</th><th>Category</th></tr></thead>
<tbody>{''.join(tr_rows)}</tbody></table>
</body></html>"""

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc, encoding="utf-8")
    return doc
