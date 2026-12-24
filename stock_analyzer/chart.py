"""Matplotlib Agg chart renderer per §12."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .config import Config


def render_chart(
    ind: pd.DataFrame,
    sig: dict[str, Any],
    cfg: Config | None = None,
    path: Optional[Path | str] = None,
    bars: int = 120,
    dpi: int = 130,
) -> bytes:
    """Render a white-background candlestick + overlay + volume chart and return PNG bytes."""
    cfg = cfg or Config()
    view = ind.iloc[-bars:].copy()
    n = len(view)
    x = np.arange(n)

    fig, (ax_p, ax_v) = plt.subplots(
        2,
        1,
        figsize=(12, 7.2),
        gridspec_kw={"height_ratios": [3.4, 1.0], "hspace": 0.08},
        facecolor="white",
        sharex=True,
    )
    ax_p.set_facecolor("white")
    ax_v.set_facecolor("white")

    up_color = "#0ca30c"
    down_color = "#d03b3b"

    # Candlesticks
    for i in range(n):
        o = float(view["open"].iloc[i])
        h = float(view["high"].iloc[i])
        l = float(view["low"].iloc[i])
        c = float(view["close"].iloc[i])
        col = up_color if c >= o else down_color
        ax_p.plot([i, i], [l, h], color=col, linewidth=0.9, zorder=2)
        body_low = min(o, c)
        body_h = max(abs(c - o), 1e-4)
        ax_p.add_patch(
            Rectangle((i - 0.32, body_low), 0.64, body_h, facecolor=col, edgecolor=col, linewidth=0.6, zorder=3)
        )

    # Moving averages & overlays
    if "sma_short" in view.columns:
        ax_p.plot(x, view["sma_short"].to_numpy(), color="#1f77b4", linewidth=1.1, label=f"SMA{cfg.short_ma}")
    if "sma_mid" in view.columns:
        ax_p.plot(x, view["sma_mid"].to_numpy(), color="#ff7f0e", linewidth=1.1, label=f"SMA{cfg.mid_ma}")
    if "sma_long" in view.columns:
        ax_p.plot(x, view["sma_long"].to_numpy(), color="#d62728", linewidth=1.2, label=f"SMA{cfg.long_ma}")
    if "prior_high" in view.columns:
        ax_p.plot(x, view["prior_high"].to_numpy(), color="#0ca30c", linestyle=":", linewidth=1.0, label="Prior High")
    if "chandelier" in view.columns:
        ax_p.plot(x, view["chandelier"].to_numpy(), color="#6b7280", linestyle="--", linewidth=1.0, label="Chandelier")

    # Trade plan horizontal lines over the last third
    tp = sig.get("trade_plan")
    if tp:
        x_start = max(0, int(n * 2 / 3))
        x_end = n - 1
        if tp.get("entry") is not None:
            ax_p.hlines(tp["entry"], x_start, x_end, colors="#1f77b4", linestyles="-", linewidth=1.1, label=f"Entry {tp['entry']:.2f}")
        if tp.get("stop") is not None:
            ax_p.hlines(tp["stop"], x_start, x_end, colors="#d03b3b", linestyles="--", linewidth=1.1, label=f"Stop {tp['stop']:.2f}")
        if tp.get("target") is not None:
            ax_p.hlines(tp["target"], x_start, x_end, colors="#0ca30c", linestyles="-.", linewidth=1.1, label=f"Target {tp['target']:.2f}")

    # Monospace status box (+/-/? per check)
    status_lines = [f"{sig.get('symbol', '')}  {sig.get('signal', '')} ({sig.get('confidence', '')} {sig.get('confluence_score', 0):.2f})"]
    for ch in sig.get("checks", []):
        mark = "+" if ch["status"] == "PASS" else ("-" if ch["status"] == "FAIL" else "?")
        status_lines.append(f"[{mark}] {ch['name']}")
    ax_p.text(
        0.012,
        0.97,
        "\n".join(status_lines),
        transform=ax_p.transAxes,
        va="top",
        ha="left",
        fontsize=7.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.9},
        zorder=6,
    )

    ax_p.set_title(
        f"{sig.get('symbol', '')} — {sig.get('strategy', {}).get('name', '')} ({sig.get('as_of', '')})",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax_p.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.85)
    ax_p.grid(True, linestyle=":", alpha=0.35)
    ax_p.set_ylabel("Price")

    # Volume pane
    bar_colors = [
        up_color if float(view["close"].iloc[i]) >= float(view["open"].iloc[i]) else down_color
        for i in range(n)
    ]
    ax_v.bar(x, view["volume"].to_numpy(), color=bar_colors, alpha=0.55, width=0.7)
    if "vol_sma" in view.columns:
        ax_v.plot(x, view["vol_sma"].to_numpy(), color="#374151", linewidth=1.0, label="Vol SMA")
    ax_v.grid(True, linestyle=":", alpha=0.35)
    ax_v.set_ylabel("Volume")

    # Date ticks every n/8 bars
    step = max(1, n // 8)
    ticks = list(range(0, n, step))
    if ticks and ticks[-1] != n - 1:
        ticks.append(n - 1)
    labels = [
        view.index[t].strftime("%Y-%m-%d") if isinstance(view.index[t], pd.Timestamp) else str(view.index[t])[:10]
        for t in ticks
    ]
    ax_v.set_xticks(ticks)
    ax_v.set_xticklabels(labels, fontsize=8, rotation=0)

    fig.subplots_adjust(left=0.07, right=0.97, top=0.93, bottom=0.08, hspace=0.08)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    png_bytes = buf.getvalue()

    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(png_bytes)

    return png_bytes
