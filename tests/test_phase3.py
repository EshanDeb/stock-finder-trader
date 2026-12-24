"""Phase 3 tests: chart rendering."""

from __future__ import annotations

from stock_analyzer.chart import render_chart
from stock_analyzer.config import Config
from stock_analyzer.indicators import add_indicators
from stock_analyzer.signals import evaluate
from tests.fixtures import uptrend_breakout


def test_chart_png_magic_bytes():
    cfg = Config()
    ind = add_indicators(uptrend_breakout(), cfg)
    sig = evaluate(ind, cfg, symbol="TEST.NS")
    png = render_chart(ind, sig, cfg)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 5000
