"""Command-line entry point for single-stock technical analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .data import attach_benchmark, fetch_ohlcv, normalize_symbol
from .signals import format_report
from .strategies import DEFAULT_STRATEGY, get_strategy, list_strategies


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse an NSE stock with technical analysis.")
    parser.add_argument("symbol", nargs="?", help="NSE ticker (e.g. RELIANCE or RELIANCE.NS)")
    parser.add_argument("--years", type=float, default=2.0, help="Years of history to fetch (default 2)")
    parser.add_argument("--long-ma", type=int, default=200, help="Long SMA period (default 200)")
    parser.add_argument("--strategy", default=DEFAULT_STRATEGY, help="Strategy key")
    parser.add_argument("--list-strategies", action="store_true", help="List available strategies and exit")
    parser.add_argument("--refresh", action="store_true", help="Bypass Parquet cache")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print raw JSON output")
    parser.add_argument("--chart", type=str, default=None, help="Optional path to save chart PNG")
    args = parser.parse_args(argv)

    if args.list_strategies:
        for s in list_strategies():
            mark = " (default)" if s["default"] else ""
            print(f"{s['key']:<18} {s['name']}{mark} - {s['description']}")
        return 0

    if not args.symbol:
        parser.error("symbol is required unless --list-strategies is set")

    cfg = Config(long_ma=args.long_ma)
    strat = get_strategy(args.strategy, cfg)
    sym = normalize_symbol(args.symbol)

    df = fetch_ohlcv(sym, years=args.years, refresh=args.refresh)
    df = attach_benchmark(df, cfg.benchmark, years=args.years, refresh=args.refresh)
    ind = strat.indicators(df)
    sig = strat.evaluate(ind, sym)

    if args.chart:
        from .chart import render_chart

        render_chart(ind, sig, cfg, path=Path(args.chart))

    if args.as_json:
        print(json.dumps(sig, indent=2))
    else:
        print(format_report(sig))

    return 0


if __name__ == "__main__":
    sys.exit(main())
