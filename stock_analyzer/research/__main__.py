"""Research toolkit CLI: python -m stock_analyzer.research build|features|losses|rule|log."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .analysis import feature_summary, loss_taxonomy, read_research_log, test_rule
from .dataset import RESEARCH_DIR, build_dataset, load_dataset
from .report import render_features_html, render_losses_html


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m stock_analyzer.research")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build research dataset from universe")
    p_build.add_argument("--universe", type=str, default="universe.txt")
    p_build.add_argument("--symbols", nargs="*", default=None)
    p_build.add_argument("--years", type=float, default=5.0)
    p_build.add_argument("--horizon", type=int, default=60)
    p_build.add_argument("--target-pct", type=float, default=0.15)
    p_build.add_argument("--max-dd-pct", type=float, default=0.07)
    p_build.add_argument("--time-cutoff", type=str, default=None)

    p_feat = sub.add_parser("features", help="Rank features and generate HTML report")
    p_feat.add_argument("--split", choices=["stock", "time"], default="stock")
    p_feat.add_argument("--html", type=str, default=str(RESEARCH_DIR / "features.html"))

    p_loss = sub.add_parser("losses", help="Run loss taxonomy on a backtests trades CSV")
    p_loss.add_argument("trades_csv", type=str)
    p_loss.add_argument("--html", type=str, default=str(RESEARCH_DIR / "losses.html"))

    p_rule = sub.add_parser("rule", help="Test a pandas query rule on train and test splits")
    p_rule.add_argument("expr", type=str)
    p_rule.add_argument("--why", type=str, default="")
    p_rule.add_argument("--split", choices=["stock", "time"], default="stock")
    p_rule.add_argument("--log", action="store_true")

    sub.add_parser("log", help="Display recorded research log entries")

    args = parser.parse_args(argv)

    if args.cmd == "build":
        ds, meta = build_dataset(
            symbols=args.symbols,
            universe_path=Path(args.universe) if args.universe else None,
            years=args.years,
            horizon=args.horizon,
            target_pct=args.target_pct,
            max_dd_pct=args.max_dd_pct,
            time_cutoff=args.time_cutoff,
        )
        print(f"Built dataset: {meta['rows']} rows across {meta['stocks']} stocks (base rate {meta['base_rate']:.2%})")
        return 0

    if args.cmd == "features":
        ds, meta = load_dataset()
        summary = feature_summary(ds, split=args.split, bucket_edges=meta.get("bucket_edges"))
        for r in summary[:15]:
            print(f"{r['feature']:<22} test_spread={r['test_spread']:.3f}  train_spread={r['train_spread']:.3f}  stable={r['stable_count']}")
        render_features_html(ds, split=args.split, bucket_edges=meta.get("bucket_edges"), out_path=Path(args.html))
        print(f"Saved HTML report to {args.html}")
        return 0

    if args.cmd == "losses":
        ds, _ = load_dataset()
        trades = pd.read_csv(args.trades_csv)
        tax = loss_taxonomy(trades, ds)
        for c in tax["categories"]:
            print(f"{c['category']:<18} count={c['count']:<4} pnl={c['total_pnl']:>10,.2f}  avg_bars={c['avg_bars']:.1f}")
        render_losses_html(trades, ds, out_path=Path(args.html))
        print(f"Saved HTML report to {args.html}")
        return 0

    if args.cmd == "rule":
        ds, _ = load_dataset()
        res = test_rule(ds, args.expr, why=args.why, split=args.split, log=args.log)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "log":
        entries = read_research_log()
        for e in entries:
            print(
                f"{e.get('expr', ''):<45} | {e.get('why', ''):<30} | "
                f"train={e.get('train', {}).get('lift')} test={e.get('test', {}).get('lift')} | {e.get('verdict')}"
            )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
