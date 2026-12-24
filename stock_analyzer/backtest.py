"""Backtesting harness using backtesting.py 0.6 per §9."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import Config
from .data import ROOT_DIR, attach_benchmark, fetch_ohlcv, normalize_symbol
from .indicators import mask_unconfirmed_pivots
from .strategies import DEFAULT_STRATEGY, PositionView, Strategy, get_strategy, list_strategies

BACKTESTS_DIR = ROOT_DIR / "backtests"


def _to_bt_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["open", "high", "low", "close", "volume"]].copy()
    out.columns = ["Open", "High", "Low", "Close", "Volume"]
    return out


def run_backtest_symbol(
    df: pd.DataFrame,
    symbol: str,
    cfg: Config | None = None,
    strategy: Strategy | None = None,
    cash: float = 1_000_000.0,
    commission: float = 0.0012,
    risk_pct: float = 0.02,
    plot_path: Optional[Path] = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run a causal single-symbol backtest with backtesting.py."""
    from backtesting import Backtest, Strategy as BTStrategy

    cfg = cfg or Config()
    strat = strategy or get_strategy(DEFAULT_STRATEGY, cfg)
    ind = strat.indicators(df)
    bt_df = _to_bt_ohlcv(ind)

    start_bar = cfg.long_ma + 20
    plan_log: dict[int, dict[str, Any]] = {}
    exit_log: dict[int, str] = {}

    class _Adapter(BTStrategy):
        def init(self) -> None:
            # Register visual overlays for bokeh plotting
            self.sma20 = self.I(lambda: ind["sma_short"].to_numpy(), name="SMA20", overlay=True)
            self.sma50 = self.I(lambda: ind["sma_mid"].to_numpy(), name="SMA50", overlay=True)
            self.sma200 = self.I(lambda: ind["sma_long"].to_numpy(), name="SMA200", overlay=True)
            self.chandelier = self.I(lambda: ind["chandelier"].to_numpy(), name="Chandelier", overlay=True)
            self.prior_high = self.I(lambda: ind["prior_high"].to_numpy(), name="PriorHigh", overlay=True)
            self.rsi = self.I(lambda: ind["rsi"].to_numpy(), name="RSI", overlay=False)
            self.macd_hist = self.I(lambda: ind["macd_hist"].to_numpy(), name="MACDHist", overlay=False)

        def next(self) -> None:
            i = len(self.data) - 1
            if i < start_bar:
                return

            sub = mask_unconfirmed_pivots(ind.iloc[: i + 1], cfg.pivot_width)
            sig = strat.evaluate(sub, symbol=symbol)

            if self.position and self.trades:
                trade = self.trades[-1]
                pos_view = PositionView(
                    avg_entry=float(trade.entry_price),
                    stop=float(trade.sl) if trade.sl is not None else 0.0,
                    entry_idx=int(trade.entry_bar),
                    bars_held=int(i - trade.entry_bar),
                    lots=1,
                )
                new_stop, exit_reason = strat.manage(sub, pos_view, sig)
                close_p = float(self.data.Close[-1])
                if new_stop is not None and (trade.sl is None or new_stop > trade.sl) and new_stop < close_p:
                    trade.sl = float(new_stop)
                if exit_reason is not None:
                    exit_log[i + 1] = exit_reason
                    self.position.close()
                    return

            if not self.position and sig["signal"] == "BUY" and sig.get("trade_plan"):
                tp_dict = sig["trade_plan"]
                entry = float(tp_dict["entry"])
                stop = float(tp_dict["stop"])
                risk_per_share = entry - stop
                if risk_per_share <= 0:
                    return
                close_p = float(self.data.Close[-1])
                raw_size = int((self.equity * risk_pct) / risk_per_share)
                cap_size = int((self.equity * 0.95) / close_p)
                size = min(raw_size, cap_size)
                if size < 1:
                    return
                passed_trigs = ",".join(
                    c["name"] for c in sig.get("checks", []) if c["group"] == "trigger" and c["status"] == "PASS"
                )
                plan_log[i + 1] = {
                    "plan_entry": entry,
                    "stop": stop,
                    "target": float(tp_dict["target"]),
                    "triggers": passed_trigs or strat.key,
                    "confidence": sig["confidence"],
                    "score": float(sig["confluence_score"]),
                }
                tp_price = float(tp_dict["target"]) if cfg.use_target else None
                self.buy(size=size, sl=stop, tp=tp_price, tag=passed_trigs or strat.key)

    bt = Backtest(
        bt_df,
        _Adapter,
        cash=cash,
        commission=commission,
        exclusive_orders=True,
        finalize_trades=True,
    )
    stats = bt.run()

    if plot_path is not None:
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        bt.plot(filename=str(plot_path), open_browser=False)

    trades_df: pd.DataFrame = stats["_trades"].copy()
    enriched_rows: list[dict[str, Any]] = []
    for _, tr in trades_df.iterrows():
        eb = int(tr["EntryBar"])
        xb = int(tr["ExitBar"])
        ep = float(tr["EntryPrice"])
        xp = float(tr["ExitPrice"])
        p_info = plan_log.get(eb) or plan_log.get(eb - 1) or {}
        stop_v = float(p_info.get("stop", np.nan))
        target_v = float(p_info.get("target", np.nan))
        plan_entry = float(p_info.get("plan_entry", ep))
        risk_ps = plan_entry - stop_v if np.isfinite(stop_v) and plan_entry > stop_v else np.nan
        r_mult = (xp - ep) / risk_ps if np.isfinite(risk_ps) and risk_ps > 0 else np.nan

        if xb in exit_log:
            ex_reason = exit_log[xb]
        elif xb - 1 in exit_log:
            ex_reason = exit_log[xb - 1]
        elif cfg.use_target and np.isfinite(target_v) and xp >= target_v * 0.999:
            ex_reason = "target"
        elif np.isfinite(stop_v) and xp <= stop_v * 1.001:
            ex_reason = "initial_stop"
        else:
            ex_reason = "trailing_stop"

        enriched_rows.append(
            {
                "symbol": symbol,
                "strategy": strat.key,
                "Size": int(tr["Size"]),
                "EntryBar": eb,
                "ExitBar": xb,
                "EntryPrice": round(ep, 4),
                "ExitPrice": round(xp, 4),
                "EntryTime": str(tr["EntryTime"]),
                "ExitTime": str(tr["ExitTime"]),
                "PnL": round(float(tr["PnL"]), 2),
                "ReturnPct": round(float(tr["ReturnPct"]) * 100.0, 4),
                "BarsHeld": int(xb - eb),
                "Tag": str(tr.get("Tag", "")),
                "stop": round(stop_v, 4) if np.isfinite(stop_v) else None,
                "target": round(target_v, 4) if np.isfinite(target_v) else None,
                "triggers": p_info.get("triggers", ""),
                "confidence": p_info.get("confidence", ""),
                "score": p_info.get("score", None),
                "r_multiple": round(float(r_mult), 4) if np.isfinite(r_mult) else None,
                "exit_reason": ex_reason,
            }
        )

    out_trades = pd.DataFrame(enriched_rows)
    n_trades = len(out_trades)
    wins = int((out_trades["PnL"] > 0).sum()) if n_trades else 0
    gross_win = float(out_trades.loc[out_trades["PnL"] > 0, "PnL"].sum()) if n_trades else 0.0
    gross_loss = float(-out_trades.loc[out_trades["PnL"] <= 0, "PnL"].sum()) if n_trades else 0.0
    pf = round(gross_win / gross_loss, 4) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    summary = {
        "symbol": symbol,
        "strategy": strat.key,
        "trades": n_trades,
        "win_rate": round((wins / n_trades) * 100.0, 2) if n_trades else 0.0,
        "profit_factor": pf,
        "return_pct": round(float(stats.get("Return [%]", 0.0)), 2),
        "buy_hold_pct": round(float(stats.get("Buy & Hold Return [%]", 0.0)), 2),
        "max_dd_pct": round(float(stats.get("Max. Drawdown [%]", 0.0)), 2),
        "avg_trade_bars": round(float(out_trades["BarsHeld"].mean()), 2) if n_trades else 0.0,
        "exposure_pct": round(float(stats.get("Exposure Time [%]", 0.0)), 2),
    }
    return summary, out_trades


def pooled_breakdowns(trades: pd.DataFrame) -> dict[str, Any]:
    """Compute pooled stats and breakdowns by trigger, exit_reason, exit_year, confidence."""
    if trades.empty:
        return {"total_trades": 0}
    df = trades.copy()
    df["exit_year"] = pd.to_datetime(df["ExitTime"]).dt.year.astype(str)

    def _agg(group_col: str) -> list[dict[str, Any]]:
        rows = []
        for k, g in df.groupby(group_col, observed=True):
            n = len(g)
            w = float((g["PnL"] > 0).mean() * 100.0)
            gw = float(g.loc[g["PnL"] > 0, "PnL"].sum())
            gl = float(-g.loc[g["PnL"] <= 0, "PnL"].sum())
            pf = round(gw / gl, 3) if gl > 0 else (float("inf") if gw > 0 else 0.0)
            avg_r = round(float(g["r_multiple"].dropna().mean()), 3) if g["r_multiple"].notna().any() else None
            rows.append(
                {
                    group_col: str(k),
                    "trades": n,
                    "win_rate": round(w, 2),
                    "profit_factor": pf,
                    "avg_r": avg_r,
                    "pnl": round(float(g["PnL"].sum()), 2),
                }
            )
        return rows

    return {
        "total_trades": int(len(df)),
        "win_rate": round(float((df["PnL"] > 0).mean() * 100.0), 2),
        "avg_r": round(float(df["r_multiple"].dropna().mean()), 3) if df["r_multiple"].notna().any() else None,
        "by_trigger": _agg("triggers"),
        "by_exit_reason": _agg("exit_reason"),
        "by_exit_year": _agg("exit_year"),
        "by_confidence": _agg("confidence"),
    }


def _load_universe(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest NSE symbols with stock-analyzer.")
    parser.add_argument("symbols", nargs="*", help="NSE tickers")
    parser.add_argument("--universe", type=str, default=None, help="Path to universe file (e.g. universe.txt)")
    parser.add_argument("--years", type=float, default=5.0)
    parser.add_argument("--strategy", type=str, default=DEFAULT_STRATEGY)
    parser.add_argument("--list-strategies", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--label", type=str, default="")
    # Config overrides
    parser.add_argument("--long-ma", type=int, default=None)
    parser.add_argument("--volume-mult", type=float, default=None)
    parser.add_argument("--atr-stop-mult", type=float, default=None)
    parser.add_argument("--max-stop-atr", type=float, default=None)
    parser.add_argument("--time-stop-bars", type=int, default=None)
    parser.add_argument("--triggers", type=str, default=None, help="Comma-separated triggers")
    parser.add_argument("--market-filter", dest="market_filter", action="store_true", default=None)
    parser.add_argument("--no-market-filter", dest="market_filter", action="store_false")
    parser.add_argument("--rs-gate", action="store_true", default=None)
    parser.add_argument("--rs-lookback", type=int, default=None)
    parser.add_argument("--trend-exits", action="store_true", default=None)
    parser.add_argument("--exit-below-mid-ma", action="store_true", default=None)
    parser.add_argument("--chandelier-mult", type=float, default=None)

    args = parser.parse_args(argv)
    if args.list_strategies:
        for s in list_strategies():
            print(f"{s['key']:<18} {s['name']} - {s['description']}")
        return 0

    syms = list(args.symbols)
    if args.universe:
        syms.extend(_load_universe(Path(args.universe)))
    if not syms:
        parser.error("Provide at least one symbol or --universe")

    overrides: dict[str, Any] = {}
    if args.long_ma is not None:
        overrides["long_ma"] = args.long_ma
    if args.volume_mult is not None:
        overrides["volume_mult"] = args.volume_mult
    if args.atr_stop_mult is not None:
        overrides["atr_stop_mult"] = args.atr_stop_mult
    if args.max_stop_atr is not None:
        overrides["max_stop_atr"] = args.max_stop_atr
    if args.time_stop_bars is not None:
        overrides["time_stop_bars"] = args.time_stop_bars
    if args.triggers is not None:
        overrides["enabled_triggers"] = tuple(t.strip() for t in args.triggers.split(",") if t.strip())
    if args.market_filter is not None:
        overrides["market_filter"] = args.market_filter
    if args.rs_gate is not None:
        overrides["rs_as_gate"] = args.rs_gate
    if args.rs_lookback is not None:
        overrides["rs_lookback"] = args.rs_lookback
    if args.trend_exits is not None:
        overrides["use_target"] = not args.trend_exits
    if args.exit_below_mid_ma is not None:
        overrides["exit_below_mid_ma"] = args.exit_below_mid_ma
    if args.chandelier_mult is not None:
        overrides["chandelier_mult"] = args.chandelier_mult

    cfg = replace(Config(), **overrides)
    strat = get_strategy(args.strategy, cfg)

    bench_df = fetch_ohlcv(cfg.benchmark, years=args.years)

    summaries: list[dict[str, Any]] = []
    all_trades: list[pd.DataFrame] = []
    BACKTESTS_DIR.mkdir(parents=True, exist_ok=True)

    for raw_sym in syms:
        sym = normalize_symbol(raw_sym)
        df = fetch_ohlcv(sym, years=args.years)
        df = attach_benchmark(df, cfg.benchmark, years=args.years, bench_df=bench_df)
        plot_p = BACKTESTS_DIR / f"{sym.replace('.', '_')}_{strat.key}.html" if args.plot else None
        s_row, t_df = run_backtest_symbol(df, sym, cfg=cfg, strategy=strat, plot_path=plot_p)
        summaries.append(s_row)
        if not t_df.empty:
            all_trades.append(t_df)

    suffix = f"_{args.label}" if args.label else ""
    summary_df = pd.DataFrame(summaries)
    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    summary_df.to_csv(BACKTESTS_DIR / f"summary{suffix}.csv", index=False)
    trades_df.to_csv(BACKTESTS_DIR / f"trades{suffix}.csv", index=False)

    print(summary_df.to_string(index=False))
    if not trades_df.empty:
        bd = pooled_breakdowns(trades_df)
        print(f"\nPooled trades: {bd['total_trades']} | Win%: {bd['win_rate']}% | Avg R: {bd['avg_r']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
