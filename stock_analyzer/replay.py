"""Bar-by-bar causal replay simulator per §10, plus open-cashflow 'investor' tranche mode."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Optional

import numpy as np
import pandas as pd

from .checks import _clean_scalar, _isfinite
from .config import Config
from .indicators import mask_unconfirmed_pivots
from .strategies import DEFAULT_STRATEGY, PositionView, Strategy, get_strategy

VALID_SIZINGS = ("lots", "all_in", "risk", "investor")


@dataclass
class _Lot:
    lot_num: int
    entry_idx: int
    entry_time: str
    entry_price: float
    qty: int
    initial_stop: float
    cost: float


def start_index_for(ind: pd.DataFrame, iso_date: str) -> int:
    """Return the first bar index >= iso_date via searchsorted."""
    ts = pd.Timestamp(iso_date)
    idx = pd.DatetimeIndex(ind.index)
    return int(idx.searchsorted(ts))


def _fmt_time(ts: Any) -> str:
    if isinstance(ts, pd.Timestamp):
        return ts.date().isoformat()
    return str(ts)[:10]


def compute_xirr(cashflows: list[tuple[str, float]]) -> Optional[float]:
    """Compute annualized XIRR (%) from (ISO-date, amount) pairs. Negative = outflow, positive = inflow."""
    if len(cashflows) < 2:
        return None
    has_neg = any(a < 0 for _, a in cashflows)
    has_pos = any(a > 0 for _, a in cashflows)
    if not (has_neg and has_pos):
        return None

    dates = [date.fromisoformat(d[:10]) for d, _ in cashflows]
    d0 = min(dates)
    years = [(d - d0).days / 365.25 for d in dates]
    if max(years) < 1.0 / 365.25:
        return None
    amounts = [float(a) for _, a in cashflows]

    def npv(rate: float) -> float:
        return sum(a / ((1.0 + rate) ** t) for a, t in zip(amounts, years))

    # Bracketed bisection on [-0.99, 100.0] for guaranteed numerical stability
    lo, hi = -0.99, 100.0
    f_lo, f_hi = npv(lo), npv(hi)
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        return None
    if f_lo == 0.0:
        return round(lo * 100.0, 2)
    if f_hi == 0.0:
        return round(hi * 100.0, 2)
    if f_lo * f_hi > 0:
        return None

    for _ in range(100):
        mid = (lo + hi) / 2.0
        f_mid = npv(mid)
        if abs(f_mid) < 1e-6 or (hi - lo) < 1e-7:
            return round(mid * 100.0, 2)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return round(((lo + hi) / 2.0) * 100.0, 2)


def simulate(
    ind: pd.DataFrame,
    cfg: Config | None = None,
    symbol: str = "",
    start_idx: int = 0,
    cash: float = 100_000.0,
    sizing: str = "lots",
    risk_pct: float = 0.02,
    commission: float = 0.0012,
    max_equity_frac: float = 0.95,
    max_lots: int = 3,
    add_cooldown_bars: int = 10,
    context_bars: int = 60,
    strategy: Strategy | None = None,
    trim_amount: float = 50_000.0,
    sell_fraction: float = 1.0,
    strict_strategy_exit: bool = False,
) -> dict[str, Any]:
    """Run a strictly causal bar-by-bar replay starting at `start_idx`."""
    if sizing not in VALID_SIZINGS:
        raise ValueError(f"Invalid sizing '{sizing}'. Must be one of {VALID_SIZINGS}.")
    if cash <= 0:
        raise ValueError("cash must be > 0")
    if trim_amount < 0:
        raise ValueError("trim_amount must be >= 0")
    if not (0.0 < sell_fraction <= 1.0):
        raise ValueError("sell_fraction must be in (0, 1]")
    if start_idx < 0 or start_idx >= len(ind):
        raise ValueError(f"start_idx {start_idx} out of range for {len(ind)} bars")

    cfg = cfg or Config()
    strat = strategy or get_strategy(DEFAULT_STRATEGY, cfg)

    work = (
        strat.indicators(ind)
        if any(col not in ind.columns for col in ("sma_short", "sma_mid", "sma_long", "atr", "chandelier"))
        else ind.copy()
    )
    if strat.key == "turtle" and "dc_entry_high" not in work.columns:
        work = strat.indicators(work)
    elif strat.key == "connors_rsi2" and "rsi2" not in work.columns:
        work = strat.indicators(work)
    elif strat.key == "weekly_fractals" and "w_frac_low" not in work.columns:
        work = strat.indicators(work)

    # State
    free_cash = float(cash) if sizing not in ("lots", "investor") else 0.0
    lot_budget = float(cash)
    realized_pnl = 0.0
    deployed_peak = 0.0
    total_bought = 0.0
    total_sold = 0.0
    net_invested = 0.0
    peak_net_invested = 0.0
    last_buy_idx = -10_000
    last_trim_idx = -10_000
    prev_exit_active = False

    cashflows: list[tuple[str, float]] = []
    bh_cashflows: list[tuple[str, float]] = []
    bh_shares = 0.0

    lots: list[_Lot] = []
    pos_stop: float = 0.0
    pos_initial_stop: float = 0.0
    pending: Optional[dict[str, Any]] = None

    trades: list[dict[str, Any]] = []
    round_trips = 0
    steps: list[dict[str, Any]] = []
    equity_curve: list[float] = []

    def _trim_position(
        exit_price: float,
        exit_idx: int,
        exit_time: str,
        target_rupees: float,
        reason: str,
        bar_actions: list[dict[str, Any]],
        qty_override: Optional[int] = None,
    ) -> None:
        nonlocal realized_pnl, total_sold, net_invested, lots, pos_stop, pos_initial_stop, last_trim_idx
        if not lots:
            return
        total_qty = sum(l.qty for l in lots)
        if qty_override is not None:
            qty_to_sell = min(total_qty, max(1, int(qty_override)))
        else:
            if target_rupees <= 0:
                return
            qty_to_sell = min(total_qty, max(1, int(target_rupees / exit_price)))
        if qty_to_sell >= total_qty:
            _close_all(exit_price, exit_idx, exit_time, reason, bar_actions)
            return

        remaining = qty_to_sell
        sold_cost = 0.0
        new_lots: list[_Lot] = []
        for l in lots:
            if remaining <= 0:
                new_lots.append(l)
                continue
            take = min(l.qty, remaining)
            frac = take / l.qty
            part_cost = l.cost * frac
            part_proceeds = take * exit_price * (1.0 - commission)
            part_pnl = part_proceeds - part_cost
            part_pnl_pct = (part_pnl / part_cost * 100.0) if part_cost > 0 else 0.0
            risk_ps = l.entry_price - l.initial_stop
            r_mult = (exit_price - l.entry_price) / risk_ps if risk_ps > 0 else 0.0

            trades.append(
                {
                    "lot": l.lot_num,
                    "entry_time": l.entry_time,
                    "exit_time": exit_time,
                    "entry_price": round(l.entry_price, 4),
                    "exit_price": round(exit_price, 4),
                    "qty": int(take),
                    "initial_stop": round(l.initial_stop, 4),
                    "pnl": round(part_pnl, 2),
                    "pnl_pct": round(part_pnl_pct, 2),
                    "r_multiple": round(r_mult, 3),
                    "bars_held": int(exit_idx - l.entry_idx),
                    "reason": reason,
                }
            )
            sold_cost += part_cost
            remaining -= take
            if take < l.qty:
                new_lots.append(
                    _Lot(
                        lot_num=l.lot_num,
                        entry_idx=l.entry_idx,
                        entry_time=l.entry_time,
                        entry_price=l.entry_price,
                        qty=l.qty - take,
                        initial_stop=l.initial_stop,
                        cost=l.cost - part_cost,
                    )
                )

        proceeds = qty_to_sell * exit_price * (1.0 - commission)
        pnl_trim = proceeds - sold_cost
        pnl_trim_pct = (pnl_trim / sold_cost * 100.0) if sold_cost > 0 else 0.0

        realized_pnl += pnl_trim
        total_sold += proceeds
        net_invested -= proceeds
        cashflows.append((exit_time, proceeds))
        lots = new_lots
        last_trim_idx = exit_idx

        bar_actions.append(
            {
                "type": "TRIM",
                "reason": reason,
                "exit_price": round(exit_price, 4),
                "qty": int(qty_to_sell),
                "proceeds": round(proceeds, 2),
                "pnl": round(pnl_trim, 2),
                "pnl_pct": round(pnl_trim_pct, 2),
            }
        )

    def _close_all(
        exit_price: float,
        exit_idx: int,
        exit_time: str,
        reason: str,
        bar_actions: list[dict[str, Any]],
    ) -> None:
        nonlocal free_cash, realized_pnl, total_sold, net_invested, lots, pos_stop, pos_initial_stop, round_trips
        if not lots:
            return
        total_qty = sum(l.qty for l in lots)
        total_cost = sum(l.cost for l in lots)
        proceeds = total_qty * exit_price * (1.0 - commission)
        pnl_total = proceeds - total_cost
        pnl_pct_total = (pnl_total / total_cost * 100.0) if total_cost > 0 else 0.0

        lot_rs: list[float] = []
        for l in lots:
            lot_proceeds = l.qty * exit_price * (1.0 - commission)
            lot_pnl = lot_proceeds - l.cost
            lot_pnl_pct = (lot_pnl / l.cost * 100.0) if l.cost > 0 else 0.0
            risk_ps = l.entry_price - l.initial_stop
            r_mult = (exit_price - l.entry_price) / risk_ps if risk_ps > 0 else 0.0
            lot_rs.append(r_mult)
            trades.append(
                {
                    "lot": l.lot_num,
                    "entry_time": l.entry_time,
                    "exit_time": exit_time,
                    "entry_price": round(l.entry_price, 4),
                    "exit_price": round(exit_price, 4),
                    "qty": l.qty,
                    "initial_stop": round(l.initial_stop, 4),
                    "pnl": round(lot_pnl, 2),
                    "pnl_pct": round(lot_pnl_pct, 2),
                    "r_multiple": round(r_mult, 3),
                    "bars_held": int(exit_idx - l.entry_idx),
                    "reason": reason,
                }
            )

        realized_pnl += pnl_total
        total_sold += proceeds
        net_invested -= proceeds
        cashflows.append((exit_time, proceeds))
        if sizing not in ("lots", "investor"):
            free_cash += proceeds

        avg_r = float(np.mean(lot_rs)) if lot_rs else 0.0
        bars_held_first = int(exit_idx - lots[0].entry_idx)
        bar_actions.append(
            {
                "type": "SELL",
                "reason": reason,
                "exit_price": round(exit_price, 4),
                "qty": int(total_qty),
                "lots": len(lots),
                "pnl": round(pnl_total, 2),
                "pnl_pct": round(pnl_pct_total, 2),
                "r_multiple": round(avg_r, 3),
                "bars_held": bars_held_first,
            }
        )
        round_trips += 1
        lots = []
        pos_stop = 0.0
        pos_initial_stop = 0.0

    for i in range(start_idx, len(work)):
        row = work.iloc[i]
        t_str = _fmt_time(work.index[i])
        o_p = float(row["open"])
        l_p = float(row["low"])
        c_p = float(row["close"])
        bar_actions: list[dict[str, Any]] = []
        entered_this_bar = False

        # 1. Fill pending order at open if open > stop (investor mode fills regardless of stop)
        if pending is not None:
            pend_stop = float(pending["stop"])
            can_fill = (sizing == "investor") or (o_p > pend_stop)
            if can_fill:
                if sizing in ("lots", "investor"):
                    qty = int(lot_budget / (o_p * (1.0 + commission)))
                elif sizing == "all_in":
                    qty = int(free_cash / (o_p * (1.0 + commission)))
                else:  # risk
                    cur_val = sum(l.qty for l in lots) * o_p
                    eq = free_cash + cur_val
                    risk_ps = o_p - pend_stop
                    raw_q = int((eq * risk_pct) / risk_ps) if risk_ps > 0 else 0
                    cap_q = int((eq * max_equity_frac) / (o_p * (1.0 + commission)))
                    cash_q = int(free_cash / (o_p * (1.0 + commission)))
                    qty = min(raw_q, cap_q, cash_q)

                if qty >= 1:
                    cost = qty * o_p * (1.0 + commission)
                    if sizing not in ("lots", "investor"):
                        free_cash -= cost
                    lot_num = len(lots) + 1
                    lots.append(
                        _Lot(
                            lot_num=lot_num,
                            entry_idx=i,
                            entry_time=t_str,
                            entry_price=o_p,
                            qty=qty,
                            initial_stop=pend_stop,
                            cost=cost,
                        )
                    )
                    if lot_num == 1:
                        pos_stop = pend_stop
                        pos_initial_stop = pend_stop
                    else:
                        pos_stop = max(pos_stop, pend_stop)

                    total_bought += cost
                    net_invested += cost
                    if net_invested > peak_net_invested:
                        peak_net_invested = net_invested
                    deployed_now = sum(l.cost for l in lots)
                    if deployed_now > deployed_peak:
                        deployed_peak = deployed_now
                    last_buy_idx = i
                    cashflows.append((t_str, -cost))
                    bh_cashflows.append((t_str, -cost))
                    bh_shares += cost / (o_p * (1.0 + commission))

                    entered_this_bar = True
                    bar_actions.append(
                        {
                            "type": "BUY",
                            "lot": lot_num,
                            "price": round(o_p, 4),
                            "qty": int(qty),
                            "stop": round(pos_stop, 4),
                            "cost": round(cost, 2),
                        }
                    )
                else:
                    bar_actions.append(
                        {
                            "type": "SKIP",
                            "reason": "Computed quantity < 1 (insufficient capital or risk budget)",
                        }
                    )
            else:
                bar_actions.append(
                    {
                        "type": "SKIP",
                        "reason": f"Open {o_p:.2f} gapped at or below stop {pend_stop:.2f}",
                    }
                )
            pending = None

        # 2. Stop check (skipped in investor mode — investor holds until strong sell / strategy exit)
        if sizing != "investor" and lots and (not entered_this_bar or o_p < pos_stop):
            if l_p <= pos_stop:
                ex_price = o_p if o_p < pos_stop else pos_stop
                ex_reason = "initial_stop" if pos_stop <= pos_initial_stop * 1.0001 else "trailing_stop"
                _close_all(ex_price, i, t_str, ex_reason, bar_actions)

        # 3. Evaluate strategy on masked causal slice
        sub = mask_unconfirmed_pivots(work.iloc[: i + 1], cfg.pivot_width)
        sig = strat.evaluate(sub, symbol=symbol)
        exit_warns = [e["name"] for e in sig.get("exit_signals", []) if e.get("active")]

        # 4. Position management / new signal handling
        if lots:
            total_qty = sum(l.qty for l in lots)
            avg_entry = sum(l.entry_price * l.qty for l in lots) / total_qty
            pv = PositionView(
                avg_entry=avg_entry,
                stop=pos_stop,
                entry_idx=lots[0].entry_idx,
                bars_held=int(i - lots[0].entry_idx),
                lots=len(lots),
            )
            new_stop, exit_reason = strat.manage(sub, pv, sig)
            if new_stop is not None and new_stop > pos_stop and new_stop < c_p:
                pos_stop = float(new_stop)

            if sizing == "investor":
                # In strict_strategy_exit mode, ignore generic exit warnings & auto stretch trims.
                strong_sell_reason = exit_reason
                if strong_sell_reason is None and sig["signal"] == "SELL":
                    strong_sell_reason = "strong_sell"
                elif not strict_strategy_exit and strong_sell_reason is None and len(exit_warns) >= 3:
                    strong_sell_reason = f"strong_sell ({', '.join(exit_warns[:3])})"

                exit_active = strong_sell_reason is not None
                sold_full = False
                if exit_active:
                    if sell_fraction >= 1.0:
                        _close_all(c_p, i, t_str, strong_sell_reason, bar_actions)
                        sold_full = True
                    elif not prev_exit_active:
                        # Sell a fraction (e.g. 50%) on each fresh exit transition: 3x -> 1.5x -> 0.75x
                        qty_half = max(1, int(round(total_qty * sell_fraction)))
                        frac_pct = int(round(sell_fraction * 100))
                        _trim_position(
                            c_p,
                            i,
                            t_str,
                            0.0,
                            f"{strong_sell_reason} ({frac_pct}%)",
                            bar_actions,
                            qty_override=qty_half,
                        )
                        if not lots:
                            sold_full = True
                prev_exit_active = exit_active and not sold_full

                if not sold_full:
                    # Optional partial trim on extreme extension (skipped in strict_strategy_exit mode)
                    if not strict_strategy_exit and not exit_active and trim_amount > 0:
                        sma_mid = row.get("sma_mid", np.nan)
                        atr_v = row.get("atr", np.nan)
                        rsi_v = row.get("rsi", np.nan)
                        ext_atr = ((c_p - float(sma_mid)) / float(atr_v)) if (_isfinite(sma_mid) and _isfinite(atr_v) and float(atr_v) > 0) else 0.0
                        is_stretched = (ext_atr > 4.0) or (_isfinite(rsi_v) and float(rsi_v) > 75.0)
                        if is_stretched and (i - last_trim_idx) >= max(add_cooldown_bars, 5):
                            trim_why = f"stretched_high (ext={ext_atr:.1f}ATR, RSI={float(rsi_v):.0f})" if _isfinite(rsi_v) else "stretched_high"
                            _trim_position(c_p, i, t_str, trim_amount, trim_why, bar_actions)

                    # Always allow buying a fresh tranche on BUY signals (only gated by cooldown)
                    if not exit_active and sig["signal"] == "BUY" and sig.get("trade_plan"):
                        bars_since = i - last_buy_idx
                        if bars_since < add_cooldown_bars:
                            bar_actions.append(
                                {
                                    "type": "IGNORED",
                                    "reason": f"Buy cooldown active ({bars_since}/{add_cooldown_bars} bars since last buy)",
                                }
                            )
                        else:
                            pending = {
                                "stop": float(sig["trade_plan"]["stop"]),
                                "signal_time": t_str,
                                "signal_bar": i,
                            }
                            bar_actions.append({"type": "SIGNAL", "reason": "Fresh tranche queued for next open"})
            else:
                if exit_reason is not None:
                    _close_all(c_p, i, t_str, exit_reason, bar_actions)
                elif sig["signal"] == "BUY" and sig.get("trade_plan"):
                    if sizing == "lots":
                        last_lot = lots[-1]
                        bars_since = i - last_lot.entry_idx
                        if len(lots) >= max_lots:
                            bar_actions.append(
                                {
                                    "type": "IGNORED",
                                    "reason": f"Already at max_lots ({max_lots})",
                                }
                            )
                        elif bars_since < add_cooldown_bars:
                            bar_actions.append(
                                {
                                    "type": "IGNORED",
                                    "reason": f"Add cooldown active ({bars_since}/{add_cooldown_bars} bars since last lot)",
                                }
                            )
                        elif c_p <= last_lot.entry_price:
                            bar_actions.append(
                                {
                                    "type": "IGNORED",
                                    "reason": f"Close {c_p:.2f} not above last lot entry {last_lot.entry_price:.2f}",
                                }
                            )
                        else:
                            pending = {
                                "stop": float(sig["trade_plan"]["stop"]),
                                "signal_time": t_str,
                                "signal_bar": i,
                            }
                            bar_actions.append({"type": "SIGNAL", "reason": "Add-on lot queued for next open"})
                    else:
                        bar_actions.append({"type": "IGNORED", "reason": f"Already holding position ({sizing} mode)"})
        else:
            prev_exit_active = False
            if sig["signal"] == "BUY" and sig.get("trade_plan"):
                pending = {
                    "stop": float(sig["trade_plan"]["stop"]),
                    "signal_time": t_str,
                    "signal_bar": i,
                }
                bar_actions.append({"type": "SIGNAL", "reason": sig["reason"]})

        # 5. Mark to market
        if lots:
            tot_q = sum(l.qty for l in lots)
            tot_cost = sum(l.cost for l in lots)
            avg_e = sum(l.entry_price * l.qty for l in lots) / tot_q
            mkt_val = tot_q * c_p
            unreal = mkt_val - tot_cost
            unreal_pct = (unreal / tot_cost * 100.0) if tot_cost > 0 else 0.0
            risk_ps = avg_e - pos_initial_stop
            r_mult = (c_p - avg_e) / risk_ps if risk_ps > 0 else 0.0
            pos_dict: Optional[dict[str, Any]] = {
                "lots": len(lots),
                "entry_time": lots[0].entry_time,
                "last_add_time": lots[-1].entry_time,
                "avg_entry": round(avg_e, 4),
                "qty": int(tot_q),
                "deployed": round(tot_cost, 2),
                "stop": round(pos_stop, 4),
                "initial_stop": round(pos_initial_stop, 4),
                "unrealized_pnl": round(unreal, 2),
                "unrealized_pnl_pct": round(unreal_pct, 2),
                "r_multiple": round(r_mult, 3),
            }
        else:
            unreal = 0.0
            mkt_val = 0.0
            pos_dict = None

        total_pnl = realized_pnl + unreal
        if sizing in ("lots", "investor"):
            base_eq = max(peak_net_invested if sizing == "investor" else deployed_peak, lot_budget)
            equity = base_eq + total_pnl
        else:
            equity = free_cash + mkt_val
        equity_curve.append(equity)

        passed_trigs = [c["name"] for c in sig.get("checks", []) if c["group"] == "trigger" and c["status"] == "PASS"]
        checks_map = {c["name"]: c["status"] for c in sig.get("checks", [])}

        steps.append(
            {
                "time": t_str,
                "close": round(c_p, 4),
                "signal": sig["signal"],
                "confidence": sig["confidence"],
                "score": sig["confluence_score"],
                "layers": sig["layers"],
                "triggers": passed_trigs,
                "checks": checks_map,
                "exit_warnings": exit_warns,
                "actions": bar_actions,
                "position": pos_dict,
                "equity": round(equity, 2),
                "pnl": round(total_pnl, 2),
                "deployed_peak": round(peak_net_invested if sizing == "investor" else deployed_peak, 2),
            }
        )

    # Summary statistics
    if sizing == "investor":
        capital_base = peak_net_invested if peak_net_invested > 0 else float(cash)
    elif sizing == "lots" and deployed_peak > 0:
        capital_base = deployed_peak
    else:
        capital_base = float(cash)

    final_unreal = steps[-1]["position"]["unrealized_pnl"] if (steps and steps[-1]["position"]) else 0.0
    final_mkt_val = (
        steps[-1]["position"]["qty"] * float(work["close"].iloc[-1])
        if (steps and steps[-1]["position"])
        else 0.0
    )
    total_pnl = realized_pnl + final_unreal
    total_return_pct = (total_pnl / capital_base * 100.0) if capital_base > 0 else 0.0

    # XIRR & matched-cashflow buy-and-hold
    end_dt_str = _fmt_time(work.index[-1])
    last_close = float(work["close"].iloc[-1])
    term_cfs = list(cashflows)
    if final_mkt_val > 0:
        term_cfs.append((end_dt_str, final_mkt_val))
    xirr_pct = compute_xirr(term_cfs)

    matched_bh_val = bh_shares * last_close
    matched_bh_pnl = matched_bh_val - total_bought if total_bought > 0 else 0.0
    bh_term_cfs = list(bh_cashflows)
    if matched_bh_val > 0:
        bh_term_cfs.append((end_dt_str, matched_bh_val))
    matched_bh_xirr_pct = compute_xirr(bh_term_cfs)

    n_trades = len(trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    win_rate = (wins / n_trades * 100.0) if n_trades > 0 else 0.0
    gross_win = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = sum(-t["pnl"] for t in trades if t["pnl"] <= 0)
    profit_factor: Optional[float]
    if gross_loss > 0:
        profit_factor = round(gross_win / gross_loss, 3)
    elif gross_win > 0:
        profit_factor = None
    else:
        profit_factor = 0.0

    avg_r = float(np.mean([t["r_multiple"] for t in trades])) if n_trades > 0 else 0.0

    max_dd_pct = 0.0
    if equity_curve and capital_base > 0:
        peak_pnl = -float("inf")
        for step in steps:
            p = step["pnl"]
            if p > peak_pnl:
                peak_pnl = p
            dd = (peak_pnl - p) / capital_base * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd

    start_open = float(work["open"].iloc[start_idx])
    bh_ret = ((last_close / start_open) - 1.0) * 100.0 if start_open > 0 else 0.0

    ctx_start = max(0, start_idx - context_bars)
    bar_cols = ["open", "high", "low", "close", "volume", "sma_short", "sma_mid", "sma_long", "chandelier", "prior_high", "rsi", "macd_hist"]
    bars_out: list[dict[str, Any]] = []
    for idx_i in range(ctx_start, len(work)):
        r = work.iloc[idx_i]
        rec: dict[str, Any] = {"time": _fmt_time(work.index[idx_i])}
        for col in bar_cols:
            v = r.get(col, np.nan)
            rec[col] = round(float(v), 4) if _isfinite(v) else None
        bars_out.append(rec)

    summary = {
        "capital_base": round(capital_base, 2),
        "total_pnl": round(total_pnl, 2),
        "total_return_pct": round(total_return_pct, 2),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(final_unreal, 2),
        "total_bought": round(total_bought, 2),
        "total_sold": round(total_sold, 2),
        "peak_net_invested": round(peak_net_invested, 2),
        "xirr_pct": xirr_pct,
        "matched_bh_pnl": round(matched_bh_pnl, 2),
        "matched_bh_xirr_pct": matched_bh_xirr_pct,
        "trades": n_trades,
        "round_trips": round_trips,
        "wins": wins,
        "win_rate": round(win_rate, 2),
        "profit_factor": profit_factor,
        "avg_r": round(avg_r, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "buy_hold_return_pct": round(bh_ret, 2),
        "open_position": steps[-1]["position"] if steps else None,
        "sizing": sizing,
        "cash": float(cash),
        "trim_amount": float(trim_amount),
        "max_lots": int(max_lots),
        "add_cooldown_bars": int(add_cooldown_bars),
        "risk_pct": float(risk_pct),
        "commission": float(commission),
        "strategy": {"key": strat.key, "name": strat.name},
    }

    return _clean_scalar(
        {
            "symbol": symbol,
            "strategy": {"key": strat.key, "name": strat.name},
            "start_index": int(start_idx - ctx_start),
            "start_date": _fmt_time(work.index[start_idx]),
            "end_date": end_dt_str,
            "bars": bars_out,
            "steps": steps,
            "trades": trades,
            "summary": summary,
        }
    )