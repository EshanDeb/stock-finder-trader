"""Momentum lab: the live Paper Bot rules on long history, with one switch per idea.

Data: https://github.com/BennyThadikaran/eod2_data (NSE EOD, split/bonus adjusted).
    git clone --depth 1 https://github.com/BennyThadikaran/eod2_data ../eod2_data
    python -m stock_analyzer.research.momentum_lab ../eod2_data

Universe is point-in-time: the `universe_size` most traded stocks as of each day, not today's
index members. Delisted stocks are still largely missing from this source (survivorship bias).
No dividends, rights or demerger adjustments.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..paper_bot import _estimate_net_tax
from ..portfolio_backtest import _prep_stock_frame


@dataclass(frozen=True)
class Rules:
    """Defaults mirror the live bot."""
    rank: str = "ret_252"          # ret_252 | nse (vol-adjusted 6M+12M) | slope (90d regression x R2)
    slots: int = 20
    compound: bool = False         # slot = equity / slots instead of a fixed Rs 50k
    sizing: str = "flat"           # flat | inv_atr (smaller slots for more volatile stocks)
    exit_rank: int = 40
    sma_exit: str = "daily"        # daily | monthly
    init_atr: Optional[float] = 4.0
    trail_atr: Optional[float] = 8.0
    regime: str = "none"           # none | nifty (no buys below SMA200) | breadth (half size < 40%)
    max_atr_pct: Optional[float] = None
    rebalance_offset: int = 0      # trading days after month start for the rank check
    slippage: float = 0.001
    commission: float = 0.0015
    universe_size: Optional[int] = 750
    pay_tax: bool = False          # deduct capital-gains tax from cash at each 31 March


def _slope_r2(close: pd.Series, n: int = 90) -> pd.Series:
    """Annualised exponential-regression slope times R^2 (Clenow-style trend quality)."""
    y = np.log(close)
    x = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    r = y.rolling(n).corr(x)
    slope = r * y.rolling(n).std() / x.rolling(n).std()
    return np.expm1(slope * 252) * r**2


FIELDS = ("open", "close", "sma_200", "atr_20", "ret_126", "ret_252", "rs_252",
          "high_252", "val_20", "val_126", "vol_252", "slope", "lc_10d", "lc_today")


def build_panels(frames: dict[str, pd.DataFrame], nifty_close: pd.Series) -> dict:
    """Per-stock indicators on each stock's own bars, aligned into (days x stocks) arrays."""
    cols: dict[str, dict[str, pd.Series]] = {f: {} for f in FIELDS}
    for sym, df in frames.items():
        if len(df) < 260:
            continue
        work = df.sort_index().copy()
        work["bench_close"] = nifty_close.reindex(work.index).ffill()
        p = _prep_stock_frame(work)
        ret1 = p["close"].pct_change()
        lc = ((p["high"] - p["low"]).abs() <= 1e-6 * p["close"]) & (ret1 <= -0.045)
        value = p["close"] * p["volume"]
        extra = {
            "val_20": value.rolling(20).mean() / 1e7,
            "val_126": value.rolling(126, min_periods=60).median(),
            "vol_252": p["rvol_252"],
            "slope": _slope_r2(p["close"]),
            "lc_10d": lc.astype(float).rolling(10, min_periods=1).max(),
            "lc_today": lc.astype(float),
        }
        for f in FIELDS:
            cols[f][sym] = extra[f] if f in extra else p[f]
    syms = list(cols["close"])
    dates = pd.DatetimeIndex(sorted(set().union(*[cols["close"][s].index for s in syms])))
    out: dict = {f: pd.DataFrame(cols[f], index=dates, columns=syms).to_numpy(dtype=float) for f in FIELDS}
    nifty = nifty_close.reindex(dates).ffill()
    out.update(dates=dates, syms=syms, nifty=nifty, nifty_ok=(nifty > nifty.rolling(200).mean()).to_numpy())
    return out


def _zscore(a: np.ndarray) -> np.ndarray:
    return (a - np.nanmean(a)) / np.nanstd(a)


def simulate(P: dict, rules: Rules = Rules(), start: str = "2016-01-01", end: Optional[str] = None,
             capital: float = 1_000_000.0) -> dict:
    """Signals on day t close, fills at day t+1 open."""
    dates = P["dates"]
    i0 = int(dates.searchsorted(pd.Timestamp(start)))
    i1 = int(dates.searchsorted(pd.Timestamp(end), side="right")) if end else len(dates)
    O, C, S200, ATR = P["open"], P["close"], P["sma_200"], P["atr_20"]
    cash, hold, pending = capital, {}, []
    nav, trades = [], []
    month_day = 0
    fy_trades: list = []

    for t in range(i0, i1):
        day = dates[t]
        if rules.pay_tax and t > i0 and day.month >= 4 and (dates[t - 1].month < 4 or dates[t - 1].year < day.year):
            cash -= _estimate_net_tax(
                [{"action": "SELL", "pnl": x[1], "hold_days": x[2]} for x in trades[len(fy_trades):]])
            fy_trades = list(trades)
        # 1. fills
        for act, s, val in pending:
            op = O[t, s]
            if not op > 0:
                continue
            if act in ("SELL", "TRIM") and s in hold:
                h = hold[s]
                qty = h["qty"] if act == "SELL" else min(val, h["qty"] - 1)
                if qty < 1:
                    continue
                cost_slice = h["cost"] * qty / h["qty"]
                proceeds = qty * op * (1 - rules.slippage) * (1 - rules.commission)
                cash += proceeds
                trades.append((day, proceeds - cost_slice, (day - h["entry"]).days, act))
                h["qty"] -= qty
                h["cost"] -= cost_slice
                if not h["qty"]:
                    del hold[s]
            elif act == "BUY" and s not in hold and not P["lc_today"][t, s]:
                fill = op * (1 + rules.slippage)
                px = fill * (1 + rules.commission)
                qty = int(min(val, cash) / px)
                if qty < 1:
                    continue
                cash -= qty * px
                a = ATR[t, s]
                stop = (max(0.01, fill - rules.init_atr * a) if a > 0 else fill * 0.85) if rules.init_atr else 0.0
                hold[s] = {"qty": qty, "cost": qty * px, "entry": day, "high": fill, "stop": stop,
                           "trail": stop, "last": C[t, s], "miss": 0}
        pending = []

        # 2. universe and ranking, using only day t
        member = np.isfinite(C[t]) & np.isfinite(P["ret_252"][t])
        if rules.universe_size and member.sum() > rules.universe_size:
            liq = np.where(member, np.nan_to_num(P["val_126"][t]), -1.0)
            member = np.zeros_like(member)
            member[np.argsort(-liq, kind="stable")[: rules.universe_size]] = True
        score = np.full(C.shape[1], np.nan)
        idx = np.flatnonzero(member)
        if rules.rank == "ret_252":
            score[idx] = P["ret_252"][t, idx]
        elif rules.rank == "slope":
            score[idx] = P["slope"][t, idx]
        elif len(idx):
            vol = np.where(P["vol_252"][t, idx] > 0, P["vol_252"][t, idx], np.nan)
            score[idx] = 0.5 * _zscore(P["ret_126"][t, idx] / vol) + 0.5 * _zscore(P["ret_252"][t, idx] / vol)
        order = np.argsort(-np.where(np.isfinite(score), score, -np.inf), kind="stable")
        order = order[: int(np.isfinite(score).sum())]
        rank = np.full(C.shape[1], 10_000)
        rank[order] = np.arange(1, len(order) + 1)

        # 3. marks
        invested = 0.0
        for s, h in list(hold.items()):
            c = C[t, s]
            if np.isfinite(c):
                h["last"], h["miss"] = c, 0
                h["high"] = max(h["high"], c)
                if rules.trail_atr and np.isfinite(ATR[t, s]):
                    h["trail"] = max(h["trail"], h["high"] - rules.trail_atr * ATR[t, s])
            else:
                h["miss"] += 1
                if h["miss"] > 20:  # stopped trading: write it off at half the last price
                    cash += h["qty"] * h["last"] * 0.5
                    trades.append((day, h["qty"] * h["last"] * 0.5 - h["cost"], (day - h["entry"]).days, "SELL"))
                    del hold[s]
                    continue
            invested += h["qty"] * h["last"]
        equity = cash + invested
        nav.append(equity)
        if t == i1 - 1:
            break

        # 4. exits and trims
        month_day = 0 if t == i0 or day.month != dates[t - 1].month else month_day + 1
        check = t == i0 or month_day == rules.rebalance_offset
        exiting = set()
        for s, h in hold.items():
            c = C[t, s]
            if not np.isfinite(c):
                continue
            below = c < S200[t, s] and (rules.sma_exit == "daily" or check)
            if c < h["stop"] or (rules.trail_atr and c < h["trail"]) or below or (check and rank[s] > rules.exit_rank):
                pending.append(("SELL", s, None))
                exiting.add(s)
            elif h["qty"] * c > 0.10 * equity:
                q = int((h["qty"] * c - 0.07 * equity) / c)
                if 1 <= q < h["qty"]:
                    pending.append(("TRIM", s, q))

        # 5. entries
        if rules.regime == "nifty" and not P["nifty_ok"][t]:
            continue
        slot = equity / rules.slots if rules.compound else capital / rules.slots
        if rules.regime == "breadth":
            valid = member & np.isfinite(S200[t])
            if valid.any() and (C[t, valid] > S200[t, valid]).mean() < 0.40:
                slot *= 0.5
        avail = min(cash, max(0.0, equity - invested))
        free = max(0, rules.slots - (len(hold) - len(exiting)))
        bought = 0
        c, atr_pct = C[t], ATR[t] / C[t]
        ok = (member & (P["val_20"][t] >= 10) & (P["lc_10d"][t] == 0) & (c > S200[t])
              & (c >= 0.80 * P["high_252"][t]) & (P["ret_126"][t] > 0) & (P["ret_252"][t] > 0) & (P["rs_252"][t] > 0))
        if rules.max_atr_pct:
            ok &= atr_pct * 100 <= rules.max_atr_pct
        typical = np.nanmedian(atr_pct[ok]) if rules.sizing == "inv_atr" and ok.any() else None
        half = 0.5 * slot
        for s in order:
            if free <= 0 or bought >= 5 or avail < half * (0.5 if typical else 1.0):
                break
            if s in hold or not ok[s]:
                continue
            size = slot
            if typical and atr_pct[s] > 0:
                size = slot * float(np.clip(typical / atr_pct[s], 0.5, 1.5))
            budget = min(size, avail)
            if budget < 0.5 * size:
                continue
            pending.append(("BUY", s, budget))
            avail -= budget
            free -= 1
            bought += 1

    return {"nav": pd.Series(nav, index=dates[i0:i0 + len(nav)]), "trades": trades}


def metrics(res: dict) -> dict:
    nav = res["nav"]
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    daily = nav.pct_change().dropna()
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1
    dd = (nav / nav.cummax() - 1).min()
    return {
        "cagr": round(cagr * 100, 1),
        "max_dd": round(dd * 100, 1),
        "sharpe": round(float(daily.mean() / daily.std() * np.sqrt(252)), 2) if daily.std() > 0 else 0.0,
        "calmar": round(float(cagr / -dd), 2) if dd < 0 else 0.0,
        "trades_per_yr": round(sum(1 for t in res["trades"] if t[3] == "SELL") / years),
    }


VARIANTS: dict[str, Rules] = {
    "live rules": Rules(),
    "compound slots": Rules(compound=True),
}
_C = VARIANTS["compound slots"]
VARIANTS.update({
    "c: rank nse vol-adj": replace(_C, rank="nse"),
    "c: rank slope x r2": replace(_C, rank="slope"),
    "c: monthly sma exit": replace(_C, sma_exit="monthly"),
    "c: exit rank 30": replace(_C, exit_rank=30),
    "c: exit rank 80": replace(_C, exit_rank=80),
    "c: 15 slots": replace(_C, slots=15),
    "c: 30 slots": replace(_C, slots=30),
    "c: trail 6 ATR": replace(_C, trail_atr=6.0),
    "c: no ATR stops": replace(_C, init_atr=None, trail_atr=None),
    "c: inverse-ATR size": replace(_C, sizing="inv_atr"),
    "c: skip ATR > 6%": replace(_C, max_atr_pct=6.0),
    "c: nifty regime gate": replace(_C, regime="nifty"),
    "c: breadth throttle": replace(_C, regime="breadth"),
})


def load_eod2(root: Path, since: str = "2013-01-01") -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """Company shares only (ISIN INE...), skipping those that never traded Rs 10 Cr a day."""
    import json

    isin = json.loads((root / "isin_symbol_map.json").read_text())["sym2isin"]
    shares = {s.lower() for s, code in isin.items() if str(code).startswith("INE")}
    frames = {}
    for f in sorted((root / "daily").glob("*.csv")):
        if f.stem not in shares:
            continue
        d = pd.read_csv(f, usecols=["Date", "Open", "High", "Low", "Close", "Volume"], parse_dates=["Date"])
        d = d[d["Date"] >= since].drop_duplicates("Date").set_index("Date").sort_index()
        d.columns = [c.lower() for c in d.columns]
        d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]  # a few rows are zero
        if len(d) >= 260 and (d["close"] * d["volume"]).rolling(20).mean().max() >= 10e7:
            frames[f.stem] = d.astype(float)
    nifty = pd.read_csv(root / "daily" / "nifty 50.csv", parse_dates=["Date"], index_col="Date")["Close"]
    return frames, nifty.astype(float)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m stock_analyzer.research.momentum_lab <eod2_data dir>")
        return 2
    P = build_panels(*load_eod2(Path(args[0])))
    periods = {"2016-21": ("2016-01-01", "2021-12-31"), "2022-26": ("2022-01-01", None), "full": ("2016-01-01", None)}
    rows = []
    for name, rules in VARIANTS.items():
        row = {"variant": name}
        for label, (a, b) in periods.items():
            m = metrics(simulate(P, rules, a, b))
            row.update({f"{label} {k}": m[k] for k in (("cagr", "max_dd", "sharpe") if label != "full" else m)})
        rows.append(row)
    print(pd.DataFrame(rows).set_index("variant").to_string())

    # How much does an arbitrary choice (which day of the month) move the result?
    noise = [metrics(simulate(P, replace(_C, rebalance_offset=o))) for o in (0, 4, 8, 12, 16)]
    for k in ("cagr", "max_dd", "sharpe"):
        v = [m[k] for m in noise]
        print(f"rank-check day noise, {k}: {min(v)} to {max(v)}")
    for name in ("live rules", "compound slots", "c: rank nse vol-adj", "c: rank slope x r2"):
        print(f"after tax, {name}:", metrics(simulate(P, replace(VARIANTS[name], pay_tax=True))))
    nifty_nav = P["nifty"]
    print("Nifty 50 (price only):", metrics({"nav": nifty_nav[nifty_nav.index >= "2016-01-01"], "trades": []}))
    print("2x costs (0.5%/side):", metrics(simulate(P, replace(_C, slippage=0.0035))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
