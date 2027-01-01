"""Read-only advisory Event Brief for queued Paper Bot BUY orders.

Combines deterministic local tape facts + free Google News RSS headlines + yfinance
earnings dates + optional grounded Gemini summary (via stock_analyzer.veto).

Strictly advisory: never alters quantities, prices, budgets, or live execution rules.
"""

from __future__ import annotations

import datetime as dt
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Callable, Optional

from .veto import evaluate_candidate

_USER_AGENT = "Mozilla/5.0 (compatible; stock-finder-trader/1.0)"

# High-risk NSE event keywords checked deterministically on real headlines
_EVENT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(f&o|f & o|derivatives?|futures and options|fno)\b", re.I), "F&O / derivatives event"),
    (re.compile(r"\b(asm|gsm|surveillance|t2t|trade-to-trade)\b", re.I), "Exchange surveillance (ASM/GSM/T2T)"),
    (re.compile(r"\b(sebi|show[- ]cause|penalty|fraud|ed raid|enforcement directorate|it raid|income tax)\b", re.I), "Regulatory / legal action"),
    (re.compile(r"\b(auditor resign\w*|pledge|usfda|import alert|warning letter|default|insolvency|nclt)\b", re.I), "Governance / regulatory flag"),
    (re.compile(r"\b(lower circuit|crash\w*|plunge\w*|tumble\w*|tank\w*|slump\w*|bloodbath)\b", re.I), "Sharp selloff / circuit risk"),
    (re.compile(r"\b(stock split|bonus issue|rights issue|qip|offer for sale|ofs|block deal)\b", re.I), "Corporate action / supply event"),
]


def fetch_news_headlines(
    symbol: str,
    days: int = 14,
    max_items: int = 6,
    timeout: float = 6.0,
) -> list[dict[str, str]]:
    """Fetch recent public Google News RSS headlines for an NSE ticker."""
    ticker = symbol.upper().replace(".NS", "").replace(".BO", "").strip()
    if not ticker:
        return []
    query = urllib.parse.quote_plus(f'"{ticker}" NSE stock when:{int(days)}d')
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except Exception:
        return []

    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []

    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for node in root.findall("./channel/item"):
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        pub_raw = (node.findtext("pubDate") or "").strip()
        src_el = node.find("source")
        source = (src_el.text or "").strip() if src_el is not None else ""
        if not title:
            continue
        # Strip trailing " - Source" Google News suffix for cleaner display
        clean_title = title.rsplit(" - ", 1)[0].strip() if source and title.endswith(f" - {source}") else title
        norm = clean_title.lower()
        if norm in seen:
            continue
        seen.add(norm)
        date_str = pub_raw
        if pub_raw:
            try:
                date_str = dt.datetime.strptime(pub_raw[:25].strip(), "%a, %d %b %Y %H:%M:%S").date().isoformat()
            except ValueError:
                date_str = pub_raw[:16]
        items.append({"title": clean_title, "date": date_str, "source": source, "url": link})
        if len(items) >= max_items:
            break
    return items


def fetch_earnings_date(symbol: str, today: Optional[dt.date] = None) -> Optional[dict[str, Any]]:
    """Best-effort upcoming earnings date via yfinance (within 45 days)."""
    try:
        import yfinance as yf  # type: ignore

        cal = yf.Ticker(symbol).calendar
        if not cal:
            return None
        ed_raw = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if not ed_raw:
            return None
        candidates = ed_raw if isinstance(ed_raw, (list, tuple)) else [ed_raw]
        ref = today or dt.date.today()
        best: Optional[dt.date] = None
        for c in candidates:
            if isinstance(c, dt.datetime):
                d = c.date()
            elif isinstance(c, dt.date):
                d = c
            else:
                continue
            if d >= ref and (best is None or d < best):
                best = d
        if best is None:
            return None
        days_away = (best - ref).days
        if days_away > 45:
            return None
        return {"date": best.isoformat(), "days_away": int(days_away)}
    except Exception:
        return None


def detect_event_keywords(headlines: list[dict[str, str]]) -> list[str]:
    """Return unique deterministic event risk tags matched in fetched headlines."""
    flags: list[str] = []
    seen: set[str] = set()
    for h in headlines:
        txt = h.get("title", "")
        for pat, label in _EVENT_PATTERNS:
            if label not in seen and pat.search(txt):
                seen.add(label)
                flags.append(label)
    return flags


def build_event_brief(
    *,
    symbol: str,
    close: float,
    ret_252_pct: Optional[float] = None,
    rs_252_pct: Optional[float] = None,
    pct_from_high: Optional[float] = None,
    stop_risk_pct: Optional[float] = None,
    avg_value_cr: Optional[float] = None,
    ext_sma200_pct: Optional[float] = None,
    heavy_down_days_10d: int = 0,
    as_of: Optional[str] = None,
    use_llm: bool = True,
    news_fn: Optional[Callable[..., list[dict[str, str]]]] = None,
    earnings_fn: Optional[Callable[..., Optional[dict[str, Any]]]] = None,
    veto_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Build a JSON-serializable advisory Event Brief for one queued BUY order."""
    ref_date: Optional[dt.date] = None
    if as_of:
        try:
            ref_date = dt.date.fromisoformat(as_of[:10])
        except ValueError:
            ref_date = None

    headlines = (news_fn or fetch_news_headlines)(symbol)
    earnings = (earnings_fn or fetch_earnings_date)(symbol, today=ref_date)

    flags = detect_event_keywords(headlines)
    if earnings is not None and earnings["days_away"] <= 14:
        flags.append(f"Earnings in {earnings['days_away']}d ({earnings['date']})")
    if heavy_down_days_10d >= 2:
        flags.append(f"{heavy_down_days_10d} heavy down days (<= -4% in 10d)")
    if ext_sma200_pct is not None and ext_sma200_pct >= 60.0:
        flags.append(f"Extended +{ext_sma200_pct:.0f}% above SMA200")
    if stop_risk_pct is not None and stop_risk_pct >= 20.0:
        flags.append(f"Wide 4 ATR stop ({stop_risk_pct:.1f}%)")

    tape_flags: dict[str, Any] = {
        "ext_sma200_pct": round(ext_sma200_pct, 1) if ext_sma200_pct is not None else None,
        "heavy_down_days_10d": int(heavy_down_days_10d),
    }

    advisory_verdict = "REDUCE_SIZE" if flags else "APPROVE"
    confidence = "LOW"
    summary = ""
    earnings_backed = "unknown"
    model: Optional[str] = None
    llm_used = False

    if use_llm:
        try:
            fn = veto_fn or evaluate_candidate
            v = fn(
                symbol=symbol,
                close=close,
                ret_252_pct=ret_252_pct,
                rs_252_pct=rs_252_pct,
                pct_from_high=pct_from_high,
                stop_risk_pct=stop_risk_pct,
                avg_value_cr=avg_value_cr,
                headlines=headlines,
                earnings=earnings,
                tape_flags=tape_flags,
            )
            if v.get("llm_used"):
                advisory_verdict = str(v.get("verdict", advisory_verdict))
                confidence = str(v.get("confidence", "MEDIUM"))
                earnings_backed = str(v.get("earnings_backed", "unknown"))
                summary = str(v.get("summary", ""))
                model = v.get("model")
                llm_used = True
                for rf in v.get("risk_flags", []):
                    rf_s = str(rf).strip()
                    if rf_s and rf_s not in flags:
                        flags.append(rf_s)
        except Exception as exc:
            summary = f"Headlines checked (LLM unavailable: {type(exc).__name__})."

    if not summary:
        if flags:
            summary = f"Flagged: {', '.join(flags[:3])}. Review headlines before next open."
        elif headlines:
            summary = f"Scanned {len(headlines)} recent headlines — no obvious event/surveillance flags."
        else:
            summary = "No recent headlines or event flags found."

    return {
        "advisory_verdict": advisory_verdict,
        "confidence": confidence,
        "risk_flags": flags[:6],
        "summary": summary,
        "earnings": earnings,
        "earnings_backed": earnings_backed,
        "headlines": headlines[:5],
        "tape_flags": tape_flags,
        "model": model,
        "llm_used": llm_used,
    }
