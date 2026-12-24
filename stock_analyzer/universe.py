"""Universe management: Nifty 200 + custom mid/small cap extras."""

from __future__ import annotations

import argparse
import csv
import io
import urllib.request
from pathlib import Path

from .data import ROOT_DIR, normalize_symbol

DEFAULT_UNIVERSE_30 = ROOT_DIR / "universe.txt"
NIFTY200_PATH = ROOT_DIR / "universe_nifty200.txt"
TOTALMARKET_PATH = ROOT_DIR / "universe_totalmarket.txt"
EXTRAS_PATH = ROOT_DIR / "universe_extras.txt"

NIFTY200_CSV_URLS = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty200list.csv",
)
TOTALMARKET_CSV_URLS = (
    "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
    "https://archives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
)


def _read_symbols(path: Path) -> list[str]:
    if not path.exists():
        return []
    out: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s and not s.startswith("#"):
            out.append(normalize_symbol(s))
    return out


def _dedupe(syms: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in syms:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def load_universe(name: str = "nifty200", include_extras: bool = True) -> tuple[list[str], str]:
    """Load normalized symbol list for 'totalmarket', 'nifty200', or 'default30'."""
    extras = _read_symbols(EXTRAS_PATH) if include_extras else []
    if name == "default30":
        return _dedupe(_read_symbols(DEFAULT_UNIVERSE_30) + extras), "universe.txt"
    if name == "totalmarket":
        if TOTALMARKET_PATH.exists():
            return _dedupe(_read_symbols(TOTALMARKET_PATH) + extras), "universe_totalmarket.txt"
        if NIFTY200_PATH.exists():
            return _dedupe(_read_symbols(NIFTY200_PATH) + extras), "universe_nifty200.txt (fallback: Total Market not fetched yet)"
        return _dedupe(_read_symbols(DEFAULT_UNIVERSE_30) + extras), "universe.txt (fallback)"
    if NIFTY200_PATH.exists():
        return _dedupe(_read_symbols(NIFTY200_PATH) + extras), "universe_nifty200.txt"
    return _dedupe(_read_symbols(DEFAULT_UNIVERSE_30) + extras), "universe.txt (fallback: Nifty 200 not fetched yet)"


def list_universes() -> list[dict[str, object]]:
    extras = _read_symbols(EXTRAS_PATH)
    tm_exists = TOTALMARKET_PATH.exists()
    tm_count = len(_dedupe(_read_symbols(TOTALMARKET_PATH) + extras)) if tm_exists else 0
    n200_exists = NIFTY200_PATH.exists()
    n200_count = len(_dedupe(_read_symbols(NIFTY200_PATH) + extras)) if n200_exists else 0
    d30_count = len(_dedupe(_read_symbols(DEFAULT_UNIVERSE_30) + extras))
    return [
        {
            "key": "totalmarket",
            "label": f"Nifty Total Market + Extras ({tm_count})" if tm_exists else "Nifty Total Market 750 (not fetched yet)",
            "count": tm_count,
            "available": tm_exists,
        },
        {
            "key": "nifty200",
            "label": f"Nifty 200 + Extras ({n200_count})" if n200_exists else "Nifty 200 (not fetched yet)",
            "count": n200_count,
            "available": n200_exists,
        },
        {
            "key": "default30",
            "label": f"30-Stock List + Extras ({d30_count})",
            "count": d30_count,
            "available": DEFAULT_UNIVERSE_30.exists(),
        },
    ]


def is_universe_stale(path: Path = TOTALMARKET_PATH, max_age_days: float = 7.0) -> bool:
    """Return True if the universe file is missing or older than `max_age_days`."""
    import time

    if not path.exists():
        return True
    age_days = (time.time() - path.stat().st_mtime) / 86400.0
    return age_days >= max_age_days


def _fetch_nse_csv(urls: tuple[str, ...], out_path: Path, min_count: int, label: str) -> list[str]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
        "Accept": "text/csv,*/*;q=0.8",
    }
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                text = resp.read().decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text))
            syms: list[str] = []
            for row in reader:
                sym = (row.get("Symbol") or row.get("SYMBOL") or "").strip().upper()
                if sym and sym != "DUMMY":
                    syms.append(sym)
            if len(syms) >= min_count:
                out_path.write_text("\n".join(syms) + "\n", encoding="utf-8")
                return syms
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not fetch {label} CSV from NSE: {last_err}")


def fetch_nifty200_symbols(out_path: Path = NIFTY200_PATH) -> list[str]:
    """Download official NSE Nifty 200 constituents CSV and save bare NSE symbols."""
    return _fetch_nse_csv(NIFTY200_CSV_URLS, out_path, min_count=150, label="Nifty 200")


def fetch_totalmarket_symbols(out_path: Path = TOTALMARKET_PATH) -> list[str]:
    """Download official NSE Nifty Total Market (750) constituents CSV and save bare NSE symbols."""
    return _fetch_nse_csv(TOTALMARKET_CSV_URLS, out_path, min_count=600, label="Nifty Total Market")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage NSE universes (Total Market 750 / Nifty 200 + extras).")
    parser.add_argument("--fetch-nifty200", action="store_true", help="Download official NSE Nifty 200 CSV")
    parser.add_argument("--fetch-totalmarket", action="store_true", help="Download official NSE Nifty Total Market (750) CSV")
    args = parser.parse_args(argv)
    if args.fetch_nifty200:
        syms = fetch_nifty200_symbols()
        extras = _read_symbols(EXTRAS_PATH)
        print(f"Saved {len(syms)} Nifty 200 symbols to {NIFTY200_PATH.name} (+ {len(extras)} extras in {EXTRAS_PATH.name})")
        return 0
    if args.fetch_totalmarket:
        syms = fetch_totalmarket_symbols()
        extras = _read_symbols(EXTRAS_PATH)
        print(f"Saved {len(syms)} Nifty Total Market symbols to {TOTALMARKET_PATH.name} (+ {len(extras)} extras in {EXTRAS_PATH.name})")
        return 0
    for u in list_universes():
        print(u)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
