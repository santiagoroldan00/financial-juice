"""Universe ingestion for S&P 500 and Nasdaq 100 constituents."""

from __future__ import annotations

import io
import logging
import sqlite3
from typing import Any

import requests

from src.db.repository import get_active_tickers, upsert_tickers

logger = logging.getLogger(__name__)

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NASDAQ100_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"
USER_AGENT = "financial-juice/1.0 (personal-research-app)"


def normalize_symbol(symbol: str) -> str:
    """Normalize ticker symbol for Tiingo/yfinance compatibility (e.g. BRK.B -> BRK-B)."""
    return symbol.strip().upper().replace(".", "-")


def _fetch_html(url: str, timeout: int = 15) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def fetch_sp500_constituents() -> list[dict[str, Any]]:
    """Fetch S&P 500 constituents from Wikipedia."""
    import pandas as pd

    html = _fetch_html(SP500_URL)
    tables = pd.read_html(io.StringIO(html))
    df = tables[0]
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        sym = normalize_symbol(str(row.get("Symbol", "")))
        if not sym:
            continue
        records.append(
            {
                "symbol": sym,
                "name": str(row.get("Security", "")).strip() or None,
                "sector": str(row.get("GICS Sector", "")).strip() or None,
                "industry": str(row.get("GICS Sub-Industry", "")).strip() or None,
                "active": 1,
            }
        )
    return records


def fetch_nasdaq100_constituents() -> list[dict[str, Any]]:
    """Fetch Nasdaq 100 constituents from Wikipedia."""
    import pandas as pd

    html = _fetch_html(NASDAQ100_URL)
    tables = pd.read_html(io.StringIO(html))
    target_df = None
    for tbl in tables:
        cols = {str(c).lower() for c in tbl.columns}
        if "ticker" in cols or "symbol" in cols:
            target_df = tbl
            break
    if target_df is None:
        return []

    sym_col = "Ticker" if "Ticker" in target_df.columns else "Symbol"
    name_col = "Company" if "Company" in target_df.columns else None
    sector_col = "ICB Industry" if "ICB Industry" in target_df.columns else None
    subsector_col = "ICB Subsector" if "ICB Subsector" in target_df.columns else None

    records: list[dict[str, Any]] = []
    for _, row in target_df.iterrows():
        sym = normalize_symbol(str(row.get(sym_col, "")))
        if not sym or sym == "NAN":
            continue
        records.append(
            {
                "symbol": sym,
                "name": str(row.get(name_col, "")).strip() if name_col else None,
                "sector": str(row.get(sector_col, "")).strip() if sector_col else None,
                "industry": str(row.get(subsector_col, "")).strip() if subsector_col else None,
                "active": 1,
            }
        )
    return records


def sync_universe(
    conn: sqlite3.Connection,
    config: dict[str, Any],
    force_refresh: bool = False,
) -> int:
    """Populate the tickers table with S&P 500 / Nasdaq 100 or fallback initial_tickers.

    Skips external HTTP requests if tickers are already populated unless force_refresh=True.
    Returns the number of newly upserted tickers (0 when skipped).
    """
    existing = get_active_tickers(conn)
    if existing and not force_refresh:
        logger.info("Universe already populated (%d active tickers); skipping fetch.", len(existing))
        return 0

    universe_cfg = config.get("universe", {})
    merged: dict[str, dict[str, Any]] = {}

    if universe_cfg.get("include_sp500", True):
        try:
            for item in fetch_sp500_constituents():
                merged[item["symbol"]] = item
        except Exception as exc:
            logger.warning("Failed to fetch S&P 500 constituents: %s", exc)

    if universe_cfg.get("include_nasdaq100", True):
        try:
            for item in fetch_nasdaq100_constituents():
                sym = item["symbol"]
                if sym not in merged:
                    merged[sym] = item
                else:
                    # Keep richer GICS metadata if already present from S&P 500
                    merged[sym]["name"] = merged[sym].get("name") or item.get("name")
                    merged[sym]["sector"] = merged[sym].get("sector") or item.get("sector")
                    merged[sym]["industry"] = merged[sym].get("industry") or item.get("industry")
        except Exception as exc:
            logger.warning("Failed to fetch Nasdaq 100 constituents: %s", exc)

    # Fallback / ensure initial_tickers are included
    for raw_sym in universe_cfg.get("initial_tickers", []):
        sym = normalize_symbol(str(raw_sym))
        if sym and sym not in merged:
            merged[sym] = {
                "symbol": sym,
                "name": None,
                "sector": None,
                "industry": None,
                "active": 1,
            }

    benchmark = universe_cfg.get("benchmark", "SPY")
    if benchmark:
        b_sym = normalize_symbol(str(benchmark))
        merged.setdefault(
            b_sym,
            {
                "symbol": b_sym,
                "name": "SPDR S&P 500 ETF Trust",
                "sector": "Benchmark",
                "industry": "ETF",
                "active": 1,
            },
        )

    written = upsert_tickers(conn, merged.values())
    logger.info("Universe synced: %d tickers upserted.", written)
    return written
