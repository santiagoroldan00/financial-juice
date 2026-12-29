"""SEC Form 13F-HR institutional portfolio ingestion via edgartools.

Tracks the latest Form 13F holdings of 3 iconic institutional investors:
1. Berkshire Hathaway (Warren Buffett) — CIK 0001067983
2. Gates Foundation Trust — CIK 0001166559
3. Pershing Square Capital Management (Bill Ackman) — CIK 0001336528

Aggregates multi-manager sub-rows by CUSIP/Ticker, computes portfolio weights (%),
resolves ticker symbols, caches in SQLite (`holdings_13f`), and optionally enriches
missing top holdings with Fair Value & Financial Health.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
import math
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from src.db.repository import (
    get_latest_holdings_13f,
    get_latest_valuations,
    get_prices_for_symbol,
    get_ticker_metadata,
    upsert_holdings_13f,
)
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.ingestion.fundamentals import ingest_fundamentals
from src.ingestion.prices import ingest_prices
from src.ingestion.rate_limiter import RateLimiter, get_env_var, load_env_file
from src.ingestion.universe import normalize_symbol
from src.models.valuation import compute_and_store_valuations

logger = logging.getLogger(__name__)

TRACKED_13F_FUNDS: dict[str, dict[str, str]] = {
    "berkshire": {
        "id": "berkshire",
        "name": "Berkshire Hathaway (Warren Buffett)",
        "cik": "0001067983",
        "manager": "Warren Buffett",
    },
    "gates": {
        "id": "gates",
        "name": "Gates Foundation Trust",
        "cik": "0001166559",
        "manager": "Bill & Melinda Gates Foundation",
    },
    "pershing": {
        "id": "pershing",
        "name": "Pershing Square (Bill Ackman)",
        "cik": "0001336528",
        "manager": "Bill Ackman",
    },
}

# Fallback CUSIP & issuer substring mappings when edgartools leaves Ticker blank
CUSIP_TO_TICKER: dict[str, str] = {
    "037833100": "AAPL",
    "025816109": "AXP",
    "060505104": "BAC",
    "191216100": "KO",
    "166764100": "CVX",
    "674599105": "OXY",
    "615369105": "MCO",
    "H1467J104": "CB",
    "500754106": "KHC",
    "594918104": "MSFT",
    "084670702": "BRK-B",
    "94106L109": "WM",
    "136375102": "CNI",
    "149123101": "CAT",
    "244199105": "DE",
    "931142103": "WMT",
    "278865100": "ECL",
    "02079K305": "GOOGL",
    "02079K107": "GOOGL",
    "023135106": "AMZN",
    "43300A203": "HLT",
    "169656105": "CMG",
    "76131D103": "QSR",
    "90353T100": "UBER",
    "11271J107": "BN",
    "92826C839": "V",
    "57636Q104": "MA",
    "172967424": "C",
    "501044101": "KR",
    "92343E102": "VRSN",
    "23918K108": "DVA",
    "30231G102": "XOM",
    "30303M102": "META",
    "67066G104": "NVDA",
}

ISSUER_NAME_HINTS: tuple[tuple[str, str], ...] = (
    ("APPLE INC", "AAPL"),
    ("AMERICAN EXPRESS", "AXP"),
    ("BANK AMERICA", "BAC"),
    ("BANK OF AMERICA", "BAC"),
    ("COCA COLA", "KO"),
    ("COCA-COLA", "KO"),
    ("CHEVRON", "CVX"),
    ("OCCIDENTAL PET", "OXY"),
    ("MOODYS", "MCO"),
    ("CHUBB", "CB"),
    ("KRAFT HEINZ", "KHC"),
    ("MICROSOFT", "MSFT"),
    ("BERKSHIRE HATHAWAY", "BRK-B"),
    ("WASTE MGMT", "WM"),
    ("WASTE MANAGEMENT", "WM"),
    ("CANADIAN NATL", "CNI"),
    ("CATERPILLAR", "CAT"),
    ("DEERE", "DE"),
    ("WALMART", "WMT"),
    ("ECOLAB", "ECL"),
    ("ALPHABET", "GOOGL"),
    ("AMAZON", "AMZN"),
    ("HILTON WORLDWIDE", "HLT"),
    ("CHIPOTLE", "CMG"),
    ("RESTAURANT BRANDS", "QSR"),
    ("UBER TECH", "UBER"),
    ("BROOKFIELD CORP", "BN"),
    ("VISA INC", "V"),
    ("MASTERCARD", "MA"),
    ("CITIGROUP", "C"),
    ("KROGER", "KR"),
    ("VERISIGN", "VRSN"),
    ("DAVITA", "DVA"),
    ("NIKE INC", "NKE"),
    ("FEDEX", "FDX"),
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def resolve_holding_symbol(
    raw_ticker: str | None,
    cusip: str | None,
    issuer_name: str,
    known_tickers_by_name: dict[str, str] | None = None,
) -> str | None:
    """Resolve a clean equity ticker symbol from edgartools Ticker, CUSIP, or issuer name."""
    if raw_ticker:
        cleaned = str(raw_ticker).strip().upper()
        if cleaned and cleaned not in ("NONE", "NAN", "NULL", "<NA>"):
            norm = normalize_symbol(cleaned)
            if norm == "GOOG":
                return "GOOGL"
            return norm

    if cusip:
        c_clean = str(cusip).strip().upper()
        if c_clean in CUSIP_TO_TICKER:
            return CUSIP_TO_TICKER[c_clean]

    upper_issuer = issuer_name.strip().upper()
    for prefix, sym in ISSUER_NAME_HINTS:
        if prefix in upper_issuer:
            return sym

    if known_tickers_by_name:
        for name_key, sym in known_tickers_by_name.items():
            if name_key and name_key in upper_issuer:
                return sym

    return None


def _find_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {str(c).lower(): str(c) for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _extract_raw_rows_from_13f_obj(filing: Any) -> list[dict[str, Any]]:
    """Extract raw holding rows from edgartools ThirteenF object (or XML fallback)."""
    obj = None
    try:
        obj = filing.obj()
    except Exception as exc:
        logger.debug("filing.obj() failed on 13F: %s", exc)

    df = None
    if obj is not None:
        for attr in ("infotable", "holdings"):
            cand = getattr(obj, attr, None)
            if cand is not None and not getattr(cand, "empty", True):
                df = cand
                break

    if df is not None:
        cols = [str(c) for c in df.columns]
        issuer_col = _find_col(cols, ("Issuer", "nameOfIssuer", "Company", "issuer_name"))
        value_col = _find_col(cols, ("Value", "value", "MarketValue"))
        shares_col = _find_col(cols, ("SharesPrnAmount", "Shares", "sshPrnamt", "shares"))
        cusip_col = _find_col(cols, ("Cusip", "cusip"))
        ticker_col = _find_col(cols, ("Ticker", "ticker", "Symbol"))
        putcall_col = _find_col(cols, ("PutCall", "putCall", "put_call"))

        if issuer_col and value_col:
            out: list[dict[str, Any]] = []
            for _, row in df.iterrows():
                if putcall_col:
                    pc = str(row.get(putcall_col) or "").strip().upper()
                    if pc in ("PUT", "CALL"):
                        continue
                val = _safe_float(row.get(value_col))
                if val is None or val <= 0:
                    continue
                out.append(
                    {
                        "issuer_name": str(row.get(issuer_col) or "Unknown").strip(),
                        "cusip": str(row.get(cusip_col) or "").strip() if cusip_col else None,
                        "ticker": str(row.get(ticker_col) or "").strip() if ticker_col else None,
                        "value": val,
                        "shares": _safe_float(row.get(shares_col)) if shares_col else None,
                    }
                )
            if out:
                return out

    # Fallback: parse informationTable XML attachment directly
    try:
        for att in getattr(filing, "attachments", []) or []:
            doc_name = str(getattr(att, "document", "") or "").lower()
            doc_type = str(getattr(att, "document_type", "") or "").lower()
            if "xml" not in doc_name and "information" not in doc_type and "info" not in doc_name:
                continue
            xml_content = att.download() if callable(getattr(att, "download", None)) else getattr(att, "content", None)
            if not xml_content:
                continue
            if isinstance(xml_content, bytes):
                xml_text = xml_content.decode("utf-8", errors="ignore")
            else:
                xml_text = str(xml_content)
            parsed = parse_13f_xml_infotable(xml_text)
            if parsed:
                return parsed
    except Exception as exc:
        logger.debug("XML fallback failed on 13F: %s", exc)

    return []


def parse_13f_xml_infotable(xml_text: str) -> list[dict[str, Any]]:
    """Parse SEC Form 13F XML informationTable directly."""
    root = ET.fromstring(xml_text)
    rows: list[dict[str, Any]] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag != "infotable":
            continue
        fields: dict[str, str] = {}
        for child in elem.iter():
            ctag = child.tag.split("}")[-1].lower()
            if child.text and child.text.strip():
                fields[ctag] = child.text.strip()
        if fields.get("putcall", "").upper() in ("PUT", "CALL"):
            continue
        val = _safe_float(fields.get("value"))
        if not val or val <= 0:
            continue
        rows.append(
            {
                "issuer_name": fields.get("nameofissuer", "Unknown"),
                "cusip": fields.get("cusip"),
                "ticker": None,
                "value": val,
                "shares": _safe_float(fields.get("sshprnamt")),
            }
        )
    return rows


def aggregate_and_rank_13f_rows(
    raw_rows: list[dict[str, Any]],
    known_tickers_by_name: dict[str, str] | None = None,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Consolidate multi-manager sub-rows by symbol/CUSIP and compute exact portfolio weights (%)."""
    grouped: dict[str, dict[str, Any]] = {}

    for r in raw_rows:
        val = _safe_float(r.get("value"))
        if val is None or val <= 0:
            continue
        issuer = str(r.get("issuer_name") or "Unknown").strip()
        cusip = (str(r.get("cusip") or "").strip() or None)
        sym = resolve_holding_symbol(r.get("ticker"), cusip, issuer, known_tickers_by_name)

        # Group by resolved symbol first (combines GOOG + GOOGL or multi-manager AAPL rows), else CUSIP, else issuer
        group_key = sym or cusip or issuer.upper()
        if group_key not in grouped:
            grouped[group_key] = {
                "symbol": sym,
                "issuer_name": issuer,
                "cusip": cusip,
                "value_usd": 0.0,
                "shares": 0.0,
            }
        grouped[group_key]["value_usd"] += val
        sh = _safe_float(r.get("shares"))
        if sh is not None and sh > 0:
            grouped[group_key]["shares"] += sh

    total_value = sum(item["value_usd"] for item in grouped.values())
    if total_value <= 0:
        return []

    ordered = sorted(grouped.values(), key=lambda x: x["value_usd"], reverse=True)
    ranked: list[dict[str, Any]] = []
    for idx, item in enumerate(ordered[:top_n], start=1):
        weight_pct = (item["value_usd"] / total_value) * 100.0
        ranked.append(
            {
                "rank": idx,
                "symbol": item["symbol"],
                "issuer_name": item["issuer_name"],
                "cusip": item["cusip"],
                "value_usd": round(item["value_usd"], 2),
                "shares": round(item["shares"], 2) if item["shares"] > 0 else None,
                "weight_pct": round(weight_pct, 2),
            }
        )
    return ranked


def ingest_13f_portfolios(
    conn: sqlite3.Connection,
    config: dict[str, Any],
    top_n: int = 15,
    force_refresh: bool = False,
    value_missing_holdings: bool = True,
) -> dict[str, Any]:
    """Fetch latest Form 13F-HR for Berkshire Hathaway + 2 funds, store in SQLite, and value top holdings."""
    sec_identity = get_env_var("SEC_USER_AGENT")
    if not sec_identity:
        logger.warning("SEC_USER_AGENT not configured; skipping 13F ingestion.")
        return {"funds_updated": 0, "holdings_written": 0}

    from edgar import Company, set_identity

    set_identity(sec_identity)
    rate_cfg = config.get("ingestion", {}).get("rate_limits", {})
    sec_limiter = RateLimiter(min(float(rate_cfg.get("sec_edgar_rps", 10)), 10.0))

    meta = get_ticker_metadata(conn)
    known_by_name = {
        str(v["name"]).upper().split()[0]: sym
        for sym, v in meta.items()
        if v.get("name") and len(str(v["name"]).split()[0]) >= 5
    }

    now_iso = datetime.now(timezone.utc).isoformat()
    funds_updated = 0
    holdings_written = 0
    discovered_symbols: set[str] = set()

    for fund_id, fmeta in TRACKED_13F_FUNDS.items():
        existing = get_latest_holdings_13f(conn, fund_id)
        if existing and not force_refresh:
            logger.info("13F already cached for %s (%s); skipping.", fmeta["name"], existing[0]["filing_date"])
            for row in existing[:8]:
                if row.get("symbol"):
                    discovered_symbols.add(row["symbol"])
            continue

        sec_limiter.wait()
        try:
            filings = Company(fmeta["cik"]).get_filings(form="13F-HR")
            latest = filings.latest(1) if filings is not None and len(filings) > 0 else None
        except Exception as exc:
            logger.warning("Failed to fetch 13F-HR for %s: %s", fmeta["name"], exc)
            continue

        if latest is None:
            continue

        filing_date = str(getattr(latest, "filing_date", "") or "")[:10]
        period_end = str(
            getattr(latest, "period_of_report", None)
            or getattr(latest, "report_date", None)
            or filing_date
        )[:10]

        sec_limiter.wait()
        raw_rows = _extract_raw_rows_from_13f_obj(latest)
        ranked = aggregate_and_rank_13f_rows(raw_rows, known_by_name, top_n=top_n)
        if not ranked:
            logger.warning("No equity rows extracted from 13F-HR for %s.", fmeta["name"])
            continue

        db_rows = [
            {
                **r,
                "fund_name": fmeta["name"],
                "cik": fmeta["cik"],
                "period_end": period_end,
                "updated_at": now_iso,
            }
            for r in ranked
        ]
        written = upsert_holdings_13f(conn, fund_id, filing_date, db_rows)
        holdings_written += written
        funds_updated += 1

        for r in ranked[:8]:
            if r.get("symbol"):
                discovered_symbols.add(r["symbol"])

    # Optionally enrich top 13F holdings missing from `valuations` so the cross-table is complete
    if value_missing_holdings and discovered_symbols:
        already_valued = {
            r["symbol"] for r in get_latest_valuations(conn, symbols=discovered_symbols)
        }
        missing_vals = sorted(s for s in discovered_symbols if s not in already_valued)
        if missing_vals:
            logger.info("Enriching Fair Value & Health for %d 13F holdings: %s", len(missing_vals), ", ".join(missing_vals))
            missing_px = [s for s in missing_vals if not get_prices_for_symbol(conn, s)]
            if missing_px:
                ingest_prices(conn, missing_px, config)
            ingest_fundamentals(conn, missing_vals, config, max_filings_per_symbol=5, force_refresh=False)
            compute_and_store_valuations(conn, missing_vals, config, fetch_yfinance=True)

    return {"funds_updated": funds_updated, "holdings_written": holdings_written}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and cache latest Form 13F portfolios (Berkshire + 2 funds) and cross with Fair Value."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--force", action="store_true", help="Force re-downloading latest 13F-HR filings.")
    parser.add_argument("--no-enrich", action="store_true", help="Skip computing Fair Value for missing 13F stocks.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    load_env_file()
    config = load_config(args.config)
    db_path = init_db(config["database"]["path"])

    with get_connection(db_path) as conn:
        stats = ingest_13f_portfolios(
            conn,
            config,
            top_n=args.top_n,
            force_refresh=args.force,
            value_missing_holdings=not args.no_enrich,
        )
        logger.info("13F Ingestion Summary: %s", stats)

        val_map = {r["symbol"]: r for r in get_latest_valuations(conn)}
        for fund_id, fmeta in TRACKED_13F_FUNDS.items():
            rows = get_latest_holdings_13f(conn, fund_id)
            if not rows:
                continue
            print(f"\n=== {fmeta['name']} (Filing: {rows[0]['filing_date']} | Corte: {rows[0]['period_end']}) ===")
            for r in rows[:10]:
                sym = r["symbol"] or "---"
                v = val_map.get(sym)
                fv_str = (
                    f"VF ${v['fair_value']:,.2f} ({v['fair_value_upside_pct']:+.1f}%)"
                    if v and v.get("fair_value") is not None
                    else "VF N/A"
                )
                hlth_str = (
                    f"Salud {v['health_score']:.2f}/5 ({v['health_label']})"
                    if v and v.get("health_score") is not None
                    else "Salud N/A"
                )
                print(
                    f"  #{r['rank']:<2} {sym:<6} | {r['issuer_name'][:28]:<28} | "
                    f"Peso: {r['weight_pct']:>5.2f}% | {fv_str:<22} | {hlth_str}"
                )

    return 0


if __name__ == "__main__":
    sys.exit(main())
