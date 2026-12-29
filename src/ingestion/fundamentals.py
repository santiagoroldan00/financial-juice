"""Incremental SEC EDGAR fundamentals ingestion via edgartools.

Strictly enforces look-ahead bias prevention: every record is keyed by its
official SEC `filing_date`, never by `period_end`.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Iterable

from src.db.repository import get_latest_fundamental_filing_date, upsert_fundamentals
from src.ingestion.rate_limiter import RateLimiter, get_env_var, retry_with_backoff

logger = logging.getLogger(__name__)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
        return None if f != f else f  # guard against NaN
    except (TypeError, ValueError):
        return None


def _extract_line_item(df: Any, candidates: tuple[str, ...]) -> float | None:
    """Extract the most recent numeric value matching any candidate label/concept."""
    if df is None or getattr(df, "empty", True):
        return None

    try:
        # edgartools statements often expose a DataFrame with 'label' / 'concept' and date columns
        text_cols = [c for c in ("label", "concept", "standard_concept") if c in df.columns]
        numeric_cols = [
            c
            for c in df.columns
            if c not in text_cols and str(c) not in ("level", "abstract", "dimension")
        ]
        if not text_cols or not numeric_cols:
            return None

        val_col = numeric_cols[0]
        for candidate in candidates:
            cand_lower = candidate.lower()
            for col in text_cols:
                mask = df[col].astype(str).str.lower().str.contains(cand_lower, na=False, regex=False)
                matches = df.loc[mask, val_col].dropna()
                if not matches.empty:
                    val = _safe_float(matches.iloc[0])
                    if val is not None:
                        return val
    except Exception:
        return None
    return None


def _extract_metrics_from_filing(symbol: str, filing: Any) -> dict[str, Any] | None:
    """Extract fundamental metrics from a single 10-K or 10-Q filing."""
    filing_date = str(getattr(filing, "filing_date", "") or "")[:10]
    period_end = str(
        getattr(filing, "period_of_report", None)
        or getattr(filing, "report_date", None)
        or ""
    )[:10]

    if not filing_date or not period_end:
        return None

    xbrl = None
    try:
        xbrl = filing.xbrl()
    except Exception:
        xbrl = None

    if xbrl is None:
        return None

    statements = getattr(xbrl, "statements", None)
    if statements is None:
        return None

    inc_df = None
    bs_df = None
    cf_df = None

    try:
        inc_stmt = statements.income_statement()
        inc_df = inc_stmt.to_dataframe() if inc_stmt is not None else None
    except Exception:
        pass
    try:
        bs_stmt = statements.balance_sheet()
        bs_df = bs_stmt.to_dataframe() if bs_stmt is not None else None
    except Exception:
        pass
    try:
        cf_stmt = statements.cashflow_statement()
        cf_df = cf_stmt.to_dataframe() if cf_stmt is not None else None
    except Exception:
        pass

    revenue = _extract_line_item(inc_df, ("revenues", "revenue", "sales"))
    net_income = _extract_line_item(inc_df, ("net income", "netincome", "profitloss"))
    operating_income = _extract_line_item(
        inc_df, ("operating income", "operatingincomeloss")
    )
    da = _extract_line_item(
        cf_df, ("depreciation", "depreciationdepletionandamortization")
    )
    ebitda = (
        operating_income + abs(da)
        if operating_income is not None and da is not None
        else operating_income
    )

    ocf = _extract_line_item(
        cf_df,
        (
            "operating activities",
            "netcashprovidedbyusedinoperatingactivities",
        ),
    )
    capex = _extract_line_item(
        cf_df,
        (
            "property, plant and equipment",
            "capital expenditures",
            "paymentstoacquirepropertyplantandequipment",
        ),
    )
    fcf = (ocf - abs(capex)) if (ocf is not None and capex is not None) else ocf

    cash = _extract_line_item(
        bs_df, ("cash and cash equivalents", "cashandcashequivalentsatcarryingvalue")
    )
    long_debt = _extract_line_item(bs_df, ("long-term debt", "longtermdebt"))
    short_debt = _extract_line_item(bs_df, ("short-term debt", "debtcurrent"))
    total_debt: float | None = None
    if long_debt is not None or short_debt is not None:
        total_debt = (long_debt or 0.0) + (short_debt or 0.0)

    equity = _extract_line_item(
        bs_df, ("stockholders' equity", "stockholdersequity")
    )
    roe = (net_income / equity) if (net_income is not None and equity and equity > 0) else None

    invested_capital = None
    if equity is not None and total_debt is not None:
        invested_capital = equity + total_debt - (cash or 0.0)
    roic = (
        (operating_income * 0.79 / invested_capital)
        if (operating_income is not None and invested_capital and invested_capital > 0)
        else None
    )

    return {
        "symbol": symbol,
        "filing_date": filing_date,
        "period_end": period_end,
        "revenue": revenue,
        "net_income": net_income,
        "fcf": fcf,
        "total_debt": total_debt,
        "cash": cash,
        "ebitda": ebitda,
        "roe": roe,
        "roic": roic,
        "pe_ratio": None,
    }


def ingest_fundamentals(
    conn: sqlite3.Connection,
    symbols: Iterable[str],
    config: dict[str, Any],
    max_filings_per_symbol: int = 12,
) -> dict[str, int]:
    """Incrementally fetch 10-K/10-Q fundamentals from SEC EDGAR respecting filing_date.

    Returns a summary dict with 'symbols_updated', 'symbols_skipped', and 'rows_written'.
    """
    sec_identity = get_env_var("SEC_USER_AGENT")
    if not sec_identity:
        logger.warning("SEC_USER_AGENT is not configured; skipping fundamentals ingestion.")
        return {"symbols_updated": 0, "symbols_skipped": 0, "rows_written": 0}

    from edgar import Company, set_identity

    set_identity(sec_identity)

    ingestion_cfg = config.get("ingestion", {})
    rate_cfg = ingestion_cfg.get("rate_limits", {})
    retry_cfg = ingestion_cfg.get("retry", {})

    sec_limiter = RateLimiter(min(float(rate_cfg.get("sec_edgar_rps", 10)), 10.0))
    max_attempts = int(retry_cfg.get("max_attempts", 3))
    backoff_seconds = float(retry_cfg.get("backoff_seconds", 2.0))

    symbols_updated = 0
    symbols_skipped = 0
    rows_written = 0

    for symbol in symbols:
        if symbol.startswith("^") or symbol in ("SPY", "QQQ"):
            symbols_skipped += 1
            continue

        latest_filing_date = get_latest_fundamental_filing_date(conn, symbol)

        try:
            filings = retry_with_backoff(
                lambda s=symbol: Company(s.replace("-", ".")).get_filings(
                    form=["10-K", "10-Q"]
                ),
                max_attempts=max_attempts,
                backoff_seconds=backoff_seconds,
                rate_limiter=sec_limiter,
                label=f"EDGAR({symbol})",
            )
        except Exception as exc:
            logger.warning("Failed to list SEC filings for %s: %s", symbol, exc)
            continue

        if filings is None:
            symbols_skipped += 1
            continue

        recent_filings = filings.head(max_filings_per_symbol)
        rows: list[dict[str, Any]] = []

        for filing in recent_filings:
            f_date = str(getattr(filing, "filing_date", "") or "")[:10]
            if not f_date:
                continue
            # Filings are ordered newest-first; stop once we reach already-stored filings
            if latest_filing_date is not None and f_date <= latest_filing_date:
                break

            try:
                record = retry_with_backoff(
                    lambda fl=filing, sym=symbol: _extract_metrics_from_filing(sym, fl),
                    max_attempts=max_attempts,
                    backoff_seconds=backoff_seconds,
                    rate_limiter=sec_limiter,
                    label=f"EDGAR-XBRL({symbol},{f_date})",
                )
            except Exception as exc:
                logger.debug("Skipping filing %s (%s): %s", symbol, f_date, exc)
                continue

            if record is not None:
                rows.append(record)

        if rows:
            written = upsert_fundamentals(conn, rows)
            rows_written += written
            symbols_updated += 1
        else:
            symbols_skipped += 1

    return {
        "symbols_updated": symbols_updated,
        "symbols_skipped": symbols_skipped,
        "rows_written": rows_written,
    }
