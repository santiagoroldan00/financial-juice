"""Incremental SEC EDGAR fundamentals ingestion via edgartools.

Strictly enforces:
1. Zero look-ahead bias: every record is keyed by its official SEC `filing_date`.
2. Strict annual (10-K) separation: annual metrics and CAGRs never mix 10-Q with 10-K.
"""

from __future__ import annotations

from datetime import date
import logging
import math
import re
import sqlite3
from typing import Any, Iterable

from src.db.repository import (
    get_annual_fundamentals_as_of,
    get_latest_fundamental_filing_date,
    upsert_fundamentals,
)
from src.ingestion.rate_limiter import RateLimiter, get_env_var, retry_with_backoff

logger = logging.getLogger(__name__)

_DATE_COL_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pick_value_column(df: Any, text_cols: list[str]) -> Any | None:
    """Select the most recent reporting period column from an edgartools statement DataFrame."""
    meta_cols = {
        *text_cols,
        "level",
        "abstract",
        "dimension",
        "balance",
        "weight",
        "preferred_sign",
        "parent_concept",
        "parent_abstract_concept",
        "units",
        "period_type",
    }
    candidates = [c for c in df.columns if str(c) not in meta_cols]
    if not candidates:
        return None

    date_cols = [c for c in candidates if _DATE_COL_RE.match(str(c))]
    if date_cols:
        # Sort YYYY-MM-DD descending to ensure we pick the primary (newest) fiscal period of the 10-K
        return sorted(date_cols, key=lambda col: str(col), reverse=True)[0]
    return candidates[0]


def _extract_line_item(
    df: Any,
    candidates: tuple[str, ...],
    min_abs: float | None = None,
    max_abs: float | None = None,
) -> float | None:
    """Extract the primary consolidated numeric value matching any candidate concept or label."""
    if df is None or getattr(df, "empty", True):
        return None

    try:
        # Order concept columns before label so exact us-gaap tags match before fuzzy text labels
        text_cols = [c for c in ("concept", "standard_concept", "label") if c in df.columns]
        if not text_cols:
            return None

        val_col = _pick_value_column(df, text_cols)
        if val_col is None:
            return None

        # Prefer non-dimensional, non-abstract consolidated rows first
        work_dfs = [df]
        if "dimension" in df.columns:
            non_dim_mask = ~df["dimension"].fillna(False).astype(bool)
            non_dim_df = df.loc[non_dim_mask]
            if not non_dim_df.empty:
                work_dfs = [non_dim_df, df]

        for sub_df in work_dfs:
            for candidate in candidates:
                cand_lower = candidate.lower()
                for col in text_cols:
                    col_series = sub_df[col].astype(str).str.lower()
                    # Try exact end/tag match first for us-gaap concepts, then substring match
                    if cand_lower.startswith("us-gaap_"):
                        tag_tail = cand_lower.replace("us-gaap_", "")
                        exact_mask = (
                            (col_series == cand_lower)
                            | (col_series == f"us-gaap:{tag_tail}")
                            | col_series.str.endswith(f"_{tag_tail}")
                            | col_series.str.endswith(f":{tag_tail}")
                        )
                        matches = sub_df.loc[exact_mask, val_col].dropna()
                    else:
                        mask = col_series.str.contains(cand_lower, na=False, regex=False)
                        matches = sub_df.loc[mask, val_col].dropna()

                    for raw_val in matches:
                        val = _safe_float(raw_val)
                        if val is None:
                            continue
                        if min_abs is not None and abs(val) < min_abs:
                            continue
                        if max_abs is not None and abs(val) > max_abs:
                            continue
                        return val
    except Exception:
        return None
    return None


def _get_cash_flow_dataframe(statements: Any) -> Any | None:
    """Resolve cash flow statement across edgartools versions (cash_flow_statement vs cashflow_statement)."""
    for method_name in ("cash_flow_statement", "cashflow_statement"):
        fn = getattr(statements, method_name, None)
        if callable(fn):
            try:
                stmt = fn()
                if stmt is not None:
                    return stmt.to_dataframe()
            except Exception:
                continue
    return None


def _normalize_form(raw_form: str) -> str:
    clean = raw_form.strip().upper()
    if clean.startswith("10-K"):
        return "10-K"
    if clean.startswith("10-Q"):
        return "10-Q"
    return clean or "10-K"


def _extract_metrics_from_filing(symbol: str, filing: Any) -> dict[str, Any] | None:
    """Extract fundamental metrics from a single SEC filing."""
    filing_date = str(getattr(filing, "filing_date", "") or "")[:10]
    period_end = str(
        getattr(filing, "period_of_report", None)
        or getattr(filing, "report_date", None)
        or ""
    )[:10]
    form = _normalize_form(str(getattr(filing, "form", "10-K") or "10-K"))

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
    cf_df = _get_cash_flow_dataframe(statements)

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

    revenue = _extract_line_item(
        inc_df,
        (
            "us-gaap_revenues",
            "us-gaap_revenuefromcontractwithcustomerexcludingassessedtax",
            "us-gaap_salesrevenuenet",
            "us-gaap_revenuesnetofinterestexpense",
            "total net sales",
            "total revenues",
            "total revenue",
            "net revenues",
            "revenues",
            "revenue",
            "sales",
        ),
    )
    operating_income = _extract_line_item(
        inc_df,
        (
            "us-gaap_operatingincomeloss",
            "operating income",
            "income from operations",
            "operating profit",
        ),
    )
    net_income = _extract_line_item(
        inc_df,
        (
            "us-gaap_netincomeloss",
            "us-gaap_profitloss",
            "net income",
            "net earnings",
        ),
    )

    da_candidates = (
        "us-gaap_depreciationdepletionandamortization",
        "us-gaap_depreciationandamortization",
        "us-gaap_depreciation",
        "depreciation and amortization",
        "depreciation, amortization",
        "depreciation",
    )
    da = _extract_line_item(cf_df, da_candidates)
    if da is None:
        da = _extract_line_item(inc_df, da_candidates)

    ebitda = (
        operating_income + abs(da)
        if operating_income is not None and da is not None
        else operating_income
    )

    ocf = _extract_line_item(
        cf_df,
        (
            "us-gaap_netcashprovidedbyusedinoperatingactivities",
            "us-gaap_netcashprovidedbyusedinoperatingactivitiescontinuingoperations",
            "cash generated by operating activities",
            "net cash provided by operating activities",
            "operating activities",
        ),
    )
    capex = _extract_line_item(
        cf_df,
        (
            "us-gaap_paymentstoacquirepropertyplantandequipment",
            "us-gaap_paymentstoacquireproductiveassets",
            "payments to acquire property, plant",
            "purchases of property and equipment",
            "additions to property, plant",
            "capital expenditures",
            "property, plant and equipment",
        ),
    )
    fcf = (ocf - abs(capex)) if (ocf is not None and capex is not None) else ocf

    cash = _extract_line_item(
        bs_df,
        (
            "us-gaap_cashcashequivalentsandshortterminvestments",
            "us-gaap_cashandcashequivalentsatcarryingvalue",
            "cash, cash equivalents and marketable securities",
            "cash and cash equivalents",
        ),
    )

    combined_debt = _extract_line_item(
        bs_df,
        ("us-gaap_debtlongtermandshorttermcombinedamount",),
    )
    if combined_debt is not None:
        total_debt: float | None = combined_debt
    else:
        long_debt = _extract_line_item(
            bs_df,
            (
                "us-gaap_longtermdebtnoncurrent",
                "us-gaap_longtermdebtandcapitalleaseobligations",
                "us-gaap_longtermdebt",
                "long-term debt",
                "term debt",
            ),
        )
        short_debt = _extract_line_item(
            bs_df,
            (
                "us-gaap_longtermdebtcurrent",
                "us-gaap_debtcurrent",
                "us-gaap_shorttermborrowings",
                "us-gaap_commercialpaper",
                "short-term debt",
                "commercial paper",
            ),
        )
        total_debt = (
            (long_debt or 0.0) + (short_debt or 0.0)
            if (long_debt is not None or short_debt is not None)
            else None
        )

    equity = _extract_line_item(
        bs_df,
        (
            "us-gaap_stockholdersequity",
            "us-gaap_stockholdersequityincludingportionattributabletononcontrollinginterest",
            "total stockholders' equity",
            "total shareholders' equity",
            "stockholders' equity",
            "shareholders' equity",
        ),
    )

    eps = _extract_line_item(
        inc_df,
        (
            "us-gaap_earningspersharediluted",
            "us-gaap_earningspersharebasic",
            "diluted earnings per share",
            "diluted (in dollars per share)",
        ),
        min_abs=0.001,
        max_abs=100_000.0,
    )
    raw_shares = _extract_line_item(
        inc_df,
        (
            "us-gaap_weightedaveragenumberofdilutedsharesoutstanding",
            "us-gaap_weightedaveragenumberofsharesoutstandingbasic",
        ),
        min_abs=1.0,
    )
    if raw_shares is None:
        raw_shares = _extract_line_item(
            bs_df,
            ("us-gaap_commonstocksharesoutstanding",),
            min_abs=1.0,
        )

    shares_outstanding: float | None = None
    if net_income is not None and eps is not None and abs(eps) > 0.01 and (net_income * eps) > 0:
        implied_shares = abs(net_income / eps)
        if raw_shares is None:
            shares_outstanding = implied_shares
        else:
            # Handle filers reporting share counts in thousands or millions
            ratio = implied_shares / raw_shares if raw_shares > 0 else 1.0
            if 500.0 <= ratio <= 2_000.0:
                shares_outstanding = raw_shares * 1_000.0
            elif 500_000.0 <= ratio <= 2_000_000.0:
                shares_outstanding = raw_shares * 1_000_000.0
            elif 0.5 <= ratio <= 2.0:
                shares_outstanding = raw_shares
            else:
                shares_outstanding = implied_shares
    elif raw_shares is not None:
        shares_outstanding = raw_shares * 1_000_000.0 if (raw_shares < 100_000 and (revenue or 0) > 1e8) else raw_shares

    roe = (net_income / equity) if (net_income is not None and equity and equity > 0) else None

    roic: float | None = None
    base_capital = (equity or 0.0) + (total_debt or 0.0)
    if operating_income is not None and base_capital > 0:
        # Deduct operating/excess cash while flooring invested capital at 35% of gross capital
        invested_capital = max(base_capital - (cash or 0.0), 0.35 * base_capital)
        if invested_capital > 0:
            roic = (operating_income * 0.79) / invested_capital

    return {
        "symbol": symbol,
        "filing_date": filing_date,
        "period_end": period_end,
        "form": form,
        "revenue": revenue,
        "operating_income": operating_income,
        "net_income": net_income,
        "fcf": fcf,
        "total_debt": total_debt,
        "cash": cash,
        "ebitda": ebitda,
        "equity": equity,
        "shares_outstanding": shares_outstanding,
        "eps": eps,
        "roe": roe,
        "roic": roic,
        "pe_ratio": None,
    }


def compute_annual_cagr(
    annual_periods: list[dict[str, Any]],
    field: str,
    target_years: float = 3.0,
) -> float:
    """Compute annualized CAGR strictly across annual 10-K periods (ordered newest first)."""
    if len(annual_periods) < 2:
        return 0.0

    latest = annual_periods[0]
    latest_val = _safe_float(latest.get(field))
    if latest_val is None or latest_val <= 0:
        return 0.0

    latest_dt = date.fromisoformat(latest["period_end"])
    best_anchor: dict[str, Any] | None = None
    best_diff = 999.0

    for cand in annual_periods[1:]:
        cand_val = _safe_float(cand.get(field))
        if cand_val is None or cand_val <= 0:
            continue
        span_yrs = (latest_dt - date.fromisoformat(cand["period_end"])).days / 365.25
        # Strictly require at least ~1 fiscal year gap (>= 0.85 yr) to prevent sub-annual distortion
        if span_yrs < 0.85:
            continue
        diff = abs(span_yrs - target_years)
        if diff < best_diff:
            best_diff = diff
            best_anchor = cand

    if best_anchor is None:
        return 0.0

    span_years = (latest_dt - date.fromisoformat(best_anchor["period_end"])).days / 365.25
    older_val = float(best_anchor[field])
    try:
        cagr = (latest_val / older_val) ** (1.0 / span_years) - 1.0
        return cagr if math.isfinite(cagr) else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def get_clean_annual_metrics(
    conn: sqlite3.Connection,
    symbol: str,
    as_of_date: str,
) -> dict[str, Any] | None:
    """Load strictly annual (10-K) reports up to as_of_date and compute clean annual ratios & CAGRs."""
    periods = get_annual_fundamentals_as_of(conn, symbol, as_of_date)
    if not periods:
        return None

    latest = periods[0]
    revenue = _safe_float(latest.get("revenue")) or 0.0
    operating_income = _safe_float(latest.get("operating_income"))
    net_income = _safe_float(latest.get("net_income")) or 0.0
    ebitda = _safe_float(latest.get("ebitda")) or 0.0
    fcf = _safe_float(latest.get("fcf"))
    total_debt = _safe_float(latest.get("total_debt")) or 0.0
    cash = _safe_float(latest.get("cash")) or 0.0
    equity = _safe_float(latest.get("equity"))
    roic = _safe_float(latest.get("roic")) or 0.0
    roe = _safe_float(latest.get("roe")) or 0.0

    if operating_income is None:
        operating_income = ebitda

    op_margin = (operating_income / revenue) if (revenue > 0 and operating_income is not None) else 0.0
    # Fallback FCF proxy when legacy DB rows haven't been refreshed with cash_flow_statement yet
    effective_fcf = fcf if fcf is not None else (0.85 * net_income if net_income > 0 else 0.0)
    fcf_margin = (effective_fcf / revenue) if revenue > 0 else 0.0

    rev_cagr = compute_annual_cagr(periods, "revenue", target_years=3.0)
    fcf_cagr = compute_annual_cagr(periods, "fcf", target_years=3.0)
    ni_cagr = compute_annual_cagr(periods, "net_income", target_years=3.0)
    if fcf is None or fcf_cagr == 0.0:
        fcf_cagr = ni_cagr if ni_cagr != 0.0 else rev_cagr

    net_debt = total_debt - cash
    if ebitda > 0:
        net_debt_to_ebitda = net_debt / ebitda
    else:
        net_debt_to_ebitda = 5.0 if net_debt > 0 else 0.0

    return {
        "symbol": symbol,
        "filing_date": latest["filing_date"],
        "period_end": latest["period_end"],
        "annual_periods_count": len(periods),
        "revenue": revenue,
        "operating_income": operating_income or 0.0,
        "net_income": net_income,
        "ebitda": ebitda,
        "fcf": effective_fcf,
        "fcf_reported": fcf is not None,
        "total_debt": total_debt,
        "cash": cash,
        "net_debt": net_debt,
        "equity": equity,
        "shares_outstanding": _safe_float(latest.get("shares_outstanding")),
        "eps": _safe_float(latest.get("eps")),
        "roic": roic,
        "roe": roe,
        "op_margin": op_margin,
        "fcf_margin": fcf_margin,
        "rev_cagr": rev_cagr,
        "fcf_cagr": fcf_cagr,
        "ni_cagr": ni_cagr,
        "net_debt_to_ebitda": net_debt_to_ebitda,
        "pe_ratio": _safe_float(latest.get("pe_ratio")),
    }


def ingest_fundamentals(
    conn: sqlite3.Connection,
    symbols: Iterable[str],
    config: dict[str, Any],
    max_filings_per_symbol: int = 5,
    force_refresh: bool = False,
) -> dict[str, int]:
    """Incrementally fetch strictly annual 10-K fundamentals from SEC EDGAR respecting filing_date.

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

        # Require form='10-K' and fcf populated so legacy 10-Q/incomplete rows are automatically upgraded
        latest_10k_date = (
            None
            if force_refresh
            else get_latest_fundamental_filing_date(
                conn, symbol, form="10-K", require_fcf=True
            )
        )

        try:
            filings = retry_with_backoff(
                lambda s=symbol: Company(s.replace("-", ".")).get_filings(form="10-K"),
                max_attempts=max_attempts,
                backoff_seconds=backoff_seconds,
                rate_limiter=sec_limiter,
                label=f"EDGAR-10K({symbol})",
            )
        except Exception as exc:
            logger.warning("Failed to list SEC 10-K filings for %s: %s", symbol, exc)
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
            if latest_10k_date is not None and f_date <= latest_10k_date:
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
                logger.debug("Skipping 10-K filing %s (%s): %s", symbol, f_date, exc)
                continue

            if record is not None:
                record["form"] = "10-K"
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
