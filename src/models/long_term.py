"""Long-term horizon model (1 to 5+ years): Quality (40%), Growth (30%), Valuation & Health (30%).

Strictly enforces zero look-ahead bias by reading fundamentals only where filing_date <= as_of_date.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import date
from typing import Any, Iterable

from src.db.repository import (
    get_fundamentals_as_of,
    get_prices_for_symbol,
    get_ticker_metadata,
)


def _finite(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _dedupe_by_period(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the most recent filing_date <= as_of_date for each period_end, ordered newest first."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        pe = rec.get("period_end")
        if pe and pe not in seen:
            seen.add(pe)
            unique.append(rec)
    unique.sort(key=lambda r: r["period_end"], reverse=True)
    return unique


def _compute_cagr(latest_val: float | None, older_val: float | None, years: float) -> float:
    if (
        latest_val is None
        or older_val is None
        or latest_val <= 0
        or older_val <= 0
        or years <= 0
    ):
        return 0.0
    try:
        cagr = (latest_val / older_val) ** (1.0 / years) - 1.0
        return cagr if math.isfinite(cagr) else 0.0
    except (ZeroDivisionError, ValueError):
        return 0.0


def score_long_term(
    conn: sqlite3.Connection,
    symbols: Iterable[str],
    config: dict[str, Any],
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """Compute long-term fundamental composite scores (0-100) respecting filing_date."""
    lt_weights = config.get("models", {}).get("long_term", {}).get("weights", {})
    w_qual = float(lt_weights.get("quality", 0.40))
    w_grow = float(lt_weights.get("growth", 0.30))
    w_val = float(lt_weights.get("valuation_health", 0.30))

    effective_date = as_of_date or date.today().isoformat()
    sym_list = list(symbols)
    metadata = get_ticker_metadata(conn, sym_list)

    raw_metrics: list[dict[str, Any]] = []
    sector_pe_values: dict[str, list[float]] = {}

    for symbol in sym_list:
        filings = get_fundamentals_as_of(conn, symbol, effective_date)
        periods = _dedupe_by_period(filings)
        if not periods:
            continue

        latest = periods[0]
        revenue = _finite(latest.get("revenue"), 0.0)
        net_income = _finite(latest.get("net_income"), 0.0)
        fcf = _finite(latest.get("fcf"), 0.0)
        total_debt = _finite(latest.get("total_debt"), 0.0)
        cash = _finite(latest.get("cash"), 0.0)
        ebitda = _finite(latest.get("ebitda"), 0.0)
        roic = _finite(latest.get("roic"), 0.0)
        roe = _finite(latest.get("roe"), 0.0)
        pe_ratio = latest.get("pe_ratio")

        op_margin = (ebitda / revenue) if revenue > 0 else 0.0
        fcf_margin = (fcf / revenue) if revenue > 0 else 0.0
        net_debt = total_debt - cash
        net_debt_to_ebitda = (net_debt / ebitda) if ebitda > 0 else (5.0 if net_debt > 0 else 0.0)

        # Growth: target ~3Y span (or oldest available period up to 3-4 years)
        rev_cagr = 0.0
        fcf_cagr = 0.0
        if len(periods) >= 2:
            # Find period closest to 3 years prior, else oldest available
            latest_dt = date.fromisoformat(latest["period_end"])
            anchor = periods[-1]
            for cand in periods[1:]:
                cand_dt = date.fromisoformat(cand["period_end"])
                span_yrs = (latest_dt - cand_dt).days / 365.25
                if span_yrs >= 2.5:
                    anchor = cand
                    break
            span_years = max(
                (latest_dt - date.fromisoformat(anchor["period_end"])).days / 365.25,
                0.25,
            )
            rev_cagr = _compute_cagr(
                latest.get("revenue"), anchor.get("revenue"), span_years
            )
            fcf_cagr = _compute_cagr(latest.get("fcf"), anchor.get("fcf"), span_years)

        prices = get_prices_for_symbol(conn, symbol, end_date=effective_date)
        last_close = _finite(prices[-1]["close"], 0.0) if prices else 0.0

        pe_clean = _finite(pe_ratio, 0.0) if pe_ratio is not None else 0.0
        sector = (metadata.get(symbol) or {}).get("sector") or "Unknown"
        if pe_clean > 0:
            sector_pe_values.setdefault(sector, []).append(pe_clean)

        raw_metrics.append(
            {
                "symbol": symbol,
                "sector": sector,
                "filing_date": latest["filing_date"],
                "period_end": latest["period_end"],
                "close": round(last_close, 2),
                "roic_pct": round(roic * 100.0, 2),
                "roe_pct": round(roe * 100.0, 2),
                "op_margin_pct": round(op_margin * 100.0, 2),
                "fcf_positive": fcf > 0,
                "fcf_margin_pct": round(fcf_margin * 100.0, 2),
                "rev_cagr_pct": round(rev_cagr * 100.0, 2),
                "fcf_cagr_pct": round(fcf_cagr * 100.0, 2),
                "net_debt_to_ebitda": round(net_debt_to_ebitda, 2),
                "pe_ratio": round(pe_clean, 2) if pe_clean > 0 else None,
                "net_income": net_income,
            }
        )

    # Sector median P/E for relative valuation
    sector_median_pe: dict[str, float] = {}
    for sec, vals in sector_pe_values.items():
        s_vals = sorted(vals)
        mid = len(s_vals) // 2
        sector_median_pe[sec] = s_vals[mid]

    results: list[dict[str, Any]] = []
    for m in raw_metrics:
        # 1. Quality (0-100): ROIC (45), Op Margin (30), FCF positive & margin (25)
        roic_pts = max(0.0, min(45.0, m["roic_pct"] / 20.0 * 45.0))
        op_pts = max(0.0, min(30.0, m["op_margin_pct"] / 25.0 * 30.0))
        fcf_pts = (15.0 if m["fcf_positive"] else 0.0) + max(
            0.0, min(10.0, m["fcf_margin_pct"] / 15.0 * 10.0)
        )
        quality_score = roic_pts + op_pts + fcf_pts

        # 2. Growth (0-100): Revenue CAGR (50), FCF CAGR (50)
        rev_pts = max(0.0, min(50.0, (m["rev_cagr_pct"] + 5.0) / 25.0 * 50.0))
        fcf_g_pts = max(0.0, min(50.0, (m["fcf_cagr_pct"] + 5.0) / 25.0 * 50.0))
        growth_score = rev_pts + fcf_g_pts

        # 3. Financial Health & Valuation (0-100): Net Debt/EBITDA (55), Relative P/E (45)
        nd_ebitda = m["net_debt_to_ebitda"]
        if nd_ebitda <= 0:
            health_pts = 55.0
        elif nd_ebitda >= 4.0:
            health_pts = 5.0
        else:
            health_pts = 55.0 * (1.0 - nd_ebitda / 4.0)

        pe_val = m["pe_ratio"]
        sec_med = sector_median_pe.get(m["sector"])
        if pe_val and sec_med and sec_med > 0:
            rel_pe = pe_val / sec_med
            val_pts = max(0.0, min(45.0, 45.0 * (1.5 - rel_pe) / 0.8))
        elif pe_val and pe_val > 0:
            val_pts = max(0.0, min(45.0, 45.0 * (35.0 - pe_val) / 25.0))
        else:
            val_pts = 22.5  # neutral when P/E unavailable

        valuation_score = health_pts + val_pts

        total_score = round(
            max(
                0.0,
                min(
                    100.0,
                    w_qual * quality_score + w_grow * growth_score + w_val * valuation_score,
                ),
            ),
            2,
        )

        rationale = (
            f"Quality={quality_score:.1f} (ROIC={m['roic_pct']:.1f}%, OpM={m['op_margin_pct']:.1f}%), "
            f"Growth={growth_score:.1f} (RevCAGR={m['rev_cagr_pct']:.1f}%), "
            f"ValHealth={valuation_score:.1f} (ND/EBITDA={nd_ebitda:.2f}x)"
        )

        results.append(
            {
                "symbol": m["symbol"],
                "filing_date": m["filing_date"],
                "period_end": m["period_end"],
                "close": m["close"],
                "score": total_score,
                "quality_score": round(quality_score, 2),
                "growth_score": round(growth_score, 2),
                "valuation_score": round(valuation_score, 2),
                "roic_pct": m["roic_pct"],
                "op_margin_pct": m["op_margin_pct"],
                "rev_cagr_pct": m["rev_cagr_pct"],
                "fcf_cagr_pct": m["fcf_cagr_pct"],
                "net_debt_to_ebitda": m["net_debt_to_ebitda"],
                "pe_ratio": m["pe_ratio"] if m["pe_ratio"] is not None else 0.0,
                "rationale": rationale,
            }
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
