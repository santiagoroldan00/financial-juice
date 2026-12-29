"""Valuation, Financial Health (1.0-5.0), and Analyst Consensus engine.

Implements InvestingPro-style decision metrics on top of local SQLite + SEC 10-K + yfinance:
1. Fair Value (average of 4 configurable models stored individually):
   - fv_dcf: 5-year simplified DCF
   - fv_pe: Target P/E (sector/universe median)
   - fv_ev_ebitda: Relative EV/EBITDA
   - fv_graham_fcf: Graham Number / FCF Multiple
2. Financial Health (1.0 to 5.0 across 4 pillars: Profitability/ROIC, Annual Growth, FCF, Solvency)
   with labels: Excelente (>=4.0), Buena (3.0-3.9), Regular (2.0-2.9), Débil (<2.0).
3. 12-Month Analyst Price Targets via yfinance (`analyst_price_targets`).
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import logging
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

from src.db.repository import (
    get_active_tickers,
    get_latest_valuations,
    get_prices_for_symbol,
    get_ticker_metadata,
    upsert_tickers,
    upsert_valuations,
)
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.ingestion.fundamentals import get_clean_annual_metrics, ingest_fundamentals
from src.ingestion.prices import ingest_prices
from src.ingestion.rate_limiter import RateLimiter, load_env_file
from src.ingestion.universe import normalize_symbol

logger = logging.getLogger(__name__)

MODEL_KEYS: tuple[str, ...] = ("fv_dcf", "fv_pe", "fv_ev_ebitda", "fv_graham_fcf")

SECTOR_BENCHMARK_DEFAULTS: dict[str, tuple[float, float]] = {
    # sector_name_lower: (median_pe, median_ev_ebitda)
    "technology": (28.0, 20.0),
    "information technology": (28.0, 20.0),
    "communication services": (24.0, 16.0),
    "consumer cyclical": (25.0, 16.5),
    "consumer discretionary": (25.0, 16.5),
    "consumer defensive": (23.0, 15.5),
    "consumer staples": (23.0, 15.5),
    "healthcare": (22.5, 15.5),
    "health care": (22.5, 15.5),
    "financial services": (16.5, 12.0),
    "financials": (16.5, 12.0),
    "industrials": (22.0, 14.5),
    "energy": (13.5, 7.5),
    "utilities": (17.5, 11.5),
    "real estate": (20.0, 15.0),
    "basic materials": (17.0, 10.5),
    "materials": (17.0, 10.5),
}


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _piecewise_score(x: float, knots: list[tuple[float, float]]) -> float:
    """Linearly interpolate a 1.0-5.0 pillar score across sorted (x, score) knots."""
    if x <= knots[0][0]:
        return knots[0][1]
    if x >= knots[-1][0]:
        return knots[-1][1]
    for i in range(1, len(knots)):
        x0, y0 = knots[i - 1]
        x1, y1 = knots[i]
        if x <= x1:
            t = (x - x0) / (x1 - x0) if x1 != x0 else 0.0
            return y0 + t * (y1 - y0)
    return knots[-1][1]


def classify_health_label(score: float) -> str:
    """Map 1.0-5.0 health score to InvestingPro-style Spanish label."""
    if score >= 4.0:
        return "Excelente"
    if score >= 3.0:
        return "Buena"
    if score >= 2.0:
        return "Regular"
    return "Débil"


def compute_financial_health(annual: dict[str, Any]) -> dict[str, Any]:
    """Compute 1.0-5.0 Financial Health across 4 pillars strictly from 10-K metrics."""
    roic_pct = float(annual.get("roic", 0.0)) * 100.0
    op_margin_pct = float(annual.get("op_margin", 0.0)) * 100.0
    rev_cagr_pct = float(annual.get("rev_cagr", 0.0)) * 100.0
    fcf_cagr_pct = float(annual.get("fcf_cagr", 0.0)) * 100.0
    ni_cagr_pct = float(annual.get("ni_cagr", 0.0)) * 100.0
    fcf = float(annual.get("fcf", 0.0))
    net_income = float(annual.get("net_income", 0.0))
    fcf_margin_pct = float(annual.get("fcf_margin", 0.0)) * 100.0
    nd_ebitda = float(annual.get("net_debt_to_ebitda", 0.0))
    net_debt = float(annual.get("net_debt", 0.0))
    cash = float(annual.get("cash", 0.0))
    total_debt = float(annual.get("total_debt", 0.0))

    # 1. Profitability / ROIC (60% ROIC, 40% Operating Margin)
    roic_s = _piecewise_score(
        roic_pct,
        [(-5.0, 1.0), (0.0, 1.4), (6.0, 2.2), (12.0, 3.2), (20.0, 4.3), (30.0, 5.0)],
    )
    opm_s = _piecewise_score(
        op_margin_pct,
        [(-5.0, 1.0), (0.0, 1.4), (8.0, 2.3), (15.0, 3.3), (25.0, 4.4), (35.0, 5.0)],
    )
    pillar_prof = _clamp(0.60 * roic_s + 0.40 * opm_s, 1.0, 5.0)

    # 2. Annual Growth (55% Revenue CAGR, 45% FCF/Earnings CAGR)
    earnings_growth_pct = fcf_cagr_pct if annual.get("fcf_reported") else ni_cagr_pct
    # Guard extreme turnaround CAGRs so one rebound year doesn't distort
    earnings_growth_capped = _clamp(earnings_growth_pct, -30.0, 35.0)
    rev_s = _piecewise_score(
        rev_cagr_pct,
        [(-8.0, 1.0), (0.0, 2.0), (6.0, 3.0), (12.0, 4.0), (20.0, 5.0)],
    )
    earn_s = _piecewise_score(
        earnings_growth_capped,
        [(-15.0, 1.0), (0.0, 2.0), (8.0, 3.1), (15.0, 4.2), (25.0, 5.0)],
    )
    pillar_growth = _clamp(0.55 * rev_s + 0.45 * earn_s, 1.0, 5.0)

    # 3. Free Cash Flow quality (positive FCF + FCF Margin + FCF/NI conversion)
    if fcf <= 0:
        pillar_fcf = _piecewise_score(fcf_margin_pct, [(-20.0, 1.0), (-5.0, 1.4), (0.0, 1.8)])
    else:
        margin_s = _piecewise_score(
            fcf_margin_pct,
            [(0.0, 2.2), (5.0, 2.9), (12.0, 3.8), (20.0, 4.6), (28.0, 5.0)],
        )
        conv_ratio = (fcf / net_income) if net_income > 0 else 1.0
        conv_s = _piecewise_score(
            conv_ratio,
            [(0.2, 2.2), (0.6, 3.2), (0.9, 4.3), (1.15, 5.0)],
        )
        pillar_fcf = _clamp(0.65 * margin_s + 0.35 * conv_s, 1.0, 5.0)

    # 4. Solvency / Debt (Net Debt / EBITDA & Cash-to-Debt coverage)
    if net_debt <= 0:
        cash_ratio = (cash / total_debt) if total_debt > 0 else 3.0
        pillar_solv = 5.0 if cash_ratio >= 1.25 else 4.7
    else:
        pillar_solv = _piecewise_score(
            nd_ebitda,
            [(0.0, 4.6), (1.0, 4.1), (2.0, 3.3), (3.0, 2.4), (4.5, 1.4), (6.0, 1.0)],
        )

    health_score = round(
        (pillar_prof + pillar_growth + pillar_fcf + pillar_solv) / 4.0, 2
    )
    return {
        "health_score": health_score,
        "health_label": classify_health_label(health_score),
        "pillar_profitability": round(pillar_prof, 2),
        "pillar_growth": round(pillar_growth, 2),
        "pillar_fcf": round(pillar_fcf, 2),
        "pillar_solvency": round(pillar_solv, 2),
    }


def recalculate_fair_value(
    models: dict[str, float | None],
    current_price: float,
    enabled_models: Iterable[str] = MODEL_KEYS,
) -> tuple[float | None, float | None]:
    """Compute average Fair Value and upside % across the selected subset of valid models."""
    vals = [
        float(models[k])
        for k in enabled_models
        if k in models and models[k] is not None and float(models[k]) > 0
    ]
    if not vals or current_price <= 0:
        return None, None

    avg_fv = round(sum(vals) / len(vals), 2)
    upside_pct = round(((avg_fv - current_price) / current_price) * 100.0, 2)
    return avg_fv, upside_pct


def fetch_yfinance_market_snapshot(
    symbol: str,
    rate_limiter: RateLimiter | None = None,
) -> dict[str, Any]:
    """Fetch 12M analyst price targets and share-count/sector metadata from yfinance."""
    try:
        import yfinance as yf
    except ImportError:
        return {}

    if rate_limiter is not None:
        rate_limiter.wait()

    snapshot: dict[str, Any] = {}
    try:
        tk = yf.Ticker(symbol)
        targets = getattr(tk, "analyst_price_targets", None) or {}
        if isinstance(targets, dict):
            snapshot["target_mean"] = _finite_or_none(targets.get("mean"))
            snapshot["target_low"] = _finite_or_none(targets.get("low"))
            snapshot["target_high"] = _finite_or_none(targets.get("high"))

        info = getattr(tk, "info", None) or {}
        if isinstance(info, dict):
            if snapshot.get("target_mean") is None:
                snapshot["target_mean"] = _finite_or_none(info.get("targetMeanPrice"))
            if snapshot.get("target_low") is None:
                snapshot["target_low"] = _finite_or_none(info.get("targetLowPrice"))
            if snapshot.get("target_high") is None:
                snapshot["target_high"] = _finite_or_none(info.get("targetHighPrice"))

            cnt = info.get("numberOfAnalystOpinions")
            snapshot["analyst_count"] = int(cnt) if cnt is not None else None
            snapshot["market_cap"] = _finite_or_none(info.get("marketCap"))
            snapshot["shares_outstanding"] = _finite_or_none(
                info.get("impliedSharesOutstanding") or info.get("sharesOutstanding")
            )
            snapshot["sector"] = info.get("sector")
            snapshot["industry"] = info.get("industry")
            snapshot["name"] = info.get("shortName") or info.get("longName")
    except Exception as exc:
        logger.debug("yfinance snapshot warning for %s: %s", symbol, exc)

    return snapshot


def _resolve_shares(
    annual: dict[str, Any],
    current_price: float,
    yf_snap: dict[str, Any],
) -> float | None:
    """Resolve economic diluted share count (preferring market_cap/price for dual-class accuracy)."""
    mkt_cap = _finite_or_none(yf_snap.get("market_cap"))
    if mkt_cap is not None and mkt_cap > 0 and current_price > 0:
        return mkt_cap / current_price

    yf_shares = _finite_or_none(yf_snap.get("shares_outstanding"))
    if yf_shares is not None and yf_shares > 0:
        return yf_shares

    sec_shares = _finite_or_none(annual.get("shares_outstanding"))
    if sec_shares is not None and sec_shares > 0:
        return sec_shares

    return None


def _compute_four_models(
    annual: dict[str, Any],
    current_price: float,
    shares: float,
    target_pe: float,
    target_ev_ebitda: float,
    val_cfg: dict[str, Any],
) -> dict[str, float | None]:
    """Compute the 4 individual per-share Fair Value models."""
    dcf_cfg = val_cfg.get("dcf", {})
    proj_years = int(dcf_cfg.get("projection_years", 5))
    discount_rate = float(dcf_cfg.get("discount_rate", 0.095))
    terminal_growth = float(dcf_cfg.get("terminal_growth_rate", 0.03))
    min_g = float(dcf_cfg.get("min_growth_rate", 0.03))
    max_g = float(dcf_cfg.get("max_growth_rate", 0.18))

    gf_cfg = val_cfg.get("graham_fcf", {})
    base_fcf_mult = float(gf_cfg.get("base_fcf_multiple", 15.0))
    growth_mult = float(gf_cfg.get("growth_multiplier", 0.8))
    min_fcf_mult = float(gf_cfg.get("min_fcf_multiple", 12.0))
    max_fcf_mult = float(gf_cfg.get("max_fcf_multiple", 28.0))

    net_income = float(annual.get("net_income", 0.0))
    ebitda = float(annual.get("ebitda", 0.0))
    raw_fcf = float(annual.get("fcf", 0.0))
    net_debt = float(annual.get("net_debt", 0.0))
    equity = _finite_or_none(annual.get("equity"))

    rev_cagr = float(annual.get("rev_cagr", 0.0))
    fcf_cagr = float(annual.get("fcf_cagr", 0.0))
    ni_cagr = float(annual.get("ni_cagr", 0.0))

    # Normalize FCF when extraordinary growth CapEx temporarily depresses FCF far below earnings
    base_fcf = raw_fcf
    if net_income > 0 and 0 < raw_fcf < 0.55 * net_income:
        base_fcf = 0.65 * net_income + 0.35 * raw_fcf

    blended_growth = _clamp(
        0.55 * rev_cagr + 0.45 * _clamp(max(fcf_cagr, ni_cagr * 0.7), -0.10, 0.25),
        min_g,
        max_g,
    )

    # (a) 5-Year Simplified DCF
    fv_dcf: float | None = None
    if base_fcf > 0 and discount_rate > terminal_growth:
        pv_fcfs = 0.0
        fcf_t = base_fcf
        for yr in range(1, proj_years + 1):
            fcf_t = base_fcf * ((1.0 + blended_growth) ** yr)
            pv_fcfs += fcf_t / ((1.0 + discount_rate) ** yr)
        terminal_val = (fcf_t * (1.0 + terminal_growth)) / (discount_rate - terminal_growth)
        pv_terminal = terminal_val / ((1.0 + discount_rate) ** proj_years)
        dcf_equity_val = pv_fcfs + pv_terminal - net_debt
        if dcf_equity_val > 0:
            fv_dcf = round(dcf_equity_val / shares, 2)

    # (b) Target P/E Valuation
    eps = net_income / shares if shares > 0 else 0.0
    fv_pe: float | None = round(eps * target_pe, 2) if eps > 0 else None

    # (c) Relative EV/EBITDA Valuation
    fv_ev_ebitda: float | None = None
    if ebitda > 0:
        implied_equity = (ebitda * target_ev_ebitda) - net_debt
        if implied_equity > 0:
            fv_ev_ebitda = round(implied_equity / shares, 2)

    # (d) Graham Number / FCF Multiple
    bvps = (equity / shares) if (equity is not None and equity > 0 and shares > 0) else None
    graham_classic: float | None = None
    if eps > 0 and bvps is not None and bvps > 0:
        graham_classic = math.sqrt(22.5 * eps * bvps)

    fcf_mult_price: float | None = None
    if base_fcf > 0:
        target_fcf_mult = _clamp(
            base_fcf_mult + growth_mult * (blended_growth * 100.0),
            min_fcf_mult,
            max_fcf_mult,
        )
        fcf_eq = (base_fcf * target_fcf_mult) - net_debt
        if fcf_eq > 0:
            fcf_mult_price = fcf_eq / shares

    fv_graham_fcf: float | None = None
    if bvps is not None and bvps > 0 and (current_price / bvps) <= 4.0 and graham_classic is not None:
        if fcf_mult_price is not None:
            fv_graham_fcf = round(0.5 * (graham_classic + fcf_mult_price), 2)
        else:
            fv_graham_fcf = round(graham_classic, 2)
    elif fcf_mult_price is not None:
        fv_graham_fcf = round(fcf_mult_price, 2)
    elif graham_classic is not None:
        fv_graham_fcf = round(graham_classic, 2)

    return {
        "fv_dcf": fv_dcf,
        "fv_pe": fv_pe,
        "fv_ev_ebitda": fv_ev_ebitda,
        "fv_graham_fcf": fv_graham_fcf,
    }


def compute_and_store_valuations(
    conn: sqlite3.Connection,
    symbols: Iterable[str],
    config: dict[str, Any],
    as_of_date: str | None = None,
    fetch_yfinance: bool = True,
) -> list[dict[str, Any]]:
    """Compute Fair Value (4 models), Financial Health (1-5), and Analyst Consensus, saving to SQLite."""
    eff_date = as_of_date or date.today().isoformat()
    val_cfg = config.get("valuation", {})
    pe_cfg = val_cfg.get("pe_target", {})
    ev_cfg = val_cfg.get("ev_ebitda", {})

    default_pe = float(pe_cfg.get("default_sector_pe", 24.0))
    min_pe = float(pe_cfg.get("min_target_pe", 12.0))
    max_pe = float(pe_cfg.get("max_target_pe", 32.0))

    default_ev_ebitda = float(ev_cfg.get("default_sector_ev_ebitda", 16.0))
    min_ev = float(ev_cfg.get("min_target_ev_ebitda", 8.0))
    max_ev = float(ev_cfg.get("max_target_ev_ebitda", 24.0))

    sym_list = [normalize_symbol(s) for s in symbols if not str(s).startswith("^") and s != "SPY"]
    metadata = get_ticker_metadata(conn, sym_list)
    existing_vals = {
        r["symbol"]: r for r in get_latest_valuations(conn, symbols=sym_list, as_of_date=eff_date)
    }

    yf_limiter = RateLimiter(3.0)
    yf_snapshots: dict[str, dict[str, Any]] = {}
    ticker_updates: list[dict[str, Any]] = []

    if fetch_yfinance:
        for sym in sym_list:
            snap = fetch_yfinance_market_snapshot(sym, rate_limiter=yf_limiter)
            yf_snapshots[sym] = snap
            if snap.get("sector") or snap.get("name"):
                ticker_updates.append(
                    {
                        "symbol": sym,
                        "name": snap.get("name"),
                        "sector": snap.get("sector"),
                        "industry": snap.get("industry"),
                        "active": 1,
                    }
                )
        if ticker_updates:
            upsert_tickers(conn, ticker_updates)
            metadata = get_ticker_metadata(conn, sym_list)

    # First pass: gather annual metrics, prices, shares, and observed multiples across evaluated universe
    prepared: list[dict[str, Any]] = []
    sector_pes: dict[str, list[float]] = {}
    sector_evs: dict[str, list[float]] = {}
    universe_pes: list[float] = []
    universe_evs: list[float] = []

    for sym in sym_list:
        annual = get_clean_annual_metrics(conn, sym, eff_date)
        if annual is None:
            logger.warning("No annual 10-K fundamentals found in SQLite for %s; skipping valuation.", sym)
            continue

        prices = get_prices_for_symbol(conn, sym, end_date=eff_date)
        if not prices or prices[-1].get("close") is None:
            logger.warning("No price history found in SQLite for %s; skipping valuation.", sym)
            continue

        current_price = float(prices[-1]["close"])
        yf_snap = yf_snapshots.get(sym, {})
        shares = _resolve_shares(annual, current_price, yf_snap)
        if shares is None or shares <= 0:
            logger.warning("Could not resolve share count for %s; skipping valuation.", sym)
            continue

        mkt_cap = current_price * shares
        net_income = float(annual["net_income"])
        ebitda = float(annual["ebitda"])
        net_debt = float(annual["net_debt"])

        pe_ratio = (mkt_cap / net_income) if net_income > 0 else None
        ev = mkt_cap + net_debt
        ev_to_ebitda = (ev / ebitda) if (ebitda > 0 and ev > 0) else None

        meta = metadata.get(sym) or {}
        sector = (meta.get("sector") or yf_snap.get("sector") or "Unknown").strip()
        industry = (meta.get("industry") or yf_snap.get("industry") or "").strip()

        if pe_ratio is not None and 5.0 <= pe_ratio <= 60.0:
            sector_pes.setdefault(sector.lower(), []).append(pe_ratio)
            universe_pes.append(pe_ratio)
        if ev_to_ebitda is not None and 3.0 <= ev_to_ebitda <= 45.0:
            sector_evs.setdefault(sector.lower(), []).append(ev_to_ebitda)
            universe_evs.append(ev_to_ebitda)

        prepared.append(
            {
                "symbol": sym,
                "sector": sector,
                "industry": industry,
                "annual": annual,
                "current_price": current_price,
                "shares": shares,
                "pe_ratio": pe_ratio,
                "ev_to_ebitda": ev_to_ebitda,
                "yf_snap": yf_snap,
            }
        )

    def _median(vals: list[float], fallback: float) -> float:
        if not vals:
            return fallback
        s = sorted(vals)
        mid = len(s) // 2
        return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])

    univ_med_pe = _median(universe_pes, default_pe)
    univ_med_ev = _median(universe_evs, default_ev_ebitda)

    now_iso = datetime.now(timezone.utc).isoformat()
    output_rows: list[dict[str, Any]] = []

    for item in prepared:
        sym = item["symbol"]
        sec_key = item["sector"].lower()
        annual = item["annual"]
        current_price = item["current_price"]
        shares = item["shares"]
        yf_snap = item["yf_snap"]
        prev_cached = existing_vals.get(sym, {})

        bench_pe, bench_ev = SECTOR_BENCHMARK_DEFAULTS.get(
            sec_key, (univ_med_pe, univ_med_ev)
        )
        # Payment networks (V, MA) sit in Financial Services in GICS/Yahoo but operate with software/network economics
        if "credit services" in item["industry"].lower() or (
            sec_key in ("financial services", "financials")
            and float(annual.get("roic", 0.0)) > 0.35
            and float(annual.get("op_margin", 0.0)) > 0.40
        ):
            bench_pe, bench_ev = (27.0, 19.5)

        raw_target_pe = (
            _median(sector_pes[sec_key], bench_pe)
            if len(sector_pes.get(sec_key, [])) >= 3
            else bench_pe
        )
        raw_target_ev = (
            _median(sector_evs[sec_key], bench_ev)
            if len(sector_evs.get(sec_key, [])) >= 3
            else bench_ev
        )

        # Mild quality adjustment (0.90x to 1.15x) for superior ROIC + growth compounders
        health = compute_financial_health(annual)
        quality_mult = _clamp(0.85 + 0.065 * health["health_score"], 0.90, 1.15)
        target_pe = _clamp(raw_target_pe * quality_mult, min_pe, max_pe)
        target_ev_ebitda = _clamp(raw_target_ev * quality_mult, min_ev, max_ev)

        four_models = _compute_four_models(
            annual=annual,
            current_price=current_price,
            shares=shares,
            target_pe=target_pe,
            target_ev_ebitda=target_ev_ebitda,
            val_cfg=val_cfg,
        )
        fair_value, fv_upside_pct = recalculate_fair_value(four_models, current_price)

        target_mean = yf_snap.get("target_mean")
        if target_mean is None:
            target_mean = prev_cached.get("analyst_target_mean")
        target_low = yf_snap.get("target_low")
        if target_low is None:
            target_low = prev_cached.get("analyst_target_low")
        target_high = yf_snap.get("target_high")
        if target_high is None:
            target_high = prev_cached.get("analyst_target_high")
        analyst_count = yf_snap.get("analyst_count")
        if analyst_count is None:
            analyst_count = prev_cached.get("analyst_count")

        analyst_upside_pct = (
            round(((float(target_mean) - current_price) / current_price) * 100.0, 2)
            if (target_mean is not None and current_price > 0)
            else None
        )

        record = {
            "symbol": sym,
            "as_of_date": eff_date,
            "current_price": round(current_price, 2),
            "fv_dcf": four_models["fv_dcf"],
            "fv_pe": four_models["fv_pe"],
            "fv_ev_ebitda": four_models["fv_ev_ebitda"],
            "fv_graham_fcf": four_models["fv_graham_fcf"],
            "fair_value": fair_value,
            "fair_value_upside_pct": fv_upside_pct,
            "health_score": health["health_score"],
            "health_label": health["health_label"],
            "pillar_profitability": health["pillar_profitability"],
            "pillar_growth": health["pillar_growth"],
            "pillar_fcf": health["pillar_fcf"],
            "pillar_solvency": health["pillar_solvency"],
            "roic_pct": round(float(annual["roic"]) * 100.0, 2),
            "op_margin_pct": round(float(annual["op_margin"]) * 100.0, 2),
            "rev_cagr_pct": round(float(annual["rev_cagr"]) * 100.0, 2),
            "fcf_cagr_pct": round(float(annual["fcf_cagr"]) * 100.0, 2),
            "fcf_margin_pct": round(float(annual["fcf_margin"]) * 100.0, 2),
            "net_debt_to_ebitda": round(float(annual["net_debt_to_ebitda"]), 2),
            "pe_ratio": round(item["pe_ratio"], 2) if item["pe_ratio"] is not None else None,
            "ev_to_ebitda": round(item["ev_to_ebitda"], 2) if item["ev_to_ebitda"] is not None else None,
            "analyst_target_mean": round(float(target_mean), 2) if target_mean is not None else None,
            "analyst_target_low": round(float(target_low), 2) if target_low is not None else None,
            "analyst_target_high": round(float(target_high), 2) if target_high is not None else None,
            "analyst_count": analyst_count,
            "analyst_upside_pct": analyst_upside_pct,
            "updated_at": now_iso,
        }
        output_rows.append(record)

    if output_rows:
        upsert_valuations(conn, output_rows)

    return output_rows


def _fmt_money(val: float | None) -> str:
    return f"${val:,.2f}" if val is not None else "N/A"


def _fmt_pct(val: float | None) -> str:
    return f"{val:+.1f}%" if val is not None else "N/A"


def print_valuation_report(rows: list[dict[str, Any]]) -> None:
    """Print clean console tables for Fair Value, Financial Health, and Analyst Targets."""
    if not rows:
        print("No se generaron valoraciones (verifica precios y fundamentales 10-K en SQLite).")
        return

    print("\n=== 1. VALOR JUSTO (4 Modelos + Promedio) ===")
    headers_fv = ["Ticker", "Precio", "DCF 5Y", "P/E Obj", "EV/EBITDA", "Graham/FCF", "Valor Justo", "Potencial"]
    table_fv = [
        [
            r["symbol"],
            _fmt_money(r["current_price"]),
            _fmt_money(r["fv_dcf"]),
            _fmt_money(r["fv_pe"]),
            _fmt_money(r["fv_ev_ebitda"]),
            _fmt_money(r["fv_graham_fcf"]),
            _fmt_money(r["fair_value"]),
            _fmt_pct(r["fair_value_upside_pct"]),
        ]
        for r in rows
    ]
    _render_ascii_table(headers_fv, table_fv)

    print("\n=== 2. SALUD FINANCIERA (1.0 - 5.0, Reportes Anuales 10-K) ===")
    headers_h = [
        "Ticker", "Salud", "Etiqueta", "Rentab", "Crecim", "FCF", "Solvenc",
        "ROIC%", "RevCAGR%", "ND/EBITDA", "P/E",
    ]
    table_h = [
        [
            r["symbol"],
            f"{r['health_score']:.2f}/5",
            r["health_label"],
            f"{r['pillar_profitability']:.1f}",
            f"{r['pillar_growth']:.1f}",
            f"{r['pillar_fcf']:.1f}",
            f"{r['pillar_solvency']:.1f}",
            f"{r['roic_pct']:.1f}%",
            f"{r['rev_cagr_pct']:+.1f}%",
            f"{r['net_debt_to_ebitda']:.2f}x",
            f"{r['pe_ratio']:.1f}x" if r["pe_ratio"] else "N/A",
        ]
        for r in rows
    ]
    _render_ascii_table(headers_h, table_h)

    print("\n=== 3. CONSENSO DE ANALISTAS (12 Meses - yfinance) ===")
    headers_a = ["Ticker", "Precio", "Mínimo", "Promedio", "Máximo", "# Analistas", "Potencial Analistas"]
    table_a = [
        [
            r["symbol"],
            _fmt_money(r["current_price"]),
            _fmt_money(r["analyst_target_low"]),
            _fmt_money(r["analyst_target_mean"]),
            _fmt_money(r["analyst_target_high"]),
            str(r["analyst_count"]) if r["analyst_count"] is not None else "N/A",
            _fmt_pct(r["analyst_upside_pct"]),
        ]
        for r in rows
    ]
    _render_ascii_table(headers_a, table_a)


def _render_ascii_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [
        max(len(headers[col_i]), *(len(row[col_i]) for row in rows))
        for col_i in range(len(headers))
    ]
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print(" | ".join(cell.ljust(w) for cell, w in zip(row, widths)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute Fair Value (4 models), Financial Health (1-5), and Analyst Consensus."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Explicit ticker symbols to value (defaults to active tickers in SQLite).",
    )
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument(
        "--refresh-fundamentals",
        action="store_true",
        help="Re-ingest annual 10-K filings from SEC EDGAR and missing prices before valuing.",
    )
    parser.add_argument(
        "--no-yfinance",
        action="store_true",
        help="Skip live yfinance analyst target / share count calls.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    load_env_file()
    config = load_config(args.config)
    db_path = init_db(config["database"]["path"])

    with get_connection(db_path) as conn:
        if args.symbols:
            symbols = [normalize_symbol(s) for s in args.symbols]
        else:
            symbols = get_active_tickers(conn)
            if not symbols:
                symbols = [normalize_symbol(s) for s in config.get("universe", {}).get("initial_tickers", [])]

        if args.refresh_fundamentals:
            # Ensure prices exist for any requested symbol not yet in daily_prices
            missing_px = [s for s in symbols if not get_prices_for_symbol(conn, s)]
            if missing_px:
                ingest_prices(conn, missing_px, config)
            ingest_fundamentals(conn, symbols, config, max_filings_per_symbol=5, force_refresh=True)

        results = compute_and_store_valuations(
            conn,
            symbols,
            config,
            as_of_date=args.as_of_date,
            fetch_yfinance=not args.no_yfinance,
        )

    print_valuation_report(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
