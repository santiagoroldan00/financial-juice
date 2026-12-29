"""Macroeconomic and market regime classifier (RISK_ON / NEUTRAL / RISK_OFF)."""

from __future__ import annotations

import math
import sqlite3
from typing import Any

from src.db.repository import get_macro_series_up_to, get_prices_for_symbol


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def evaluate_macro_regime(
    conn: sqlite3.Connection,
    config: dict[str, Any],
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Classify the market environment into RISK_ON, NEUTRAL, or RISK_OFF.

    Reads strictly from SQLite (SPY trend vs SMA200, VIX, 10Y-2Y curve, HY spread).
    """
    universe_cfg = config.get("universe", {})
    models_cfg = config.get("models", {}).get("macro_regime", {})

    benchmark = universe_cfg.get("benchmark", "SPY")
    vol_symbol = universe_cfg.get("volatility_symbol", "^VIX")
    sma_period = int(models_cfg.get("sma_period", 200))
    vix_low = float(models_cfg.get("vix_low", 15.0))
    vix_high = float(models_cfg.get("vix_high", 25.0))

    spy_bars = get_prices_for_symbol(conn, benchmark, end_date=as_of_date)
    spy_closes = [
        _finite_or_none(b.get("adj_close") or b.get("close"))
        for b in spy_bars
    ]
    spy_closes = [c for c in spy_closes if c is not None]

    spy_price = spy_closes[-1] if spy_closes else 0.0
    spy_sma200 = (
        sum(spy_closes[-sma_period:]) / min(len(spy_closes), sma_period)
        if spy_closes
        else 0.0
    )
    spy_above_sma200 = bool(spy_closes and spy_price >= spy_sma200)

    # VIX: prefer FRED VIXCLS, fallback to ^VIX in daily_prices
    vix_series = get_macro_series_up_to(conn, "VIXCLS", end_date=as_of_date)
    vix_level = _finite_or_none(vix_series[-1]["value"]) if vix_series else None
    if vix_level is None:
        vix_bars = get_prices_for_symbol(conn, vol_symbol, end_date=as_of_date)
        if vix_bars:
            vix_level = _finite_or_none(vix_bars[-1].get("close"))
    if vix_level is None:
        vix_level = 20.0  # neutral fallback

    t10y2y_series = get_macro_series_up_to(conn, "T10Y2Y", end_date=as_of_date)
    t10y2y = _finite_or_none(t10y2y_series[-1]["value"]) if t10y2y_series else 0.0
    if t10y2y is None:
        t10y2y = 0.0

    hy_series = get_macro_series_up_to(conn, "BAMLH0A0HYM2", end_date=as_of_date)
    hy_spread = _finite_or_none(hy_series[-1]["value"]) if hy_series else 4.0
    if hy_spread is None:
        hy_spread = 4.0

    fedfunds_series = get_macro_series_up_to(conn, "FEDFUNDS", end_date=as_of_date)
    fedfunds = _finite_or_none(fedfunds_series[-1]["value"]) if fedfunds_series else 0.0
    if fedfunds is None:
        fedfunds = 0.0

    # Composite regime score in [-3.0, +3.0]
    score = 0.0
    if spy_closes:
        score += 1.0 if spy_above_sma200 else -1.0

    if vix_level < vix_low:
        score += 1.0
    elif vix_level > vix_high:
        score -= 1.0

    if t10y2y >= 0.0:
        score += 0.5
    elif t10y2y < -0.5:
        score -= 0.5

    if hy_spread < 4.0:
        score += 0.5
    elif hy_spread > 5.5:
        score -= 0.5

    if score >= 1.0:
        regime = "RISK_ON"
    elif score <= -1.0:
        regime = "RISK_OFF"
    else:
        regime = "NEUTRAL"

    effective_date = as_of_date or (spy_bars[-1]["date"] if spy_bars else "N/A")

    return {
        "regime": regime,
        "regime_score": round(score, 2),
        "as_of_date": effective_date,
        "spy_price": round(spy_price, 2),
        "spy_sma200": round(spy_sma200, 2),
        "spy_above_sma200": spy_above_sma200,
        "vix_level": round(vix_level, 2),
        "t10y2y": round(t10y2y, 2),
        "hy_spread": round(hy_spread, 2),
        "fedfunds": round(fedfunds, 2),
    }
