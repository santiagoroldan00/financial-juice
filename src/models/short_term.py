"""Short-term horizon model (days to weeks): technical timing, breakouts, and earnings risk."""

from __future__ import annotations

import math
import sqlite3
from typing import Any, Iterable

from src.db.repository import get_prices_for_symbol, get_upcoming_earnings


def _sma(values: list[float], period: int) -> float:
    if not values:
        return 0.0
    window = values[-period:] if len(values) >= period else values
    return sum(window) / len(window)


def _rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < 2:
        return 50.0
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    recent = deltas[-period:] if len(deltas) >= period else deltas
    gains = [d for d in recent if d > 0]
    losses = [-d for d in recent if d < 0]
    avg_gain = sum(gains) / len(recent)
    avg_loss = sum(losses) / len(recent)
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(bars: list[dict[str, Any]], period: int = 14) -> float:
    if len(bars) < 2:
        return 0.0
    trs: list[float] = []
    start_idx = max(1, len(bars) - period)
    for i in range(start_idx, len(bars)):
        high = float(bars[i].get("high") or bars[i].get("close") or 0.0)
        low = float(bars[i].get("low") or bars[i].get("close") or 0.0)
        prev_close = float(bars[i - 1].get("close") or 0.0)
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        if math.isfinite(tr):
            trs.append(tr)
    return (sum(trs) / len(trs)) if trs else 0.0


def score_short_term(
    conn: sqlite3.Connection,
    symbols: Iterable[str],
    config: dict[str, Any],
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """Compute short-term technical timing scores (0-100) for each symbol."""
    st_cfg = config.get("models", {}).get("short_term", {})
    rsi_period = int(st_cfg.get("rsi_period", 14))
    atr_period = int(st_cfg.get("atr_period", 14))
    vol_days = int(st_cfg.get("volume_avg_days", 20))
    earnings_days = int(st_cfg.get("earnings_alert_days", 7))

    results: list[dict[str, Any]] = []

    for symbol in symbols:
        bars = get_prices_for_symbol(conn, symbol, end_date=as_of_date)
        valid_bars = [
            b
            for b in bars
            if b.get("close") is not None and math.isfinite(float(b["close"]))
        ]
        if len(valid_bars) < 20:
            continue

        closes = [float(b["close"]) for b in valid_bars]
        highs = [float(b.get("high") or b["close"]) for b in valid_bars]
        volumes = [float(b.get("volume") or 0.0) for b in valid_bars]

        last_close = closes[-1]
        last_date = valid_bars[-1]["date"]
        sma20 = _sma(closes, 20)
        sma50 = _sma(closes, 50)
        sma200 = _sma(closes, 200)
        rsi14 = _rsi(closes, rsi_period)
        atr14 = _atr(valid_bars, atr_period)
        atr_pct = (atr14 / last_close * 100.0) if last_close > 0 else 0.0

        avg_vol_20 = _sma(volumes[:-1] if len(volumes) > 1 else volumes, vol_days)
        vol_ratio = (volumes[-1] / avg_vol_20) if avg_vol_20 > 0 else 1.0

        high_52w = max(highs[-252:]) if highs else last_close
        dist_52w_high_pct = (
            ((last_close / high_52w) - 1.0) * 100.0 if high_52w > 0 else 0.0
        )

        # Breakout / consolidation detection with volume confirmation
        recent_20_high = max(highs[-21:-1]) if len(highs) >= 21 else max(highs[:-1])
        is_breakout = bool(
            last_close >= recent_20_high * 0.995
            and vol_ratio >= 1.5
            and last_close > sma20 > sma50
        )

        ref_date = as_of_date or last_date
        upcoming = get_upcoming_earnings(conn, symbol, ref_date, within_days=earnings_days)
        earnings_alert = len(upcoming) > 0
        next_earnings_date = upcoming[0]["report_date"] if upcoming else None

        # Composite 0-100 score
        score = 0.0
        # 1. Trend alignment (35 pts)
        if last_close > sma20:
            score += 12.0
        if sma20 > sma50:
            score += 12.0
        if sma50 > sma200:
            score += 11.0

        # 2. RSI momentum sweet spot 45-70 (20 pts)
        if 45.0 <= rsi14 <= 70.0:
            score += 20.0
        elif 35.0 <= rsi14 < 45.0 or 70.0 < rsi14 <= 78.0:
            score += 10.0
        elif rsi14 < 30.0:
            score += 8.0  # oversold bounce potential

        # 3. Proximity to 52w high (20 pts)
        # 0% away -> 20 pts; -20% away -> 0 pts
        prox_pts = max(0.0, min(20.0, 20.0 * (1.0 + dist_52w_high_pct / 20.0)))
        score += prox_pts

        # 4. Volume confirmation & breakout (25 pts)
        vol_pts = min(15.0, max(0.0, (vol_ratio - 0.8) * 12.5))
        score += vol_pts
        if is_breakout:
            score += 10.0

        if earnings_alert:
            score = max(0.0, score - 5.0)

        score = round(max(0.0, min(100.0, score)), 2)

        rationale_parts = [
            f"Close {last_close:.2f} vs SMA20/50/200 ({sma20:.1f}/{sma50:.1f}/{sma200:.1f})",
            f"RSI(14)={rsi14:.1f}",
            f"VolRatio={vol_ratio:.2f}x",
        ]
        if is_breakout:
            rationale_parts.append("Breakout w/ volume")
        if earnings_alert:
            rationale_parts.append(f"Earnings alert ({next_earnings_date})")

        results.append(
            {
                "symbol": symbol,
                "date": last_date,
                "close": round(last_close, 2),
                "score": score,
                "sma20": round(sma20, 2),
                "sma50": round(sma50, 2),
                "sma200": round(sma200, 2),
                "rsi14": round(rsi14, 2),
                "atr14": round(atr14, 2),
                "atr_pct": round(atr_pct, 2),
                "volume_ratio": round(vol_ratio, 2),
                "dist_52w_high_pct": round(dist_52w_high_pct, 2),
                "is_breakout": is_breakout,
                "earnings_alert": earnings_alert,
                "next_earnings_date": next_earnings_date,
                "rationale": "; ".join(rationale_parts),
            }
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
