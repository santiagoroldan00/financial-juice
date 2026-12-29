"""Incremental OHLCV price ingestion (Tiingo primary, yfinance fallback)."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, timedelta
from typing import Any, Iterable

import requests

from src.db.repository import get_latest_price_date, upsert_daily_prices
from src.ingestion.rate_limiter import RateLimiter, get_env_var, retry_with_backoff

logger = logging.getLogger(__name__)

TIINGO_BASE_URL = "https://api.tiingo.com/tiingo/daily/{symbol}/prices"


def latest_completed_trading_date(ref_date: date | None = None) -> date:
    """Return the most recent weekday (Mon-Fri) on or before ref_date."""
    d = ref_date or date.today()
    while d.weekday() >= 5:  # 5=Saturday, 6=Sunday
        d -= timedelta(days=1)
    return d


def _fetch_tiingo_prices(
    symbol: str,
    start_date: str,
    end_date: str,
    api_key: str,
    rate_limiter: RateLimiter,
    max_attempts: int,
    backoff_seconds: float,
) -> list[dict[str, Any]]:
    url = TIINGO_BASE_URL.format(symbol=symbol)
    params = {
        "startDate": start_date,
        "endDate": end_date,
        "token": api_key,
    }

    def _call() -> list[dict[str, Any]]:
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            return []
        rows: list[dict[str, Any]] = []
        for bar in payload:
            bar_date = str(bar.get("date", ""))[:10]
            if not bar_date:
                continue
            rows.append(
                {
                    "symbol": symbol,
                    "date": bar_date,
                    "open": bar.get("open"),
                    "high": bar.get("high"),
                    "low": bar.get("low"),
                    "close": bar.get("close"),
                    "adj_close": bar.get("adjClose", bar.get("close")),
                    "volume": bar.get("volume"),
                }
            )
        return rows

    return retry_with_backoff(
        _call,
        max_attempts=max_attempts,
        backoff_seconds=backoff_seconds,
        rate_limiter=rate_limiter,
        label=f"Tiingo({symbol})",
    )


def _fetch_yfinance_prices(
    symbol: str,
    start_date: str,
    end_date: str,
    rate_limiter: RateLimiter,
    max_attempts: int,
    backoff_seconds: float,
) -> list[dict[str, Any]]:
    import yfinance as yf

    # yfinance `end` is exclusive
    end_exclusive = (date.fromisoformat(end_date) + timedelta(days=1)).isoformat()

    def _call() -> list[dict[str, Any]]:
        df = yf.Ticker(symbol).history(
            start=start_date,
            end=end_exclusive,
            auto_adjust=False,
            actions=False,
        )
        if df is None or df.empty:
            return []
        rows: list[dict[str, Any]] = []
        for idx, row in df.iterrows():
            bar_date = idx.strftime("%Y-%m-%d")
            adj_close = row["Adj Close"] if "Adj Close" in df.columns else row["Close"]
            rows.append(
                {
                    "symbol": symbol,
                    "date": bar_date,
                    "open": float(row["Open"]) if row["Open"] == row["Open"] else None,
                    "high": float(row["High"]) if row["High"] == row["High"] else None,
                    "low": float(row["Low"]) if row["Low"] == row["Low"] else None,
                    "close": float(row["Close"]) if row["Close"] == row["Close"] else None,
                    "adj_close": float(adj_close) if adj_close == adj_close else None,
                    "volume": float(row["Volume"]) if row["Volume"] == row["Volume"] else None,
                }
            )
        return rows

    return retry_with_backoff(
        _call,
        max_attempts=max_attempts,
        backoff_seconds=backoff_seconds,
        rate_limiter=rate_limiter,
        label=f"yfinance({symbol})",
    )


def ingest_prices(
    conn: sqlite3.Connection,
    symbols: Iterable[str],
    config: dict[str, Any],
) -> dict[str, int]:
    """Incrementally download OHLCV prices for symbols plus benchmark and volatility index.

    Returns a summary dict with 'symbols_updated', 'symbols_skipped', and 'rows_written'.
    """
    universe_cfg = config.get("universe", {})
    ingestion_cfg = config.get("ingestion", {})
    rate_cfg = ingestion_cfg.get("rate_limits", {})
    retry_cfg = ingestion_cfg.get("retry", {})

    lookback_years = int(ingestion_cfg.get("prices_lookback_years", 10))
    max_attempts = int(retry_cfg.get("max_attempts", 3))
    backoff_seconds = float(retry_cfg.get("backoff_seconds", 2.0))

    tiingo_key = get_env_var("TIINGO_API_KEY")
    tiingo_limiter = RateLimiter(float(rate_cfg.get("tiingo_rps", 5)))
    yf_limiter = RateLimiter(2.0)

    target_symbols: list[str] = []
    seen: set[str] = set()
    extras = [
        universe_cfg.get("benchmark", "SPY"),
        universe_cfg.get("volatility_symbol", "^VIX"),
    ]
    for sym in [*symbols, *extras]:
        if sym and sym not in seen:
            seen.add(sym)
            target_symbols.append(sym)

    end_date = latest_completed_trading_date()
    end_date_str = end_date.isoformat()
    default_start_str = (end_date - timedelta(days=365 * lookback_years)).isoformat()

    symbols_updated = 0
    symbols_skipped = 0
    rows_written = 0

    for symbol in target_symbols:
        latest_date = get_latest_price_date(conn, symbol)
        if latest_date is not None:
            start_dt = date.fromisoformat(latest_date) + timedelta(days=1)
            if start_dt > end_date:
                symbols_skipped += 1
                continue
            start_date_str = start_dt.isoformat()
        else:
            start_date_str = default_start_str

        bars: list[dict[str, Any]] = []
        use_tiingo = bool(tiingo_key) and not symbol.startswith("^")

        if use_tiingo:
            try:
                bars = _fetch_tiingo_prices(
                    symbol=symbol,
                    start_date=start_date_str,
                    end_date=end_date_str,
                    api_key=tiingo_key,  # type: ignore[arg-type]
                    rate_limiter=tiingo_limiter,
                    max_attempts=max_attempts,
                    backoff_seconds=backoff_seconds,
                )
            except Exception as exc:
                logger.warning("Tiingo failed for %s (%s); falling back to yfinance.", symbol, exc)
                bars = []

        if not bars:
            try:
                bars = _fetch_yfinance_prices(
                    symbol=symbol,
                    start_date=start_date_str,
                    end_date=end_date_str,
                    rate_limiter=yf_limiter,
                    max_attempts=max_attempts,
                    backoff_seconds=backoff_seconds,
                )
            except Exception as exc:
                logger.error("yfinance failed for %s: %s", symbol, exc)
                continue

        # Filter strictly newer than latest_date to guarantee 0 duplicate writes
        if latest_date is not None:
            bars = [b for b in bars if b["date"] > latest_date]

        if bars:
            written = upsert_daily_prices(conn, bars)
            rows_written += written
            symbols_updated += 1
        else:
            symbols_skipped += 1

    return {
        "symbols_updated": symbols_updated,
        "symbols_skipped": symbols_skipped,
        "rows_written": rows_written,
    }
