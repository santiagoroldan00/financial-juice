"""Incremental company news and earnings calendar ingestion via Finnhub."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

from src.db.repository import (
    get_latest_news_timestamp,
    upsert_earnings_calendar,
    upsert_news_events,
)
from src.ingestion.rate_limiter import RateLimiter, get_env_var, retry_with_backoff

logger = logging.getLogger(__name__)


def ingest_news_and_earnings(
    conn: sqlite3.Connection,
    symbols: Iterable[str],
    config: dict[str, Any],
    news_lookback_days: int = 7,
    earnings_lookahead_days: int = 30,
) -> dict[str, int]:
    """Download recent headlines and upcoming earnings dates for requested tickers.

    Returns a summary dict with 'news_written', 'earnings_written', and 'symbols_processed'.
    """
    finnhub_key = get_env_var("FINNHUB_API_KEY")
    if not finnhub_key:
        logger.warning("FINNHUB_API_KEY is not configured; skipping news ingestion.")
        return {"news_written": 0, "earnings_written": 0, "symbols_processed": 0}

    import finnhub

    ingestion_cfg = config.get("ingestion", {})
    rate_cfg = ingestion_cfg.get("rate_limits", {})
    retry_cfg = ingestion_cfg.get("retry", {})

    rpm = float(rate_cfg.get("finnhub_rpm", 60))
    finnhub_limiter = RateLimiter(min(rpm / 60.0, 1.0))
    max_attempts = int(retry_cfg.get("max_attempts", 3))
    backoff_seconds = float(retry_cfg.get("backoff_seconds", 2.0))

    client = finnhub.Client(api_key=finnhub_key)

    today = date.today()
    today_str = today.isoformat()
    default_news_from = (today - timedelta(days=news_lookback_days)).isoformat()
    earnings_to = (today + timedelta(days=earnings_lookahead_days)).isoformat()

    news_written = 0
    earnings_written = 0
    symbols_processed = 0

    for symbol in symbols:
        if symbol.startswith("^"):
            continue
        symbols_processed += 1

        latest_ts = get_latest_news_timestamp(conn, symbol)
        if latest_ts is not None:
            latest_date_str = latest_ts[:10]
            # If we already have news from today, skip redundant API call on immediate re-run
            if latest_date_str >= today_str:
                continue
            news_from = latest_date_str
        else:
            news_from = default_news_from

        try:
            articles = retry_with_backoff(
                lambda s=symbol, f=news_from, t=today_str: client.company_news(
                    s, _from=f, to=t
                ),
                max_attempts=max_attempts,
                backoff_seconds=backoff_seconds,
                rate_limiter=finnhub_limiter,
                label=f"FinnhubNews({symbol})",
            )
        except Exception as exc:
            if "401" in str(exc) or "Invalid API key" in str(exc):
                logger.error("Finnhub API key rejected (401); stopping Finnhub ingestion. Check FINNHUB_API_KEY in .env.")
                break
            logger.warning("Finnhub news failed for %s: %s", symbol, exc)
            articles = []

        news_rows: list[dict[str, Any]] = []
        for art in articles or []:
            ts = art.get("datetime")
            headline = (art.get("headline") or "").strip()
            if not ts or not headline:
                continue
            published_at = datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()
            if latest_ts is not None and published_at <= latest_ts:
                continue
            news_rows.append(
                {
                    "symbol": symbol,
                    "published_at": published_at,
                    "headline": headline,
                    "summary": (art.get("summary") or "").strip() or None,
                    "source": (art.get("source") or "").strip() or None,
                    "url": (art.get("url") or "").strip() or None,
                }
            )

        if news_rows:
            news_written += upsert_news_events(conn, news_rows)

        # Upcoming earnings calendar
        try:
            cal_resp = retry_with_backoff(
                lambda s=symbol, f=today_str, t=earnings_to: client.earnings_calendar(
                    _from=f, to=t, symbol=s, international=False
                ),
                max_attempts=max_attempts,
                backoff_seconds=backoff_seconds,
                rate_limiter=finnhub_limiter,
                label=f"FinnhubEarnings({symbol})",
            )
        except Exception as exc:
            if "401" in str(exc) or "Invalid API key" in str(exc):
                logger.error("Finnhub API key rejected (401); stopping Finnhub ingestion. Check FINNHUB_API_KEY in .env.")
                break
            logger.warning("Finnhub earnings failed for %s: %s", symbol, exc)
            cal_resp = {}

        cal_items = (cal_resp or {}).get("earningsCalendar", [])
        earnings_rows: list[dict[str, Any]] = []
        for item in cal_items:
            r_date = item.get("date")
            if not r_date:
                continue
            earnings_rows.append(
                {
                    "symbol": item.get("symbol") or symbol,
                    "report_date": str(r_date)[:10],
                    "eps_estimate": item.get("epsEstimate"),
                    "revenue_estimate": item.get("revenueEstimate"),
                    "hour": item.get("hour"),
                    "quarter": item.get("quarter"),
                    "year": item.get("year"),
                }
            )

        if earnings_rows:
            earnings_written += upsert_earnings_calendar(conn, earnings_rows)

    return {
        "news_written": news_written,
        "earnings_written": earnings_written,
        "symbols_processed": symbols_processed,
    }
