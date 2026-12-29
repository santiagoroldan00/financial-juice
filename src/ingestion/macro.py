"""Incremental macroeconomic data ingestion via FRED API."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, timedelta
from typing import Any

from src.db.repository import get_latest_macro_date, upsert_macro_series
from src.ingestion.rate_limiter import RateLimiter, get_env_var, retry_with_backoff

logger = logging.getLogger(__name__)

DEFAULT_MACRO_SERIES = (
    "FEDFUNDS",
    "T10Y2Y",
    "CPIAUCSL",
    "BAMLH0A0HYM2",
    "VIXCLS",
)


def ingest_macro(conn: sqlite3.Connection, config: dict[str, Any]) -> dict[str, int]:
    """Incrementally download FRED macroeconomic series into macro_series.

    Returns a summary dict with 'series_updated', 'series_skipped', and 'rows_written'.
    """
    fred_key = get_env_var("FRED_API_KEY")
    if not fred_key:
        logger.warning("FRED_API_KEY is not configured; skipping macro ingestion.")
        return {"series_updated": 0, "series_skipped": 0, "rows_written": 0}

    from fredapi import Fred

    ingestion_cfg = config.get("ingestion", {})
    series_list = ingestion_cfg.get("macro_series", list(DEFAULT_MACRO_SERIES))
    rate_cfg = ingestion_cfg.get("rate_limits", {})
    retry_cfg = ingestion_cfg.get("retry", {})

    fred_limiter = RateLimiter(float(rate_cfg.get("fred_rps", 5)))
    max_attempts = int(retry_cfg.get("max_attempts", 3))
    backoff_seconds = float(retry_cfg.get("backoff_seconds", 2.0))
    lookback_years = int(ingestion_cfg.get("prices_lookback_years", 10))

    fred = Fred(api_key=fred_key)
    today = date.today()
    default_start = (today - timedelta(days=365 * lookback_years)).isoformat()

    series_updated = 0
    series_skipped = 0
    rows_written = 0

    for series_id in series_list:
        latest_date = get_latest_macro_date(conn, series_id)
        if latest_date is not None:
            obs_start_dt = date.fromisoformat(latest_date) + timedelta(days=1)
            if obs_start_dt > today:
                series_skipped += 1
                continue
            obs_start = obs_start_dt.isoformat()
        else:
            obs_start = default_start

        try:
            series = retry_with_backoff(
                lambda sid=series_id, start=obs_start: fred.get_series(
                    sid, observation_start=start
                ),
                max_attempts=max_attempts,
                backoff_seconds=backoff_seconds,
                rate_limiter=fred_limiter,
                label=f"FRED({series_id})",
            )
        except Exception as exc:
            logger.error("Failed to fetch FRED series %s: %s", series_id, exc)
            continue

        if series is None or series.empty:
            series_skipped += 1
            continue

        rows: list[dict[str, Any]] = []
        for idx, val in series.items():
            if val != val:  # NaN check
                continue
            obs_date = idx.strftime("%Y-%m-%d")
            if latest_date is not None and obs_date <= latest_date:
                continue
            rows.append(
                {
                    "series_id": series_id,
                    "date": obs_date,
                    "value": float(val),
                }
            )

        if rows:
            written = upsert_macro_series(conn, rows)
            rows_written += written
            series_updated += 1
        else:
            series_skipped += 1

    return {
        "series_updated": series_updated,
        "series_skipped": series_skipped,
        "rows_written": rows_written,
    }
