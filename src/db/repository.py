"""Incremental SQLite repository (UPSERTs and state queries)."""

from __future__ import annotations

import sqlite3
from typing import Any, Iterable


def upsert_tickers(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert or update ticker metadata. Returns number of processed rows."""
    data = [
        (
            r["symbol"],
            r.get("name"),
            r.get("sector"),
            r.get("industry"),
            int(r.get("active", 1)),
        )
        for r in rows
        if r.get("symbol")
    ]
    if not data:
        return 0

    conn.executemany(
        """
        INSERT INTO tickers (symbol, name, sector, industry, active)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(symbol) DO UPDATE SET
            name = COALESCE(excluded.name, tickers.name),
            sector = COALESCE(excluded.sector, tickers.sector),
            industry = COALESCE(excluded.industry, tickers.industry),
            active = excluded.active;
        """,
        data,
    )
    conn.commit()
    return len(data)


def get_active_tickers(conn: sqlite3.Connection, limit: int | None = None) -> list[str]:
    """Return active ticker symbols ordered alphabetically."""
    sql = "SELECT symbol FROM tickers WHERE active = 1 ORDER BY symbol ASC"
    params: tuple[Any, ...] = ()
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params = (limit,)
    rows = conn.execute(sql, params).fetchall()
    return [row[0] for row in rows]


def get_latest_price_date(conn: sqlite3.Connection, symbol: str) -> str | None:
    """Return the latest YYYY-MM-DD date stored for a symbol in daily_prices."""
    row = conn.execute(
        "SELECT MAX(date) FROM daily_prices WHERE symbol = ?;",
        (symbol,),
    ).fetchone()
    return row[0] if row and row[0] else None


def upsert_daily_prices(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert or update daily OHLCV bars. Returns number of rows written."""
    data = [
        (
            r["symbol"],
            r["date"],
            r.get("open"),
            r.get("high"),
            r.get("low"),
            r.get("close"),
            r.get("adj_close"),
            r.get("volume"),
        )
        for r in rows
        if r.get("symbol") and r.get("date")
    ]
    if not data:
        return 0

    conn.executemany(
        """
        INSERT INTO daily_prices (symbol, date, open, high, low, close, adj_close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, date) DO UPDATE SET
            open = excluded.open,
            high = excluded.high,
            low = excluded.low,
            close = excluded.close,
            adj_close = excluded.adj_close,
            volume = excluded.volume;
        """,
        data,
    )
    conn.commit()
    return len(data)


def get_latest_macro_date(conn: sqlite3.Connection, series_id: str) -> str | None:
    """Return the latest YYYY-MM-DD date stored for a FRED series."""
    row = conn.execute(
        "SELECT MAX(date) FROM macro_series WHERE series_id = ?;",
        (series_id,),
    ).fetchone()
    return row[0] if row and row[0] else None


def upsert_macro_series(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert or update macro series observations. Returns number of rows written."""
    data = [
        (r["series_id"], r["date"], r.get("value"))
        for r in rows
        if r.get("series_id") and r.get("date")
    ]
    if not data:
        return 0

    conn.executemany(
        """
        INSERT INTO macro_series (series_id, date, value)
        VALUES (?, ?, ?)
        ON CONFLICT(series_id, date) DO UPDATE SET
            value = excluded.value;
        """,
        data,
    )
    conn.commit()
    return len(data)


def get_latest_fundamental_filing_date(conn: sqlite3.Connection, symbol: str) -> str | None:
    """Return the latest SEC filing_date stored for a symbol."""
    row = conn.execute(
        "SELECT MAX(filing_date) FROM fundamentals WHERE symbol = ?;",
        (symbol,),
    ).fetchone()
    return row[0] if row and row[0] else None


def upsert_fundamentals(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert or update fundamental records keyed by (symbol, filing_date, period_end)."""
    data = [
        (
            r["symbol"],
            r["filing_date"],
            r["period_end"],
            r.get("revenue"),
            r.get("net_income"),
            r.get("fcf"),
            r.get("total_debt"),
            r.get("cash"),
            r.get("ebitda"),
            r.get("roe"),
            r.get("roic"),
            r.get("pe_ratio"),
        )
        for r in rows
        if r.get("symbol") and r.get("filing_date") and r.get("period_end")
    ]
    if not data:
        return 0

    conn.executemany(
        """
        INSERT INTO fundamentals (
            symbol, filing_date, period_end, revenue, net_income, fcf,
            total_debt, cash, ebitda, roe, roic, pe_ratio
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, filing_date, period_end) DO UPDATE SET
            revenue = COALESCE(excluded.revenue, fundamentals.revenue),
            net_income = COALESCE(excluded.net_income, fundamentals.net_income),
            fcf = COALESCE(excluded.fcf, fundamentals.fcf),
            total_debt = COALESCE(excluded.total_debt, fundamentals.total_debt),
            cash = COALESCE(excluded.cash, fundamentals.cash),
            ebitda = COALESCE(excluded.ebitda, fundamentals.ebitda),
            roe = COALESCE(excluded.roe, fundamentals.roe),
            roic = COALESCE(excluded.roic, fundamentals.roic),
            pe_ratio = COALESCE(excluded.pe_ratio, fundamentals.pe_ratio);
        """,
        data,
    )
    conn.commit()
    return len(data)


def get_latest_news_timestamp(conn: sqlite3.Connection, symbol: str) -> str | None:
    """Return the latest published_at ISO timestamp stored for a symbol."""
    row = conn.execute(
        "SELECT MAX(published_at) FROM news_events WHERE symbol = ?;",
        (symbol,),
    ).fetchone()
    return row[0] if row and row[0] else None


def upsert_news_events(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert news events ignoring duplicates on (symbol, published_at, headline).

    Returns the actual number of newly inserted rows.
    """
    data = [
        (
            r["symbol"],
            r["published_at"],
            r["headline"],
            r.get("summary"),
            r.get("source"),
            r.get("url"),
        )
        for r in rows
        if r.get("symbol") and r.get("published_at") and r.get("headline")
    ]
    if not data:
        return 0

    before = conn.total_changes
    conn.executemany(
        """
        INSERT OR IGNORE INTO news_events (
            symbol, published_at, headline, summary, source, url
        )
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        data,
    )
    conn.commit()
    return conn.total_changes - before


def upsert_earnings_calendar(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert or update upcoming/historical earnings dates. Returns number of rows written."""
    data = [
        (
            r["symbol"],
            r["report_date"],
            r.get("eps_estimate"),
            r.get("revenue_estimate"),
            r.get("hour"),
            r.get("quarter"),
            r.get("year"),
        )
        for r in rows
        if r.get("symbol") and r.get("report_date")
    ]
    if not data:
        return 0

    conn.executemany(
        """
        INSERT INTO earnings_calendar (
            symbol, report_date, eps_estimate, revenue_estimate, hour, quarter, year
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, report_date) DO UPDATE SET
            eps_estimate = COALESCE(excluded.eps_estimate, earnings_calendar.eps_estimate),
            revenue_estimate = COALESCE(excluded.revenue_estimate, earnings_calendar.revenue_estimate),
            hour = COALESCE(excluded.hour, earnings_calendar.hour),
            quarter = COALESCE(excluded.quarter, earnings_calendar.quarter),
            year = COALESCE(excluded.year, earnings_calendar.year);
        """,
        data,
    )
    conn.commit()
    return len(data)


def get_table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Return row counts for all main tables."""
    tables = (
        "tickers",
        "daily_prices",
        "fundamentals",
        "macro_series",
        "news_events",
        "earnings_calendar",
        "signals_log",
    )
    counts: dict[str, int] = {}
    for table in tables:
        row = conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()
        counts[table] = int(row[0]) if row else 0
    return counts
