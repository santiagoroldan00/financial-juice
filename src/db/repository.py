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


def get_prices_for_symbol(
    conn: sqlite3.Connection,
    symbol: str,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    """Return daily OHLCV rows for a symbol ordered by date ASC, optionally <= end_date."""
    sql = (
        "SELECT symbol, date, open, high, low, close, adj_close, volume "
        "FROM daily_prices WHERE symbol = ?"
    )
    params: list[Any] = [symbol]
    if end_date is not None:
        sql += " AND date <= ?"
        params.append(end_date)
    sql += " ORDER BY date ASC;"
    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "symbol": r[0],
            "date": r[1],
            "open": r[2],
            "high": r[3],
            "low": r[4],
            "close": r[5],
            "adj_close": r[6],
            "volume": r[7],
        }
        for r in rows
    ]


def get_macro_series_up_to(
    conn: sqlite3.Connection,
    series_id: str,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    """Return macro observations for a series ordered by date ASC, optionally <= end_date."""
    sql = "SELECT series_id, date, value FROM macro_series WHERE series_id = ?"
    params: list[Any] = [series_id]
    if end_date is not None:
        sql += " AND date <= ?"
        params.append(end_date)
    sql += " ORDER BY date ASC;"
    rows = conn.execute(sql, params).fetchall()
    return [{"series_id": r[0], "date": r[1], "value": r[2]} for r in rows]


def get_fundamentals_as_of(
    conn: sqlite3.Connection,
    symbol: str,
    as_of_date: str,
) -> list[dict[str, Any]]:
    """Return fundamentals strictly with filing_date <= as_of_date (no look-ahead bias)."""
    rows = conn.execute(
        """
        SELECT symbol, filing_date, period_end, revenue, net_income, fcf,
               total_debt, cash, ebitda, roe, roic, pe_ratio
        FROM fundamentals
        WHERE symbol = ? AND filing_date <= ?
        ORDER BY period_end DESC, filing_date DESC;
        """,
        (symbol, as_of_date),
    ).fetchall()
    return [
        {
            "symbol": r[0],
            "filing_date": r[1],
            "period_end": r[2],
            "revenue": r[3],
            "net_income": r[4],
            "fcf": r[5],
            "total_debt": r[6],
            "cash": r[7],
            "ebitda": r[8],
            "roe": r[9],
            "roic": r[10],
            "pe_ratio": r[11],
        }
        for r in rows
    ]


def get_upcoming_earnings(
    conn: sqlite3.Connection,
    symbol: str,
    as_of_date: str,
    within_days: int = 7,
) -> list[dict[str, Any]]:
    """Return earnings events between as_of_date and as_of_date + within_days."""
    rows = conn.execute(
        """
        SELECT symbol, report_date, eps_estimate, revenue_estimate, hour, quarter, year
        FROM earnings_calendar
        WHERE symbol = ?
          AND report_date >= ?
          AND report_date <= date(?, '+' || ? || ' days')
        ORDER BY report_date ASC;
        """,
        (symbol, as_of_date, as_of_date, int(within_days)),
    ).fetchall()
    return [
        {
            "symbol": r[0],
            "report_date": r[1],
            "eps_estimate": r[2],
            "revenue_estimate": r[3],
            "hour": r[4],
            "quarter": r[5],
            "year": r[6],
        }
        for r in rows
    ]


def get_ticker_metadata(
    conn: sqlite3.Connection,
    symbols: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return ticker metadata keyed by symbol."""
    if symbols is not None:
        sym_list = list(symbols)
        if not sym_list:
            return {}
        placeholders = ",".join("?" for _ in sym_list)
        rows = conn.execute(
            f"SELECT symbol, name, sector, industry, active FROM tickers WHERE symbol IN ({placeholders});",
            sym_list,
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT symbol, name, sector, industry, active FROM tickers WHERE active = 1;"
        ).fetchall()

    return {
        r[0]: {
            "symbol": r[0],
            "name": r[1],
            "sector": r[2],
            "industry": r[3],
            "active": r[4],
        }
        for r in rows
    }


def insert_signals(conn: sqlite3.Connection, signals: Iterable[dict[str, Any]]) -> int:
    """Append generated signals into signals_log (immutable audit trail)."""
    data = [
        (
            s["created_at"],
            s["symbol"],
            s["horizon"],
            s.get("score"),
            s.get("regime"),
            s.get("entry_price"),
            s.get("exit_date"),
            s.get("exit_price"),
            s.get("return_pct"),
            s.get("rationale"),
        )
        for s in signals
        if s.get("created_at") and s.get("symbol") and s.get("horizon")
    ]
    if not data:
        return 0

    conn.executemany(
        """
        INSERT INTO signals_log (
            created_at, symbol, horizon, score, regime,
            entry_price, exit_date, exit_price, return_pct, rationale
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        data,
    )
    conn.commit()
    return len(data)


def get_recent_news(
    conn: sqlite3.Connection,
    symbol: str,
    limit: int = 10,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    """Return the latest N news headlines for a symbol from SQLite."""
    sql = (
        "SELECT symbol, published_at, headline, summary, source, url "
        "FROM news_events WHERE symbol = ?"
    )
    params: list[Any] = [symbol]
    if end_date is not None:
        sql += " AND substr(published_at, 1, 10) <= ?"
        params.append(end_date)
    sql += " ORDER BY published_at DESC LIMIT ?;"
    params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "symbol": r[0],
            "published_at": r[1],
            "headline": r[2],
            "summary": r[3],
            "source": r[4],
            "url": r[5],
        }
        for r in rows
    ]


def get_cached_explanation(
    conn: sqlite3.Connection,
    symbol: str,
    as_of_date: str,
    horizon: str,
) -> dict[str, Any] | None:
    """Return cached AI explanation for (symbol, as_of_date, horizon) if present."""
    import json

    row = conn.execute(
        """
        SELECT symbol, as_of_date, horizon, resumen_tesis,
               catalizadores_json, banderas_rojas_json,
               nivel_conviccion_cualitativa, created_at
        FROM ai_explanations
        WHERE symbol = ? AND as_of_date = ? AND horizon = ?;
        """,
        (symbol, as_of_date, horizon),
    ).fetchone()
    if not row:
        return None
    return {
        "symbol": row[0],
        "as_of_date": row[1],
        "horizon": row[2],
        "resumen_tesis": row[3],
        "catalizadores": json.loads(row[4]),
        "banderas_rojas": json.loads(row[5]),
        "nivel_conviccion_cualitativa": row[6],
        "created_at": row[7],
        "cached": True,
    }


def upsert_ai_explanation(conn: sqlite3.Connection, record: dict[str, Any]) -> int:
    """Persist an AI explanation in SQLite cache."""
    import json

    conn.execute(
        """
        INSERT INTO ai_explanations (
            symbol, as_of_date, horizon, resumen_tesis,
            catalizadores_json, banderas_rojas_json,
            nivel_conviccion_cualitativa, raw_json, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, as_of_date, horizon) DO UPDATE SET
            resumen_tesis = excluded.resumen_tesis,
            catalizadores_json = excluded.catalizadores_json,
            banderas_rojas_json = excluded.banderas_rojas_json,
            nivel_conviccion_cualitativa = excluded.nivel_conviccion_cualitativa,
            raw_json = excluded.raw_json,
            created_at = excluded.created_at;
        """,
        (
            record["symbol"],
            record["as_of_date"],
            record["horizon"],
            record["resumen_tesis"],
            json.dumps(record["catalizadores"], ensure_ascii=False),
            json.dumps(record["banderas_rojas"], ensure_ascii=False),
            record["nivel_conviccion_cualitativa"],
            record.get("raw_json"),
            record["created_at"],
        ),
    )
    conn.commit()
    return 1


def get_all_upcoming_earnings(
    conn: sqlite3.Connection,
    as_of_date: str,
    within_days: int = 14,
) -> list[dict[str, Any]]:
    """Return all upcoming earnings events across all tracked symbols."""
    rows = conn.execute(
        """
        SELECT symbol, report_date, eps_estimate, revenue_estimate, hour, quarter, year
        FROM earnings_calendar
        WHERE report_date >= ?
          AND report_date <= date(?, '+' || ? || ' days')
        ORDER BY report_date ASC, symbol ASC;
        """,
        (as_of_date, as_of_date, int(within_days)),
    ).fetchall()
    return [
        {
            "symbol": r[0],
            "report_date": r[1],
            "eps_estimate": r[2],
            "revenue_estimate": r[3],
            "hour": r[4],
            "quarter": r[5],
            "year": r[6],
        }
        for r in rows
    ]


def get_signals_log(
    conn: sqlite3.Connection,
    horizon: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Return historical signals from signals_log ordered newest first."""
    sql = (
        "SELECT id, created_at, symbol, horizon, score, regime, "
        "entry_price, exit_date, exit_price, return_pct, rationale "
        "FROM signals_log"
    )
    params: list[Any] = []
    if horizon:
        sql += " WHERE horizon = ?"
        params.append(horizon)
    sql += " ORDER BY created_at DESC, id DESC LIMIT ?;"
    params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "id": r[0],
            "created_at": r[1],
            "symbol": r[2],
            "horizon": r[3],
            "score": r[4],
            "regime": r[5],
            "entry_price": r[6],
            "exit_date": r[7],
            "exit_price": r[8],
            "return_pct": r[9],
            "rationale": r[10],
        }
        for r in rows
    ]


def close_open_signals(
    conn: sqlite3.Connection,
    exit_date: str,
    horizon: str | None = None,
) -> int:
    """Close open signals (exit_date IS NULL) using the latest price <= exit_date in SQLite."""
    sql = "SELECT id, symbol, entry_price FROM signals_log WHERE exit_date IS NULL"
    params: list[Any] = []
    if horizon:
        sql += " AND horizon = ?"
        params.append(horizon)
    open_rows = conn.execute(sql, params).fetchall()
    if not open_rows:
        return 0

    closed = 0
    for sig_id, symbol, entry_price in open_rows:
        px_row = conn.execute(
            "SELECT close FROM daily_prices WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1;",
            (symbol, exit_date),
        ).fetchone()
        if not px_row or px_row[0] is None:
            continue
        exit_px = float(px_row[0])
        ret_pct = (
            round(((exit_px / float(entry_price)) - 1.0) * 100.0, 2)
            if entry_price and float(entry_price) > 0
            else None
        )
        conn.execute(
            """
            UPDATE signals_log
            SET exit_date = ?, exit_price = ?, return_pct = ?
            WHERE id = ?;
            """,
            (exit_date, round(exit_px, 4), ret_pct, sig_id),
        )
        closed += 1
    conn.commit()
    return closed
