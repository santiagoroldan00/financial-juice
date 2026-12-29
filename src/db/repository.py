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


def get_latest_fundamental_filing_date(
    conn: sqlite3.Connection,
    symbol: str,
    form: str | None = None,
    require_fcf: bool = False,
) -> str | None:
    """Return the latest SEC filing_date stored for a symbol (optionally filtered by form)."""
    sql = "SELECT MAX(filing_date) FROM fundamentals WHERE symbol = ?"
    params: list[Any] = [symbol]
    if form is not None:
        sql += " AND form = ?"
        params.append(form)
    if require_fcf:
        sql += " AND fcf IS NOT NULL"
    row = conn.execute(sql + ";", params).fetchone()
    return row[0] if row and row[0] else None


def upsert_fundamentals(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert or update fundamental records keyed by (symbol, filing_date, period_end)."""
    data = [
        (
            r["symbol"],
            r["filing_date"],
            r["period_end"],
            r.get("form"),
            r.get("revenue"),
            r.get("operating_income"),
            r.get("net_income"),
            r.get("fcf"),
            r.get("total_debt"),
            r.get("cash"),
            r.get("ebitda"),
            r.get("equity"),
            r.get("shares_outstanding"),
            r.get("eps"),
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
            symbol, filing_date, period_end, form, revenue, operating_income,
            net_income, fcf, total_debt, cash, ebitda, equity,
            shares_outstanding, eps, roe, roic, pe_ratio
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, filing_date, period_end) DO UPDATE SET
            form = COALESCE(excluded.form, fundamentals.form),
            revenue = COALESCE(excluded.revenue, fundamentals.revenue),
            operating_income = COALESCE(excluded.operating_income, fundamentals.operating_income),
            net_income = COALESCE(excluded.net_income, fundamentals.net_income),
            fcf = COALESCE(excluded.fcf, fundamentals.fcf),
            total_debt = COALESCE(excluded.total_debt, fundamentals.total_debt),
            cash = COALESCE(excluded.cash, fundamentals.cash),
            ebitda = COALESCE(excluded.ebitda, fundamentals.ebitda),
            equity = COALESCE(excluded.equity, fundamentals.equity),
            shares_outstanding = COALESCE(excluded.shares_outstanding, fundamentals.shares_outstanding),
            eps = COALESCE(excluded.eps, fundamentals.eps),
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
        "valuations",
    )
    counts: dict[str, int] = {}
    for table in tables:
        try:
            row = conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()
            counts[table] = int(row[0]) if row else 0
        except sqlite3.OperationalError:
            counts[table] = 0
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
    form: str | None = None,
) -> list[dict[str, Any]]:
    """Return fundamentals strictly with filing_date <= as_of_date (no look-ahead bias)."""
    sql = """
        SELECT symbol, filing_date, period_end, form, revenue, operating_income,
               net_income, fcf, total_debt, cash, ebitda, equity,
               shares_outstanding, eps, roe, roic, pe_ratio
        FROM fundamentals
        WHERE symbol = ? AND filing_date <= ?
    """
    params: list[Any] = [symbol, as_of_date]
    if form is not None:
        sql += " AND form = ?"
        params.append(form)
    sql += " ORDER BY period_end DESC, filing_date DESC;"

    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "symbol": r[0],
            "filing_date": r[1],
            "period_end": r[2],
            "form": r[3],
            "revenue": r[4],
            "operating_income": r[5],
            "net_income": r[6],
            "fcf": r[7],
            "total_debt": r[8],
            "cash": r[9],
            "ebitda": r[10],
            "equity": r[11],
            "shares_outstanding": r[12],
            "eps": r[13],
            "roe": r[14],
            "roic": r[15],
            "pe_ratio": r[16],
        }
        for r in rows
    ]


def get_annual_fundamentals_as_of(
    conn: sqlite3.Connection,
    symbol: str,
    as_of_date: str,
) -> list[dict[str, Any]]:
    """Return strictly annual (10-K) fundamentals with filing_date <= as_of_date, deduplicated by period_end.

    Never mixes quarterly (10-Q) rows with annual (10-K) rows.
    If legacy rows exist with `form IS NULL`, separates annual from quarterly rows by
    detecting full-year revenue scale (>= 2.2x median quarterly revenue) when mixed rows exist.
    """
    all_rows = get_fundamentals_as_of(conn, symbol, as_of_date)
    if not all_rows:
        return []

    annual_forms = {"10-K", "10-K/A", "20-F", "40-F"}
    explicit_annual = [
        r for r in all_rows if (r.get("form") or "").upper() in annual_forms
    ]
    if explicit_annual:
        candidates = explicit_annual
    else:
        # Legacy DB rows where form IS NULL: exclude explicitly tagged 10-Q and detect 10-K scale
        untagged = [
            r for r in all_rows if not r.get("form")
        ]
        revs = sorted(
            float(r["revenue"])
            for r in untagged
            if r.get("revenue") is not None and float(r["revenue"]) > 0
        )
        if len(revs) >= 4 and revs[-1] >= 2.2 * revs[len(revs) // 2]:
            threshold = 2.2 * revs[len(revs) // 2]
            candidates = [
                r
                for r in untagged
                if r.get("revenue") is not None and float(r["revenue"]) >= threshold
            ]
        else:
            candidates = untagged

    seen_years: set[str] = set()
    unique_annual: list[dict[str, Any]] = []
    for rec in candidates:
        pe = rec.get("period_end")
        if not pe:
            continue
        if pe not in seen_years:
            seen_years.add(pe)
            unique_annual.append(rec)
    unique_annual.sort(key=lambda r: r["period_end"], reverse=True)
    return unique_annual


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


def get_latest_explanation_for_symbol(
    conn: sqlite3.Connection,
    symbol: str,
    preferred_horizon: str | None = None,
) -> dict[str, Any] | None:
    """Return the most recent cached AI explanation for a symbol (preferring preferred_horizon if available)."""
    import json

    if preferred_horizon:
        row = conn.execute(
            """
            SELECT symbol, as_of_date, horizon, resumen_tesis,
                   catalizadores_json, banderas_rojas_json,
                   nivel_conviccion_cualitativa, created_at
            FROM ai_explanations
            WHERE symbol = ? AND horizon = ?
            ORDER BY as_of_date DESC, created_at DESC LIMIT 1;
            """,
            (symbol, preferred_horizon),
        ).fetchone()
        if row:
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

    row = conn.execute(
        """
        SELECT symbol, as_of_date, horizon, resumen_tesis,
               catalizadores_json, banderas_rojas_json,
               nivel_conviccion_cualitativa, created_at
        FROM ai_explanations
        WHERE symbol = ?
        ORDER BY as_of_date DESC, created_at DESC LIMIT 1;
        """,
        (symbol,),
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


def upsert_valuations(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert or update Fair Value, Financial Health, and Analyst Target snapshots."""
    data = [
        (
            r["symbol"],
            r["as_of_date"],
            r.get("current_price"),
            r.get("fv_dcf"),
            r.get("fv_pe"),
            r.get("fv_ev_ebitda"),
            r.get("fv_graham_fcf"),
            r.get("fair_value"),
            r.get("fair_value_upside_pct"),
            r.get("health_score"),
            r.get("health_label"),
            r.get("pillar_profitability"),
            r.get("pillar_growth"),
            r.get("pillar_fcf"),
            r.get("pillar_solvency"),
            r.get("roic_pct"),
            r.get("op_margin_pct"),
            r.get("rev_cagr_pct"),
            r.get("fcf_cagr_pct"),
            r.get("fcf_margin_pct"),
            r.get("net_debt_to_ebitda"),
            r.get("pe_ratio"),
            r.get("ev_to_ebitda"),
            r.get("analyst_target_mean"),
            r.get("analyst_target_low"),
            r.get("analyst_target_high"),
            r.get("analyst_count"),
            r.get("analyst_upside_pct"),
            r["updated_at"],
        )
        for r in rows
        if r.get("symbol") and r.get("as_of_date")
    ]
    if not data:
        return 0

    conn.executemany(
        """
        INSERT INTO valuations (
            symbol, as_of_date, current_price,
            fv_dcf, fv_pe, fv_ev_ebitda, fv_graham_fcf,
            fair_value, fair_value_upside_pct,
            health_score, health_label,
            pillar_profitability, pillar_growth, pillar_fcf, pillar_solvency,
            roic_pct, op_margin_pct, rev_cagr_pct, fcf_cagr_pct, fcf_margin_pct,
            net_debt_to_ebitda, pe_ratio, ev_to_ebitda,
            analyst_target_mean, analyst_target_low, analyst_target_high,
            analyst_count, analyst_upside_pct, updated_at
        )
        VALUES (
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?,
            ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?
        )
        ON CONFLICT(symbol, as_of_date) DO UPDATE SET
            current_price = excluded.current_price,
            fv_dcf = excluded.fv_dcf,
            fv_pe = excluded.fv_pe,
            fv_ev_ebitda = excluded.fv_ev_ebitda,
            fv_graham_fcf = excluded.fv_graham_fcf,
            fair_value = excluded.fair_value,
            fair_value_upside_pct = excluded.fair_value_upside_pct,
            health_score = excluded.health_score,
            health_label = excluded.health_label,
            pillar_profitability = excluded.pillar_profitability,
            pillar_growth = excluded.pillar_growth,
            pillar_fcf = excluded.pillar_fcf,
            pillar_solvency = excluded.pillar_solvency,
            roic_pct = excluded.roic_pct,
            op_margin_pct = excluded.op_margin_pct,
            rev_cagr_pct = excluded.rev_cagr_pct,
            fcf_cagr_pct = excluded.fcf_cagr_pct,
            fcf_margin_pct = excluded.fcf_margin_pct,
            net_debt_to_ebitda = excluded.net_debt_to_ebitda,
            pe_ratio = excluded.pe_ratio,
            ev_to_ebitda = excluded.ev_to_ebitda,
            analyst_target_mean = COALESCE(excluded.analyst_target_mean, valuations.analyst_target_mean),
            analyst_target_low = COALESCE(excluded.analyst_target_low, valuations.analyst_target_low),
            analyst_target_high = COALESCE(excluded.analyst_target_high, valuations.analyst_target_high),
            analyst_count = COALESCE(excluded.analyst_count, valuations.analyst_count),
            analyst_upside_pct = COALESCE(excluded.analyst_upside_pct, valuations.analyst_upside_pct),
            updated_at = excluded.updated_at;
        """,
        data,
    )
    conn.commit()
    return len(data)


def get_latest_valuations(
    conn: sqlite3.Connection,
    symbols: Iterable[str] | None = None,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """Return the most recent valuation snapshot per symbol (optionally <= as_of_date)."""
    date_filter = "WHERE as_of_date <= ?" if as_of_date else ""
    params: list[Any] = [as_of_date] if as_of_date else []

    sql = f"""
        SELECT v.symbol, v.as_of_date, v.current_price,
               v.fv_dcf, v.fv_pe, v.fv_ev_ebitda, v.fv_graham_fcf,
               v.fair_value, v.fair_value_upside_pct,
               v.health_score, v.health_label,
               v.pillar_profitability, v.pillar_growth, v.pillar_fcf, v.pillar_solvency,
               v.roic_pct, v.op_margin_pct, v.rev_cagr_pct, v.fcf_cagr_pct, v.fcf_margin_pct,
               v.net_debt_to_ebitda, v.pe_ratio, v.ev_to_ebitda,
               v.analyst_target_mean, v.analyst_target_low, v.analyst_target_high,
               v.analyst_count, v.analyst_upside_pct, v.updated_at
        FROM valuations v
        INNER JOIN (
            SELECT symbol, MAX(as_of_date) AS max_date
            FROM valuations
            {date_filter}
            GROUP BY symbol
        ) latest ON v.symbol = latest.symbol AND v.as_of_date = latest.max_date
    """
    if symbols is not None:
        sym_list = list(symbols)
        if not sym_list:
            return []
        placeholders = ",".join("?" for _ in sym_list)
        sql += f" WHERE v.symbol IN ({placeholders})"
        params.extend(sym_list)
    sql += " ORDER BY v.symbol ASC;"

    rows = conn.execute(sql, params).fetchall()
    cols = (
        "symbol", "as_of_date", "current_price",
        "fv_dcf", "fv_pe", "fv_ev_ebitda", "fv_graham_fcf",
        "fair_value", "fair_value_upside_pct",
        "health_score", "health_label",
        "pillar_profitability", "pillar_growth", "pillar_fcf", "pillar_solvency",
        "roic_pct", "op_margin_pct", "rev_cagr_pct", "fcf_cagr_pct", "fcf_margin_pct",
        "net_debt_to_ebitda", "pe_ratio", "ev_to_ebitda",
        "analyst_target_mean", "analyst_target_low", "analyst_target_high",
        "analyst_count", "analyst_upside_pct", "updated_at",
    )
    return [dict(zip(cols, r)) for r in rows]


def upsert_propicks_picks(
    conn: sqlite3.Connection,
    strategy_id: str,
    as_of_date: str,
    rows: Iterable[dict[str, Any]],
) -> int:
    """Replace or upsert monthly ProPicks selections (active + exits) for (strategy_id, as_of_date)."""
    conn.execute(
        "DELETE FROM propicks_picks WHERE strategy_id = ? AND as_of_date = ?;",
        (strategy_id, as_of_date),
    )
    data = [
        (
            strategy_id,
            as_of_date,
            r["symbol"],
            r.get("rank"),
            r["status"],
            r.get("strategy_score"),
            r.get("current_price"),
            r.get("fair_value"),
            r.get("fair_value_upside_pct"),
            r.get("analyst_upside_pct"),
            r.get("health_score"),
            r.get("health_label"),
            r.get("roic_pct"),
            r.get("op_margin_pct"),
            r.get("rev_cagr_pct"),
            r.get("net_debt_to_ebitda"),
            r.get("pe_ratio"),
            r.get("rationale"),
        )
        for r in rows
        if r.get("symbol") and r.get("status")
    ]
    if data:
        conn.executemany(
            """
            INSERT INTO propicks_picks (
                strategy_id, as_of_date, symbol, rank, status, strategy_score,
                current_price, fair_value, fair_value_upside_pct, analyst_upside_pct,
                health_score, health_label, roic_pct, op_margin_pct, rev_cagr_pct,
                net_debt_to_ebitda, pe_ratio, rationale
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            data,
        )
    conn.commit()
    return len(data)


def get_latest_propicks_picks(
    conn: sqlite3.Connection,
    strategy_id: str,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """Return the latest monthly ProPicks list (including SALIDA rows) for a strategy."""
    if as_of_date:
        date_row = conn.execute(
            "SELECT MAX(as_of_date) FROM propicks_picks WHERE strategy_id = ? AND as_of_date <= ?;",
            (strategy_id, as_of_date),
        ).fetchone()
    else:
        date_row = conn.execute(
            "SELECT MAX(as_of_date) FROM propicks_picks WHERE strategy_id = ?;",
            (strategy_id,),
        ).fetchone()

    target_date = date_row[0] if date_row and date_row[0] else None
    if not target_date:
        return []

    rows = conn.execute(
        """
        SELECT strategy_id, as_of_date, symbol, rank, status, strategy_score,
               current_price, fair_value, fair_value_upside_pct, analyst_upside_pct,
               health_score, health_label, roic_pct, op_margin_pct, rev_cagr_pct,
               net_debt_to_ebitda, pe_ratio, rationale
        FROM propicks_picks
        WHERE strategy_id = ? AND as_of_date = ?
        ORDER BY CASE WHEN status = 'SALIDA' THEN 1 ELSE 0 END ASC,
                 COALESCE(rank, 999) ASC,
                 symbol ASC;
        """,
        (strategy_id, target_date),
    ).fetchall()
    cols = (
        "strategy_id", "as_of_date", "symbol", "rank", "status", "strategy_score",
        "current_price", "fair_value", "fair_value_upside_pct", "analyst_upside_pct",
        "health_score", "health_label", "roic_pct", "op_margin_pct", "rev_cagr_pct",
        "net_debt_to_ebitda", "pe_ratio", "rationale",
    )
    return [dict(zip(cols, r)) for r in rows]


def upsert_propicks_history(
    conn: sqlite3.Connection,
    strategy_id: str,
    as_of_date: str,
    metrics: dict[str, Any],
    equity_curve: list[dict[str, Any]],
    closed_positions: list[dict[str, Any]],
    updated_at: str,
) -> int:
    """Persist backtest curve, metrics, and closed historical positions for a ProPicks strategy."""
    import json

    conn.execute(
        """
        INSERT INTO propicks_history (
            strategy_id, as_of_date, metrics_json, equity_curve_json,
            closed_positions_json, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(strategy_id, as_of_date) DO UPDATE SET
            metrics_json = excluded.metrics_json,
            equity_curve_json = excluded.equity_curve_json,
            closed_positions_json = excluded.closed_positions_json,
            updated_at = excluded.updated_at;
        """,
        (
            strategy_id,
            as_of_date,
            json.dumps(metrics, ensure_ascii=False),
            json.dumps(equity_curve, ensure_ascii=False),
            json.dumps(closed_positions, ensure_ascii=False),
            updated_at,
        ),
    )
    conn.commit()
    return 1


def get_latest_propicks_history(
    conn: sqlite3.Connection,
    strategy_id: str,
    as_of_date: str | None = None,
) -> dict[str, Any] | None:
    """Return latest stored backtest metrics, equity curve, and closed positions for a strategy."""
    import json

    if as_of_date:
        row = conn.execute(
            """
            SELECT strategy_id, as_of_date, metrics_json, equity_curve_json,
                   closed_positions_json, updated_at
            FROM propicks_history
            WHERE strategy_id = ? AND as_of_date <= ?
            ORDER BY as_of_date DESC LIMIT 1;
            """,
            (strategy_id, as_of_date),
        ).fetchone()
    else:
        row = conn.execute(
            """
            SELECT strategy_id, as_of_date, metrics_json, equity_curve_json,
                   closed_positions_json, updated_at
            FROM propicks_history
            WHERE strategy_id = ?
            ORDER BY as_of_date DESC LIMIT 1;
            """,
            (strategy_id,),
        ).fetchone()

    if not row:
        return None
    return {
        "strategy_id": row[0],
        "as_of_date": row[1],
        "metrics": json.loads(row[2]),
        "equity_curve": json.loads(row[3]),
        "closed_positions": json.loads(row[4]),
        "updated_at": row[5],
    }


def upsert_holdings_13f(
    conn: sqlite3.Connection,
    fund_id: str,
    filing_date: str,
    rows: Iterable[dict[str, Any]],
) -> int:
    """Replace or insert top 13F holdings for (fund_id, filing_date)."""
    conn.execute(
        "DELETE FROM holdings_13f WHERE fund_id = ? AND filing_date = ?;",
        (fund_id, filing_date),
    )
    data = [
        (
            fund_id,
            r["fund_name"],
            r["cik"],
            filing_date,
            r["period_end"],
            int(r["rank"]),
            r.get("symbol"),
            r["issuer_name"],
            r.get("cusip"),
            float(r["value_usd"]),
            r.get("shares"),
            float(r["weight_pct"]),
            r["updated_at"],
        )
        for r in rows
    ]
    if data:
        conn.executemany(
            """
            INSERT INTO holdings_13f (
                fund_id, fund_name, cik, filing_date, period_end,
                rank, symbol, issuer_name, cusip, value_usd, shares,
                weight_pct, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            data,
        )
    conn.commit()
    return len(data)


def get_latest_holdings_13f(
    conn: sqlite3.Connection,
    fund_id: str,
) -> list[dict[str, Any]]:
    """Return the latest stored Form 13F holdings for a fund ordered by rank ASC."""
    date_row = conn.execute(
        "SELECT MAX(filing_date) FROM holdings_13f WHERE fund_id = ?;",
        (fund_id,),
    ).fetchone()
    latest_filing = date_row[0] if date_row and date_row[0] else None
    if not latest_filing:
        return []

    rows = conn.execute(
        """
        SELECT fund_id, fund_name, cik, filing_date, period_end,
               rank, symbol, issuer_name, cusip, value_usd, shares,
               weight_pct, updated_at
        FROM holdings_13f
        WHERE fund_id = ? AND filing_date = ?
        ORDER BY rank ASC;
        """,
        (fund_id, latest_filing),
    ).fetchall()
    cols = (
        "fund_id", "fund_name", "cik", "filing_date", "period_end",
        "rank", "symbol", "issuer_name", "cusip", "value_usd", "shares",
        "weight_pct", "updated_at",
    )
    return [dict(zip(cols, r)) for r in rows]
