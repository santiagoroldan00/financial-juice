"""SQLite schema definition and database initialization utilities."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config/settings.yaml")
DEFAULT_DB_PATH = Path("data/market_data.db")

TABLES_SQL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS tickers (
        symbol TEXT PRIMARY KEY,
        name TEXT,
        sector TEXT,
        industry TEXT,
        active INTEGER NOT NULL DEFAULT 1
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS daily_prices (
        symbol TEXT NOT NULL,
        date TEXT NOT NULL,
        open REAL,
        high REAL,
        low REAL,
        close REAL,
        adj_close REAL,
        volume REAL,
        PRIMARY KEY (symbol, date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS fundamentals (
        symbol TEXT NOT NULL,
        filing_date TEXT NOT NULL,
        period_end TEXT NOT NULL,
        form TEXT,
        revenue REAL,
        operating_income REAL,
        net_income REAL,
        fcf REAL,
        total_debt REAL,
        cash REAL,
        ebitda REAL,
        equity REAL,
        shares_outstanding REAL,
        eps REAL,
        roe REAL,
        roic REAL,
        pe_ratio REAL,
        PRIMARY KEY (symbol, filing_date, period_end)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS macro_series (
        series_id TEXT NOT NULL,
        date TEXT NOT NULL,
        value REAL,
        PRIMARY KEY (series_id, date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS news_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        published_at TEXT NOT NULL,
        headline TEXT NOT NULL,
        summary TEXT,
        source TEXT,
        url TEXT,
        UNIQUE (symbol, published_at, headline)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS signals_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        symbol TEXT NOT NULL,
        horizon TEXT NOT NULL,
        score REAL,
        regime TEXT,
        entry_price REAL,
        exit_date TEXT,
        exit_price REAL,
        return_pct REAL,
        rationale TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS earnings_calendar (
        symbol TEXT NOT NULL,
        report_date TEXT NOT NULL,
        eps_estimate REAL,
        revenue_estimate REAL,
        hour TEXT,
        quarter INTEGER,
        year INTEGER,
        PRIMARY KEY (symbol, report_date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS ai_explanations (
        symbol TEXT NOT NULL,
        as_of_date TEXT NOT NULL,
        horizon TEXT NOT NULL,
        resumen_tesis TEXT NOT NULL,
        catalizadores_json TEXT NOT NULL,
        banderas_rojas_json TEXT NOT NULL,
        nivel_conviccion_cualitativa TEXT NOT NULL,
        raw_json TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (symbol, as_of_date, horizon)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS valuations (
        symbol TEXT NOT NULL,
        as_of_date TEXT NOT NULL,
        current_price REAL,
        fv_dcf REAL,
        fv_pe REAL,
        fv_ev_ebitda REAL,
        fv_graham_fcf REAL,
        fair_value REAL,
        fair_value_upside_pct REAL,
        health_score REAL,
        health_label TEXT,
        pillar_profitability REAL,
        pillar_growth REAL,
        pillar_fcf REAL,
        pillar_solvency REAL,
        roic_pct REAL,
        op_margin_pct REAL,
        rev_cagr_pct REAL,
        fcf_cagr_pct REAL,
        fcf_margin_pct REAL,
        net_debt_to_ebitda REAL,
        pe_ratio REAL,
        ev_to_ebitda REAL,
        analyst_target_mean REAL,
        analyst_target_low REAL,
        analyst_target_high REAL,
        analyst_count INTEGER,
        analyst_upside_pct REAL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (symbol, as_of_date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS propicks_picks (
        strategy_id TEXT NOT NULL,
        as_of_date TEXT NOT NULL,
        symbol TEXT NOT NULL,
        rank INTEGER,
        status TEXT NOT NULL,
        strategy_score REAL,
        current_price REAL,
        fair_value REAL,
        fair_value_upside_pct REAL,
        analyst_upside_pct REAL,
        health_score REAL,
        health_label TEXT,
        roic_pct REAL,
        op_margin_pct REAL,
        rev_cagr_pct REAL,
        net_debt_to_ebitda REAL,
        pe_ratio REAL,
        rationale TEXT,
        PRIMARY KEY (strategy_id, as_of_date, symbol)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS propicks_history (
        strategy_id TEXT NOT NULL,
        as_of_date TEXT NOT NULL,
        metrics_json TEXT NOT NULL,
        equity_curve_json TEXT NOT NULL,
        closed_positions_json TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (strategy_id, as_of_date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS holdings_13f (
        fund_id TEXT NOT NULL,
        fund_name TEXT NOT NULL,
        cik TEXT NOT NULL,
        filing_date TEXT NOT NULL,
        period_end TEXT NOT NULL,
        rank INTEGER NOT NULL,
        symbol TEXT,
        issuer_name TEXT NOT NULL,
        cusip TEXT,
        value_usd REAL NOT NULL,
        shares REAL,
        weight_pct REAL NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (fund_id, filing_date, rank)
    );
    """,
)

INDEXES_SQL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_daily_prices_symbol_date ON daily_prices (symbol, date);",
    "CREATE INDEX IF NOT EXISTS idx_fundamentals_symbol_filing ON fundamentals (symbol, filing_date);",
    "CREATE INDEX IF NOT EXISTS idx_macro_series_id_date ON macro_series (series_id, date);",
    "CREATE INDEX IF NOT EXISTS idx_news_events_symbol_published ON news_events (symbol, published_at);",
    "CREATE INDEX IF NOT EXISTS idx_signals_log_symbol_created ON signals_log (symbol, created_at);",
    "CREATE INDEX IF NOT EXISTS idx_signals_log_horizon_created ON signals_log (horizon, created_at);",
    "CREATE INDEX IF NOT EXISTS idx_earnings_calendar_symbol_date ON earnings_calendar (symbol, report_date);",
    "CREATE INDEX IF NOT EXISTS idx_ai_explanations_date_horizon ON ai_explanations (as_of_date, horizon);",
    "CREATE INDEX IF NOT EXISTS idx_valuations_date_symbol ON valuations (as_of_date, symbol);",
    "CREATE INDEX IF NOT EXISTS idx_propicks_picks_strat_date ON propicks_picks (strategy_id, as_of_date);",
    "CREATE INDEX IF NOT EXISTS idx_holdings_13f_fund_date ON holdings_13f (fund_id, filing_date);",
)

FUNDAMENTALS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("form", "TEXT"),
    ("operating_income", "REAL"),
    ("equity", "REAL"),
    ("shares_outstanding", "REAL"),
    ("eps", "REAL"),
)


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate the YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict) or "database" not in config or "universe" not in config:
        raise ValueError(f"Invalid configuration structure in {path}")

    return config


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection ensuring the parent directory exists."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Create all database tables, run lightweight column migrations, and create indexes."""
    path = Path(db_path)
    with get_connection(path) as conn:
        for ddl in TABLES_SQL:
            conn.execute(ddl)

        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(fundamentals);").fetchall()
        }
        for col_name, col_type in FUNDAMENTALS_MIGRATION_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE fundamentals ADD COLUMN {col_name} {col_type};")

        for idx in INDEXES_SQL:
            conn.execute(idx)
        conn.commit()
    return path


def main() -> None:
    """Load configuration, initialize SQLite database, and report created objects."""
    config = load_config(DEFAULT_CONFIG_PATH)
    db_path = config["database"]["path"]
    initialized_path = init_db(db_path)

    with get_connection(initialized_path) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            ).fetchall()
        ]
        indexes = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            ).fetchall()
        ]

    print(f"Config loaded: {len(config['universe'].get('initial_tickers', []))} initial tickers")
    print(f"Database initialized at: {initialized_path}")
    print(f"Tables ({len(tables)}): {', '.join(tables)}")
    print(f"Indexes ({len(indexes)}): {', '.join(indexes)}")


if __name__ == "__main__":
    main()
