"""Unit tests for Phase 1 incremental ingestion and SQLite repository."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.db.repository import (
    get_active_tickers,
    get_latest_fundamental_filing_date,
    get_latest_macro_date,
    get_latest_news_timestamp,
    get_latest_price_date,
    get_table_counts,
    upsert_daily_prices,
    upsert_fundamentals,
    upsert_macro_series,
    upsert_news_events,
    upsert_tickers,
)
from src.db.schema import get_connection, init_db
from src.ingestion.prices import ingest_prices, latest_completed_trading_date
from src.ingestion.universe import sync_universe


class Phase1RepositoryAndIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_market.db"
        init_db(self.db_path)
        self.conn = get_connection(self.db_path)
        self.config = {
            "database": {"path": str(self.db_path)},
            "universe": {
                "benchmark": "SPY",
                "volatility_symbol": "^VIX",
                "include_sp500": False,
                "include_nasdaq100": False,
                "initial_tickers": ["AAPL", "MSFT"],
            },
            "ingestion": {
                "prices_lookback_years": 1,
                "macro_series": ["FEDFUNDS", "VIXCLS"],
                "rate_limits": {"tiingo_rps": 100, "fred_rps": 100, "sec_edgar_rps": 10, "finnhub_rpm": 600},
                "retry": {"max_attempts": 1, "backoff_seconds": 0.01},
            },
        }

    def tearDown(self) -> None:
        self.conn.close()
        self.tmpdir.cleanup()

    def test_universe_sync_skips_when_already_populated(self) -> None:
        written_first = sync_universe(self.conn, self.config)
        self.assertEqual(written_first, 3)  # AAPL, MSFT, SPY
        self.assertEqual(get_active_tickers(self.conn), ["AAPL", "MSFT", "SPY"])

        written_second = sync_universe(self.conn, self.config)
        self.assertEqual(written_second, 0)

    def test_prices_incremental_and_idempotent_second_run(self) -> None:
        today_trading = latest_completed_trading_date().isoformat()
        yesterday_trading = (
            latest_completed_trading_date(date.fromisoformat(today_trading) - timedelta(days=1))
        ).isoformat()

        fake_tiingo_bars = [
            {
                "date": f"{yesterday_trading}T00:00:00.000Z",
                "open": 100.0,
                "high": 105.0,
                "low": 99.0,
                "close": 104.0,
                "adjClose": 104.0,
                "volume": 1000000,
            },
            {
                "date": f"{today_trading}T00:00:00.000Z",
                "open": 104.0,
                "high": 106.0,
                "low": 103.0,
                "close": 105.5,
                "adjClose": 105.5,
                "volume": 1200000,
            },
        ]

        mock_resp = MagicMock()
        mock_resp.json.return_value = fake_tiingo_bars
        mock_resp.raise_for_status.return_value = None

        fake_yf = types.ModuleType("yfinance")
        fake_yf_ticker = MagicMock()
        fake_yf_ticker.history.return_value = None
        fake_yf.Ticker = MagicMock(return_value=fake_yf_ticker)

        with (
            patch.dict(os.environ, {"TIINGO_API_KEY": "test_tiingo_key"}),
            patch("src.ingestion.prices.requests.get", return_value=mock_resp) as mock_get,
            patch.dict(sys.modules, {"yfinance": fake_yf}),
        ):
            first = ingest_prices(self.conn, ["AAPL"], self.config)
            self.assertEqual(first["symbols_updated"], 2)  # AAPL + SPY
            self.assertEqual(first["rows_written"], 4)
            self.assertEqual(get_latest_price_date(self.conn, "AAPL"), today_trading)
            self.assertEqual(mock_get.call_count, 2)

            # Second immediate run: 0 API calls and 0 rows written
            mock_get.reset_mock()
            second = ingest_prices(self.conn, ["AAPL"], self.config)
            self.assertEqual(second["symbols_updated"], 0)
            self.assertEqual(second["rows_written"], 0)
            self.assertEqual(mock_get.call_count, 0)

    def test_repository_upserts_prevent_duplicates(self) -> None:
        upsert_tickers(self.conn, [{"symbol": "AAPL", "name": "Apple Inc.", "active": 1}])
        upsert_daily_prices(
            self.conn,
            [{"symbol": "AAPL", "date": "2026-12-28", "open": 1, "high": 2, "low": 1, "close": 2, "adj_close": 2, "volume": 100}],
        )
        upsert_macro_series(
            self.conn, [{"series_id": "FEDFUNDS", "date": "2026-12-01", "value": 4.5}]
        )
        upsert_fundamentals(
            self.conn,
            [{"symbol": "AAPL", "filing_date": "2026-11-01", "period_end": "2026-09-30", "revenue": 100.0}],
        )
        inserted_1 = upsert_news_events(
            self.conn,
            [{"symbol": "AAPL", "published_at": "2026-12-28T10:00:00+00:00", "headline": "Test Headline"}],
        )
        inserted_2 = upsert_news_events(
            self.conn,
            [{"symbol": "AAPL", "published_at": "2026-12-28T10:00:00+00:00", "headline": "Test Headline"}],
        )

        self.assertEqual(inserted_1, 1)
        self.assertEqual(inserted_2, 0)
        self.assertEqual(get_latest_macro_date(self.conn, "FEDFUNDS"), "2026-12-01")
        self.assertEqual(get_latest_fundamental_filing_date(self.conn, "AAPL"), "2026-11-01")
        self.assertEqual(get_latest_news_timestamp(self.conn, "AAPL"), "2026-12-28T10:00:00+00:00")

        counts = get_table_counts(self.conn)
        self.assertEqual(counts["news_events"], 1)
        self.assertEqual(counts["daily_prices"], 1)


if __name__ == "__main__":
    unittest.main()
