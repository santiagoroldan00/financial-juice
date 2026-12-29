"""Unit tests for Phase 5 automation, Telegram notifier, and paper trading signal lifecycle."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.alerts.notifier import format_pipeline_summary, send_telegram_message
from src.db.repository import (
    close_open_signals,
    get_signals_log,
    insert_signals,
    upsert_daily_prices,
)
from src.db.schema import get_connection, init_db


class Phase5AutomationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_phase5.db"
        init_db(self.db_path)
        self.conn = get_connection(self.db_path)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmpdir.cleanup()

    def test_close_open_signals_updates_return_pct(self) -> None:
        insert_signals(
            self.conn,
            [
                {
                    "created_at": "2026-11-30T00:00:00+00:00",
                    "symbol": "AAPL",
                    "horizon": "medium_term",
                    "score": 80.0,
                    "regime": "RISK_ON",
                    "entry_price": 200.0,
                    "rationale": "Test winner",
                },
                {
                    "created_at": "2026-11-30T00:00:00+00:00",
                    "symbol": "MSFT",
                    "horizon": "medium_term",
                    "score": 75.0,
                    "regime": "RISK_ON",
                    "entry_price": 400.0,
                    "rationale": "Test loser",
                },
            ],
        )
        upsert_daily_prices(
            self.conn,
            [
                {"symbol": "AAPL", "date": "2026-12-29", "close": 220.0, "adj_close": 220.0},
                {"symbol": "MSFT", "date": "2026-12-29", "close": 380.0, "adj_close": 380.0},
            ],
        )

        closed = close_open_signals(self.conn, exit_date="2026-12-29")
        self.assertEqual(closed, 2)

        logs = get_signals_log(self.conn)
        by_sym = {r["symbol"]: r for r in logs}
        self.assertEqual(by_sym["AAPL"]["return_pct"], 10.0)
        self.assertEqual(by_sym["MSFT"]["return_pct"], -5.0)
        self.assertEqual(by_sym["AAPL"]["exit_date"], "2026-12-29")

    def test_telegram_notifier_handles_unconfigured_and_success(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(send_telegram_message("hello"))

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        with (
            patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "999"}),
            patch("src.alerts.notifier.requests.post", return_value=mock_resp) as mock_post,
        ):
            self.assertTrue(send_telegram_message("Test summary"))
            self.assertEqual(mock_post.call_count, 1)

        msg = format_pipeline_summary(
            "Test",
            {"regime": "RISK_ON", "regime_score": 2.0, "spy_price": 500.0, "vix_level": 14.0},
            {"Mediano": [{"symbol": "V", "score": 75.6}]},
        )
        self.assertIn("RISK_ON", msg)
        self.assertIn("V(75.6)", msg)


if __name__ == "__main__":
    unittest.main()
