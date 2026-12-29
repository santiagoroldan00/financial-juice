"""Unit tests for Phase 4 AI explainability, SQLite caching, and network fault tolerance."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ai_analyst.explainer import explain_top_picks
from src.db.repository import upsert_news_events
from src.db.schema import get_connection, init_db


class Phase4ExplainerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_phase4.db"
        init_db(self.db_path)
        self.conn = get_connection(self.db_path)
        self.picks = [
            {"symbol": "AAPL", "score": 82.5, "rationale": "Strong ROIC and momentum"},
            {"symbol": "MSFT", "score": 78.0, "rationale": "Consistent cloud growth"},
        ]
        upsert_news_events(
            self.conn,
            [
                {
                    "symbol": "AAPL",
                    "published_at": "2026-12-28T12:00:00+00:00",
                    "headline": "Apple expands services revenue",
                }
            ],
        )

    def tearDown(self) -> None:
        self.conn.close()
        self.tmpdir.cleanup()

    def test_llm_success_and_sqlite_cache_hit(self) -> None:
        valid_json = json.dumps(
            {
                "resumen_tesis": "Líder en rentabilidad con flujo de caja sólido.",
                "catalizadores": ["Expansión de servicios", "Recompras de acciones"],
                "banderas_rojas": ["Presión regulatoria en Europa"],
                "nivel_conviccion_cualitativa": "ALTO",
            }
        )
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": valid_json}]}}]
        }

        with (
            patch.dict(os.environ, {"LLM_API_KEY": "AIza_test_key"}),
            patch("src.ai_analyst.explainer.requests.post", return_value=mock_resp) as mock_post,
        ):
            first = explain_top_picks(
                self.conn,
                self.picks,
                horizon="medium_term",
                as_of_date="2026-12-29",
                include_sec_excerpts=False,
            )
            self.assertEqual(len(first), 2)
            self.assertEqual(first[0]["nivel_conviccion_cualitativa"], "ALTO")
            self.assertFalse(first[0]["cached"])
            self.assertEqual(mock_post.call_count, 2)

            # Second call on same date/horizon must hit SQLite cache with 0 LLM calls
            mock_post.reset_mock()
            second = explain_top_picks(
                self.conn,
                self.picks,
                horizon="medium_term",
                as_of_date="2026-12-29",
                include_sec_excerpts=False,
            )
            self.assertTrue(second[0]["cached"])
            self.assertEqual(mock_post.call_count, 0)

    def test_network_failure_graceful_fallback(self) -> None:
        with (
            patch.dict(os.environ, {"LLM_API_KEY": "AIza_test_key"}),
            patch("src.ai_analyst.explainer.requests.post", side_effect=ConnectionError("Network down")),
        ):
            res = explain_top_picks(
                self.conn,
                self.picks,
                horizon="long_term",
                as_of_date="2026-12-29",
                include_sec_excerpts=False,
            )
            self.assertEqual(len(res), 2)
            self.assertTrue(res[0]["fallback"])
            self.assertIn(res[0]["nivel_conviccion_cualitativa"], ("ALTO", "MEDIO", "PRECAUCION"))


if __name__ == "__main__":
    unittest.main()
