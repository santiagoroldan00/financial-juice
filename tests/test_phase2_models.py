"""Unit tests for Phase 2 scoring models, macro regime, and look-ahead bias prevention."""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from src.db.repository import (
    upsert_daily_prices,
    upsert_earnings_calendar,
    upsert_fundamentals,
    upsert_macro_series,
    upsert_tickers,
)
from src.db.schema import get_connection, init_db
from src.models.long_term import score_long_term
from src.models.macro_regime import evaluate_macro_regime
from src.models.scorer import run_scoring_pipeline


class Phase2ModelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_phase2.db"
        init_db(self.db_path)
        self.conn = get_connection(self.db_path)
        self.config = {
            "database": {"path": str(self.db_path)},
            "universe": {
                "benchmark": "SPY",
                "volatility_symbol": "^VIX",
                "initial_tickers": [f"T{i:02d}" for i in range(1, 13)],
            },
            "models": {
                "top_n": 10,
                "macro_regime": {"sma_period": 200, "vix_low": 15.0, "vix_high": 25.0},
                "short_term": {"rsi_period": 14, "atr_period": 14, "volume_avg_days": 20, "earnings_alert_days": 7},
                "medium_term": {"rs_windows_days": [21, 63, 126]},
                "long_term": {"weights": {"quality": 0.40, "growth": 0.30, "valuation_health": 0.30}},
            },
        }
        self._seed_synthetic_data()

    def tearDown(self) -> None:
        self.conn.close()
        self.tmpdir.cleanup()

    def _seed_synthetic_data(self) -> None:
        tickers = [{"symbol": f"T{i:02d}", "name": f"Tech {i}", "sector": "Technology", "active": 1} for i in range(1, 13)]
        tickers.append({"symbol": "SPY", "name": "SPY", "sector": "Benchmark", "active": 1})
        upsert_tickers(self.conn, tickers)

        start = date(2025, 1, 2)
        price_rows = []
        # 260 trading-day sequence
        for day_idx in range(260):
            d_str = (start + timedelta(days=day_idx)).isoformat()
            spy_px = 500.0 + day_idx * 0.25
            price_rows.append(
                {
                    "symbol": "SPY",
                    "date": d_str,
                    "open": spy_px - 0.5,
                    "high": spy_px + 1.0,
                    "low": spy_px - 1.0,
                    "close": spy_px,
                    "adj_close": spy_px,
                    "volume": 50_000_000,
                }
            )
            for i in range(1, 13):
                sym = f"T{i:02d}"
                drift = 0.05 * i
                px = 100.0 + day_idx * drift
                vol = 2_000_000 if day_idx == 259 and i == 12 else 1_000_000
                price_rows.append(
                    {
                        "symbol": sym,
                        "date": d_str,
                        "open": px - 0.5,
                        "high": px + 1.0,
                        "low": px - 1.0,
                        "close": px,
                        "adj_close": px,
                        "volume": vol,
                    }
                )
        upsert_daily_prices(self.conn, price_rows)

        upsert_macro_series(
            self.conn,
            [
                {"series_id": "VIXCLS", "date": "2025-09-18", "value": 13.5},
                {"series_id": "T10Y2Y", "date": "2025-09-18", "value": 0.35},
                {"series_id": "BAMLH0A0HYM2", "date": "2025-09-18", "value": 3.2},
                {"series_id": "FEDFUNDS", "date": "2025-09-01", "value": 4.25},
            ],
        )

        # Fundamentals with explicit filing_date vs period_end
        fund_rows = []
        for i in range(1, 13):
            sym = f"T{i:02d}"
            fund_rows.extend(
                [
                    {
                        "symbol": sym,
                        "filing_date": "2023-02-15",
                        "period_end": "2022-12-31",
                        "revenue": 1000.0,
                        "net_income": 150.0,
                        "fcf": 140.0,
                        "total_debt": 200.0,
                        "cash": 300.0,
                        "ebitda": 250.0,
                        "roe": 0.20,
                        "roic": 0.18,
                        "pe_ratio": 20.0,
                    },
                    {
                        "symbol": sym,
                        "filing_date": "2025-02-15",
                        "period_end": "2024-12-31",
                        "revenue": 1000.0 + i * 100.0,
                        "net_income": 180.0 + i * 15.0,
                        "fcf": 170.0 + i * 15.0,
                        "total_debt": 200.0,
                        "cash": 400.0,
                        "ebitda": 300.0 + i * 20.0,
                        "roe": 0.22,
                        "roic": 0.12 + i * 0.01,
                        "pe_ratio": 18.0 + i * 0.5,
                    },
                ]
            )
        upsert_fundamentals(self.conn, fund_rows)
        upsert_earnings_calendar(
            self.conn,
            [{"symbol": "T12", "report_date": "2025-09-20"}],
        )

    def test_macro_regime_risk_on(self) -> None:
        regime = evaluate_macro_regime(self.conn, self.config)
        self.assertEqual(regime["regime"], "RISK_ON")
        self.assertTrue(regime["spy_above_sma200"])

    def test_long_term_respects_filing_date_no_lookahead(self) -> None:
        # Before 2025-02-15 filing_date, 2024-12-31 fundamentals must NOT be visible
        before = score_long_term(self.conn, ["T12"], self.config, as_of_date="2025-02-14")
        after = score_long_term(self.conn, ["T12"], self.config, as_of_date="2025-02-15")
        self.assertEqual(before[0]["filing_date"], "2023-02-15")
        self.assertEqual(after[0]["filing_date"], "2025-02-15")
        self.assertGreater(after[0]["rev_cagr_pct"], before[0]["rev_cagr_pct"])

    def test_scorer_top10_all_horizons_no_nans_and_saves_signals(self) -> None:
        result = run_scoring_pipeline(
            self.conn, self.config, top_n=10, save_signals=True, use_ml=False
        )
        self.assertEqual(len(result["short_term"]), 10)
        self.assertEqual(len(result["medium_term"]), 10)
        self.assertEqual(len(result["long_term"]), 10)
        self.assertEqual(result["signals_saved"], 30)

        for horizon in ("short_term", "medium_term", "long_term"):
            for row in result[horizon]:
                for val in row.values():
                    if isinstance(val, float):
                        self.assertTrue(math.isfinite(val))


if __name__ == "__main__":
    unittest.main()
