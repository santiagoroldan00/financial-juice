"""Unit tests for Step 1: strict 10-K fundamentals, Fair Value (4 models), Financial Health (1-5), and Analyst Consensus."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.db.repository import (
    get_annual_fundamentals_as_of,
    get_latest_valuations,
    upsert_daily_prices,
    upsert_fundamentals,
    upsert_tickers,
)
from src.db.schema import get_connection, init_db, load_config
from src.ingestion.fundamentals import get_clean_annual_metrics
from src.models.valuation import (
    classify_health_label,
    compute_and_store_valuations,
    recalculate_fair_value,
)


class Step1ValuationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_step1.db"
        init_db(self.db_path)
        self.conn = get_connection(self.db_path)
        self.config = load_config("config/settings.yaml")
        self.config["database"]["path"] = str(self.db_path)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmpdir.cleanup()

    def test_strict_10k_filtering_excludes_10q_from_cagr(self) -> None:
        # Insert 3 annual 10-K rows and 2 quarterly 10-Q rows (which previously distorted CAGR to -28%)
        upsert_fundamentals(
            self.conn,
            [
                {
                    "symbol": "GOOGL",
                    "filing_date": "2024-01-31",
                    "period_end": "2023-12-31",
                    "form": "10-K",
                    "revenue": 307_394_000_000.0,
                    "operating_income": 84_293_000_000.0,
                    "net_income": 73_795_000_000.0,
                    "fcf": 69_495_000_000.0,
                    "ebitda": 96_000_000_000.0,
                    "total_debt": 13_253_000_000.0,
                    "cash": 110_916_000_000.0,
                    "equity": 283_379_000_000.0,
                    "shares_outstanding": 12_460_000_000.0,
                    "roic": 0.244,
                },
                {
                    "symbol": "GOOGL",
                    "filing_date": "2026-02-05",
                    "period_end": "2025-12-31",
                    "form": "10-K",
                    "revenue": 402_836_000_000.0,
                    "operating_income": 129_039_000_000.0,
                    "net_income": 132_170_000_000.0,
                    "fcf": 98_000_000_000.0,
                    "ebitda": 146_000_000_000.0,
                    "total_debt": 46_547_000_000.0,
                    "cash": 95_000_000_000.0,
                    "equity": 340_000_000_000.0,
                    "shares_outstanding": 12_200_000_000.0,
                    "roic": 0.256,
                },
                {
                    "symbol": "GOOGL",
                    "filing_date": "2026-10-29",
                    "period_end": "2026-09-30",
                    "form": "10-Q",
                    "revenue": 127_577_000_000.0,
                    "net_income": 26_468_000_000.0,
                    "roic": 0.043,
                },
            ],
        )

        annual_rows = get_annual_fundamentals_as_of(self.conn, "GOOGL", "2026-12-29")
        self.assertEqual(len(annual_rows), 2)
        self.assertTrue(all(r["form"] == "10-K" for r in annual_rows))

        metrics = get_clean_annual_metrics(self.conn, "GOOGL", "2026-12-29")
        self.assertIsNotNone(metrics)
        assert metrics is not None
        # 2-year annual CAGR from 307.4B to 402.8B is ~ +14.48% (NOT negative!)
        self.assertAlmostEqual(metrics["rev_cagr"] * 100.0, 14.48, delta=0.3)
        self.assertAlmostEqual(metrics["roic"] * 100.0, 25.6, delta=0.1)

    def test_four_fair_value_models_health_and_analyst_targets(self) -> None:
        upsert_tickers(
            self.conn,
            [
                {"symbol": "MSFT", "name": "Microsoft", "sector": "Technology", "active": 1},
                {"symbol": "WEAK", "name": "Weak Debt Co", "sector": "Industrials", "active": 1},
            ],
        )
        upsert_daily_prices(
            self.conn,
            [
                {"symbol": "MSFT", "date": "2026-12-29", "close": 461.39, "adj_close": 461.39},
                {"symbol": "WEAK", "date": "2026-12-29", "close": 50.00, "adj_close": 50.00},
            ],
        )
        upsert_fundamentals(
            self.conn,
            [
                {
                    "symbol": "MSFT",
                    "filing_date": "2024-07-30",
                    "period_end": "2024-06-30",
                    "form": "10-K",
                    "revenue": 245_122_000_000.0,
                    "operating_income": 109_433_000_000.0,
                    "net_income": 88_136_000_000.0,
                    "fcf": 74_071_000_000.0,
                    "ebitda": 131_000_000_000.0,
                    "total_debt": 44_900_000_000.0,
                    "cash": 75_500_000_000.0,
                    "equity": 268_477_000_000.0,
                    "shares_outstanding": 7_430_000_000.0,
                    "roic": 0.29,
                },
                {
                    "symbol": "MSFT",
                    "filing_date": "2026-07-29",
                    "period_end": "2026-06-30",
                    "form": "10-K",
                    "revenue": 331_839_000_000.0,
                    "operating_income": 155_237_000_000.0,
                    "net_income": 133_749_000_000.0,
                    "fcf": 108_000_000_000.0,
                    "ebitda": 182_000_000_000.0,
                    "total_debt": 42_000_000_000.0,
                    "cash": 78_000_000_000.0,
                    "equity": 340_000_000_000.0,
                    "shares_outstanding": 7_430_000_000.0,
                    "roic": 0.28,
                },
                {
                    "symbol": "WEAK",
                    "filing_date": "2024-03-01",
                    "period_end": "2023-12-31",
                    "form": "10-K",
                    "revenue": 10_000_000_000.0,
                    "operating_income": 400_000_000.0,
                    "net_income": 100_000_000.0,
                    "fcf": 50_000_000.0,
                    "ebitda": 600_000_000.0,
                    "total_debt": 4_000_000_000.0,
                    "cash": 200_000_000.0,
                    "equity": 1_500_000_000.0,
                    "shares_outstanding": 100_000_000.0,
                    "roic": 0.04,
                },
                {
                    "symbol": "WEAK",
                    "filing_date": "2026-03-01",
                    "period_end": "2025-12-31",
                    "form": "10-K",
                    "revenue": 8_200_000_000.0,
                    "operating_income": -100_000_000.0,
                    "net_income": -250_000_000.0,
                    "fcf": -300_000_000.0,
                    "ebitda": 200_000_000.0,
                    "total_debt": 4_800_000_000.0,
                    "cash": 150_000_000.0,
                    "equity": 1_100_000_000.0,
                    "shares_outstanding": 100_000_000.0,
                    "roic": -0.02,
                },
            ],
        )

        fake_yf = {
            "MSFT": {
                "target_mean": 540.0,
                "target_low": 475.0,
                "target_high": 620.0,
                "analyst_count": 48,
                "market_cap": 461.39 * 7_430_000_000.0,
                "sector": "Technology",
            },
            "WEAK": {
                "target_mean": 38.0,
                "target_low": 25.0,
                "target_high": 45.0,
                "analyst_count": 8,
                "market_cap": 50.0 * 100_000_000.0,
                "sector": "Industrials",
            },
        }

        with patch(
            "src.models.valuation.fetch_yfinance_market_snapshot",
            side_effect=lambda sym, rate_limiter=None: fake_yf[sym],
        ):
            rows = compute_and_store_valuations(
                self.conn, ["MSFT", "WEAK"], self.config, as_of_date="2026-12-29", fetch_yfinance=True
            )

        by_sym = {r["symbol"]: r for r in rows}
        msft = by_sym["MSFT"]
        weak = by_sym["WEAK"]

        # Verify all 4 models produced positive, reasonable Fair Values for MSFT
        for key in ("fv_dcf", "fv_pe", "fv_ev_ebitda", "fv_graham_fcf"):
            self.assertIsNotNone(msft[key])
            self.assertGreater(msft[key], 350.0)
            self.assertLess(msft[key], 700.0)

        # Verify toggleable model subset recalculation
        fv_only_two, _ = recalculate_fair_value(msft, msft["current_price"], ("fv_dcf", "fv_pe"))
        self.assertAlmostEqual(fv_only_two, round(0.5 * (msft["fv_dcf"] + msft["fv_pe"]), 2))

        # Verify Financial Health scale 1-5 and labels
        self.assertGreaterEqual(msft["health_score"], 4.0)
        self.assertEqual(msft["health_label"], "Excelente")
        self.assertLess(weak["health_score"], 2.0)
        self.assertEqual(weak["health_label"], "Débil")
        self.assertEqual(classify_health_label(3.5), "Buena")
        self.assertEqual(classify_health_label(2.5), "Regular")

        # Verify Analyst consensus upside
        self.assertEqual(msft["analyst_count"], 48)
        self.assertAlmostEqual(msft["analyst_upside_pct"], round((540.0 - 461.39) / 461.39 * 100.0, 2))

        # Verify SQLite persistence
        stored = get_latest_valuations(self.conn, symbols=["MSFT"])
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["fair_value"], msft["fair_value"])


if __name__ == "__main__":
    unittest.main()
