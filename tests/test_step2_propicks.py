"""Unit tests for Step 2: ProPicks strategies, monthly status diffs, and walk-forward backtests."""

from __future__ import annotations

from datetime import date, timedelta
import tempfile
import unittest
from pathlib import Path

from src.db.repository import (
    get_latest_propicks_history,
    get_latest_propicks_picks,
    upsert_daily_prices,
    upsert_fundamentals,
    upsert_macro_series,
    upsert_tickers,
    upsert_valuations,
)
from src.db.schema import get_connection, init_db, load_config
from src.models.propicks import (
    run_propicks_pipeline,
    select_strategy_top_picks,
    tag_monthly_changes,
)


class Step2ProPicksTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_step2.db"
        init_db(self.db_path)
        self.conn = get_connection(self.db_path)
        self.config = load_config("config/settings.yaml")
        self.config["database"]["path"] = str(self.db_path)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmpdir.cleanup()

    def test_three_strategy_filters_and_monthly_diff_tags(self) -> None:
        snapshots = [
            # Strong momentum + good health, but overvalued
            {
                "symbol": "MOM1",
                "current_price": 200.0,
                "fair_value": 170.0,
                "fair_value_upside_pct": -15.0,
                "analyst_upside_pct": 5.0,
                "health_score": 3.8,
                "health_label": "Buena",
                "fcf": 10e9,
                "roic_pct": 14.0,
                "op_margin_pct": 18.0,
                "op_margin_std_pct": 2.0,
                "op_margin_min_pct": 15.0,
                "fcf_margin_pct": 12.0,
                "rev_cagr_pct": 15.0,
                "net_debt_to_ebitda": 1.2,
                "pe_ratio": 32.0,
                "has_momentum": True,
                "momentum_score": 88.0,
                "rs_3m_pct": 18.0,
                "rs_6m_pct": 28.0,
                "vol_ann_pct": 22.0,
            },
            # Weak health (< 3.0) with high momentum -> must be EXCLUDED from sp500_beater
            {
                "symbol": "JUNK",
                "current_price": 50.0,
                "fair_value": 80.0,
                "fair_value_upside_pct": 60.0,
                "analyst_upside_pct": 40.0,
                "health_score": 2.1,
                "health_label": "Regular",
                "fcf": -1e9,
                "roic_pct": 3.0,
                "op_margin_pct": 4.0,
                "op_margin_std_pct": 12.0,
                "op_margin_min_pct": -5.0,
                "fcf_margin_pct": -4.0,
                "rev_cagr_pct": 2.0,
                "net_debt_to_ebitda": 4.8,
                "pe_ratio": 45.0,
                "has_momentum": True,
                "momentum_score": 95.0,
                "rs_3m_pct": 30.0,
                "rs_6m_pct": 45.0,
                "vol_ann_pct": 55.0,
            },
            # Undervalued & healthy: FV upside > 10%, analyst upside > 10%, health >= 3.5, AND Buffett quality
            {
                "symbol": "VALQ",
                "current_price": 100.0,
                "fair_value": 132.0,
                "fair_value_upside_pct": 32.0,
                "analyst_upside_pct": 24.0,
                "health_score": 4.4,
                "health_label": "Excelente",
                "fcf": 25e9,
                "roic_pct": 28.0,
                "op_margin_pct": 30.0,
                "op_margin_std_pct": 1.8,
                "op_margin_min_pct": 27.0,
                "fcf_margin_pct": 24.0,
                "rev_cagr_pct": 14.0,
                "net_debt_to_ebitda": -0.3,
                "pe_ratio": 19.0,
                "has_momentum": True,
                "momentum_score": 62.0,
                "rs_3m_pct": 8.0,
                "rs_6m_pct": 14.0,
                "vol_ann_pct": 18.0,
            },
        ]
        macro = {"regime": "RISK_ON", "regime_score": 2.0}

        sp_picks = select_strategy_top_picks("sp500_beater", snapshots, macro, top_n=10)
        self.assertEqual([p["symbol"] for p in sp_picks], ["MOM1", "VALQ"])  # JUNK excluded

        su_picks = select_strategy_top_picks("strong_upside", snapshots, macro, top_n=10)
        self.assertEqual([p["symbol"] for p in su_picks], ["VALQ"])

        bq_picks = select_strategy_top_picks("buffett_quality", snapshots, macro, top_n=10)
        self.assertEqual(bq_picks[0]["symbol"], "VALQ")
        self.assertNotIn("JUNK", [p["symbol"] for p in bq_picks])

        # Verify monthly diff tags: NUEVA ENTRADA, SE MANTIENE, SALIDA
        prev_picks = [
            {"symbol": "VALQ", "strategy_score": 80.0},
            {"symbol": "OLD1", "strategy_score": 75.0, "current_price": 90.0, "health_score": 3.5, "health_label": "Buena"},
        ]
        active_tagged, exited_tagged = tag_monthly_changes(
            sp_picks, prev_picks, {s["symbol"]: s for s in snapshots}
        )
        by_sym = {p["symbol"]: p["status"] for p in active_tagged}
        self.assertEqual(by_sym["VALQ"], "SE MANTIENE")
        self.assertEqual(by_sym["MOM1"], "NUEVA ENTRADA")
        self.assertEqual(len(exited_tagged), 1)
        self.assertEqual(exited_tagged[0]["symbol"], "OLD1")
        self.assertEqual(exited_tagged[0]["status"], "SALIDA")

    def test_propicks_end_to_end_backtest_and_sqlite_persistence(self) -> None:
        syms = ["Q1", "Q2", "Q3", "Q4"]
        upsert_tickers(
            self.conn,
            [
                *[
                    {"symbol": s, "name": f"Quality {s}", "sector": "Technology", "active": 1}
                    for s in syms
                ],
                {"symbol": "SPY", "name": "SPY", "sector": "Benchmark", "active": 1},
            ],
        )

        start = date(2024, 1, 2)
        price_rows = []
        for d_i in range(420):
            dt = start + timedelta(days=d_i)
            if dt.weekday() >= 5:
                continue
            d_str = dt.isoformat()
            spy_px = 450.0 + d_i * 0.20
            price_rows.append(
                {"symbol": "SPY", "date": d_str, "close": spy_px, "adj_close": spy_px}
            )
            for idx, s in enumerate(syms, start=1):
                # Q1..Q4 have different drifts; keep prices cheap vs fundamentals for strong_upside
                px = 80.0 + d_i * (0.04 * idx)
                price_rows.append(
                    {"symbol": s, "date": d_str, "close": px, "adj_close": px}
                )
        upsert_daily_prices(self.conn, price_rows)
        upsert_macro_series(
            self.conn,
            [{"series_id": "VIXCLS", "date": "2025-01-15", "value": 14.0}],
        )

        fund_rows = []
        val_rows = []
        last_date = price_rows[-1]["date"]
        for idx, s in enumerate(syms, start=1):
            fund_rows.extend(
                [
                    {
                        "symbol": s,
                        "filing_date": "2024-02-01",
                        "period_end": "2023-12-31",
                        "form": "10-K",
                        "revenue": 10e9,
                        "operating_income": 2.5e9,
                        "net_income": 2.0e9,
                        "fcf": 2.1e9,
                        "ebitda": 3.0e9,
                        "total_debt": 1.0e9,
                        "cash": 2.0e9,
                        "equity": 8.0e9,
                        "shares_outstanding": 300_000_000.0,
                        "roic": 0.22 + 0.02 * idx,
                    },
                    {
                        "symbol": s,
                        "filing_date": "2025-02-01",
                        "period_end": "2024-12-31",
                        "form": "10-K",
                        "revenue": 12e9,
                        "operating_income": 3.1e9,
                        "net_income": 2.5e9,
                        "fcf": 2.6e9,
                        "ebitda": 3.6e9,
                        "total_debt": 1.0e9,
                        "cash": 2.8e9,
                        "equity": 9.5e9,
                        "shares_outstanding": 300_000_000.0,
                        "roic": 0.24 + 0.02 * idx,
                    },
                ]
            )
            val_rows.append(
                {
                    "symbol": s,
                    "as_of_date": last_date,
                    "current_price": 100.0,
                    "fair_value": 135.0,
                    "fair_value_upside_pct": 35.0,
                    "health_score": 4.5,
                    "health_label": "Excelente",
                    "analyst_target_mean": 130.0,
                    "analyst_upside_pct": 30.0,
                    "pe_ratio": 14.0,
                    "updated_at": "2025-03-01T00:00:00+00:00",
                }
            )
        upsert_fundamentals(self.conn, fund_rows)
        upsert_valuations(self.conn, val_rows)

        report = run_propicks_pipeline(
            self.conn, self.config, symbols=syms, top_n=3, years=2, persist=True
        )
        self.assertEqual(set(report["strategies"].keys()), {"sp500_beater", "strong_upside", "buffett_quality"})

        for strat_id in ("sp500_beater", "strong_upside", "buffett_quality"):
            stored_picks = get_latest_propicks_picks(self.conn, strat_id)
            self.assertGreater(len(stored_picks), 0)
            self.assertTrue(
                all(p["status"] in ("NUEVA ENTRADA", "SE MANTIENE", "SALIDA") for p in stored_picks)
            )
            stored_hist = get_latest_propicks_history(self.conn, strat_id)
            self.assertIsNotNone(stored_hist)
            assert stored_hist is not None
            self.assertGreater(len(stored_hist["equity_curve"]), 3)


if __name__ == "__main__":
    unittest.main()
