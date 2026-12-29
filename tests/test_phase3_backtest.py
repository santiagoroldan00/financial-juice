"""Unit tests for Phase 3 backtesting engine, metrics, and anti-look-ahead guarantees."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from src.backtest.engine import export_backtest_results, run_backtest
from src.db.repository import (
    upsert_daily_prices,
    upsert_fundamentals,
    upsert_macro_series,
    upsert_tickers,
)
from src.db.schema import get_connection, init_db
from src.models.long_term import score_long_term
from src.models.macro_regime import evaluate_macro_regime
from src.models.medium_term import score_medium_term
from src.models.short_term import score_short_term


class Phase3BacktestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_clean = Path(self.tmpdir.name) / "clean.db"
        self.db_future = Path(self.tmpdir.name) / "future.db"
        init_db(self.db_clean)
        init_db(self.db_future)
        self.conn_clean = get_connection(self.db_clean)
        self.conn_future = get_connection(self.db_future)

        self.config = {
            "database": {"path": str(self.db_clean)},
            "universe": {
                "benchmark": "SPY",
                "volatility_symbol": "^VIX",
                "initial_tickers": [f"S{i:02d}" for i in range(1, 7)],
            },
            "models": {
                "top_n": 3,
                "macro_regime": {"sma_period": 200, "vix_low": 15.0, "vix_high": 25.0},
                "short_term": {"rsi_period": 14, "atr_period": 14, "volume_avg_days": 20, "earnings_alert_days": 7},
                "medium_term": {"rs_windows_days": [21, 63, 126]},
                "long_term": {"weights": {"quality": 0.40, "growth": 0.30, "valuation_health": 0.30}},
            },
            "backtest": {
                "slippage_bps": 10,
                "rebalance_frequency": "monthly",
                "risk_off_cash_pct": 0.50,
            },
        }
        self.cutoff_date = "2024-06-28"
        self._seed_databases()

    def tearDown(self) -> None:
        self.conn_clean.close()
        self.conn_future.close()
        self.tmpdir.cleanup()

    def _seed_databases(self) -> None:
        tickers = [{"symbol": f"S{i:02d}", "name": f"Stock {i}", "sector": "Tech", "active": 1} for i in range(1, 7)]
        tickers.append({"symbol": "SPY", "name": "SPY", "sector": "Benchmark", "active": 1})

        start = date(2023, 1, 2)
        past_prices = []
        future_prices = []
        for day_idx in range(700):
            d_str = (start + timedelta(days=day_idx)).isoformat()
            # Keep weekdays only for realistic calendar
            if date.fromisoformat(d_str).weekday() >= 5:
                continue
            spy_px = 400.0 + day_idx * 0.15
            row_spy = {
                "symbol": "SPY",
                "date": d_str,
                "open": spy_px,
                "high": spy_px + 1.0,
                "low": spy_px - 1.0,
                "close": spy_px,
                "adj_close": spy_px,
                "volume": 10_000_000,
            }
            if d_str <= self.cutoff_date:
                past_prices.append(row_spy)
            else:
                # Wildly distorted future SPY in future_db
                future_prices.append({**row_spy, "close": 10.0, "adj_close": 10.0})

            for i in range(1, 7):
                px = 100.0 + day_idx * (0.04 * i)
                row = {
                    "symbol": f"S{i:02d}",
                    "date": d_str,
                    "open": px,
                    "high": px + 1.0,
                    "low": px - 1.0,
                    "close": px,
                    "adj_close": px,
                    "volume": 1_000_000,
                }
                if d_str <= self.cutoff_date:
                    past_prices.append(row)
                else:
                    # Wildly inverted future prices in future_db
                    future_prices.append({**row, "close": 9999.0 - i * 100, "adj_close": 9999.0 - i * 100})

        past_macro = [
            {"series_id": "VIXCLS", "date": "2024-06-28", "value": 14.0},
            {"series_id": "T10Y2Y", "date": "2024-06-28", "value": 0.2},
            {"series_id": "BAMLH0A0HYM2", "date": "2024-06-28", "value": 3.5},
        ]
        future_macro = [
            {"series_id": "VIXCLS", "date": "2024-07-15", "value": 80.0},
        ]

        past_funds = [
            {
                "symbol": f"S{i:02d}",
                "filing_date": "2024-02-15",
                "period_end": "2023-12-31",
                "revenue": 1000.0 * i,
                "net_income": 150.0 * i,
                "fcf": 120.0 * i,
                "total_debt": 200.0,
                "cash": 300.0,
                "ebitda": 250.0 * i,
                "roe": 0.2,
                "roic": 0.15,
                "pe_ratio": 20.0,
            }
            for i in range(1, 7)
        ]
        future_funds = [
            {
                "symbol": "S01",
                "filing_date": "2024-08-01",
                "period_end": "2024-06-30",
                "revenue": 999999.0,
                "net_income": 999999.0,
                "fcf": 999999.0,
                "total_debt": 0.0,
                "cash": 999999.0,
                "ebitda": 999999.0,
                "roe": 0.99,
                "roic": 0.99,
                "pe_ratio": 2.0,
            }
        ]

        for conn in (self.conn_clean, self.conn_future):
            upsert_tickers(conn, tickers)
            upsert_daily_prices(conn, past_prices)
            upsert_macro_series(conn, past_macro)
            upsert_fundamentals(conn, past_funds)

        upsert_daily_prices(self.conn_future, future_prices)
        upsert_macro_series(self.conn_future, future_macro)
        upsert_fundamentals(self.conn_future, future_funds)

    def test_zero_lookahead_bias_across_models_and_backtest(self) -> None:
        syms = [f"S{i:02d}" for i in range(1, 7)]

        self.assertEqual(
            evaluate_macro_regime(self.conn_clean, self.config, as_of_date=self.cutoff_date),
            evaluate_macro_regime(self.conn_future, self.config, as_of_date=self.cutoff_date),
        )
        self.assertEqual(
            score_short_term(self.conn_clean, syms, self.config, as_of_date=self.cutoff_date),
            score_short_term(self.conn_future, syms, self.config, as_of_date=self.cutoff_date),
        )
        self.assertEqual(
            score_medium_term(self.conn_clean, syms, self.config, as_of_date=self.cutoff_date, use_ml=False),
            score_medium_term(self.conn_future, syms, self.config, as_of_date=self.cutoff_date, use_ml=False),
        )
        self.assertEqual(
            score_long_term(self.conn_clean, syms, self.config, as_of_date=self.cutoff_date),
            score_long_term(self.conn_future, syms, self.config, as_of_date=self.cutoff_date),
        )

        bt_clean = run_backtest(
            self.conn_clean, self.config, horizon="medium_term", top_n=3, end_date=self.cutoff_date, use_ml=False
        )
        bt_future = run_backtest(
            self.conn_future, self.config, horizon="medium_term", top_n=3, end_date=self.cutoff_date, use_ml=False
        )
        self.assertEqual(bt_clean["equity_curve"], bt_future["equity_curve"])
        self.assertEqual(bt_clean["metrics"], bt_future["metrics"])

    def test_backtest_metrics_and_csv_json_export(self) -> None:
        res = run_backtest(
            self.conn_clean, self.config, horizon="medium_term", top_n=3, years=2, use_ml=False
        )
        self.assertGreater(len(res["equity_curve"]), 2)
        self.assertGreater(len(res["trades"]), 0)
        self.assertIn("sharpe_ratio", res["metrics"]["strategy"])
        self.assertIn("alpha_cagr_pct", res["metrics"]["comparison"])

        out_dir = Path(self.tmpdir.name) / "exports"
        paths = export_backtest_results(res, output_dir=out_dir)
        self.assertTrue(paths["equity_csv"].exists())
        self.assertTrue(paths["trades_csv"].exists())
        self.assertTrue(paths["metrics_json"].exists())

        loaded = json.loads(paths["metrics_json"].read_text(encoding="utf-8"))
        self.assertEqual(loaded["metrics"], res["metrics"])


if __name__ == "__main__":
    unittest.main()
