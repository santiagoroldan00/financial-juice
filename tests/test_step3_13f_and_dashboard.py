"""Unit tests for Step 3: Form 13F XML/multi-manager aggregation, SQLite storage, and dashboard syntax."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from src.db.repository import get_latest_holdings_13f, upsert_holdings_13f
from src.db.schema import get_connection, init_db
from src.ingestion.holdings_13f import (
    aggregate_and_rank_13f_rows,
    parse_13f_xml_infotable,
    resolve_holding_symbol,
)


class Step3Holdings13FAndDashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_step3.db"
        init_db(self.db_path)
        self.conn = get_connection(self.db_path)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmpdir.cleanup()

    def test_13f_xml_parsing_and_multimanager_aggregation(self) -> None:
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
            <infoTable>
                <nameOfIssuer>APPLE INC</nameOfIssuer>
                <cusip>037833100</cusip>
                <value>40000000000</value>
                <shrsOrPrnAmt><sshPrnamt>150000000</sshPrnamt></shrsOrPrnAmt>
            </infoTable>
            <infoTable>
                <nameOfIssuer>APPLE INC</nameOfIssuer>
                <cusip>037833100</cusip>
                <value>20000000000</value>
                <shrsOrPrnAmt><sshPrnamt>75000000</sshPrnamt></shrsOrPrnAmt>
            </infoTable>
            <infoTable>
                <nameOfIssuer>AMERICAN EXPRESS CO</nameOfIssuer>
                <cusip>025816109</cusip>
                <value>40000000000</value>
                <shrsOrPrnAmt><sshPrnamt>151610700</sshPrnamt></shrsOrPrnAmt>
            </infoTable>
            <infoTable>
                <nameOfIssuer>SPY PUT OPTION</nameOfIssuer>
                <cusip>78462F103</cusip>
                <value>5000000000</value>
                <putCall>Put</putCall>
                <shrsOrPrnAmt><sshPrnamt>1000000</sshPrnamt></shrsOrPrnAmt>
            </infoTable>
        </informationTable>
        """
        raw_rows = parse_13f_xml_infotable(sample_xml)
        # Put option must be excluded
        self.assertEqual(len(raw_rows), 3)

        ranked = aggregate_and_rank_13f_rows(raw_rows, top_n=10)
        # The two APPLE INC manager rows (40B + 20B = 60B) must consolidate into 1 row with 60% weight!
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["symbol"], "AAPL")
        self.assertAlmostEqual(ranked[0]["weight_pct"], 60.0)
        self.assertAlmostEqual(ranked[0]["shares"], 225_000_000.0)
        self.assertEqual(ranked[1]["symbol"], "AXP")
        self.assertAlmostEqual(ranked[1]["weight_pct"], 40.0)

        db_rows = [
            {
                **r,
                "fund_name": "Berkshire Hathaway (Warren Buffett)",
                "cik": "0001067983",
                "period_end": "2026-09-30",
                "updated_at": "2026-12-29T00:00:00+00:00",
            }
            for r in ranked
        ]
        upsert_holdings_13f(self.conn, "berkshire", "2026-11-14", db_rows)
        stored = get_latest_holdings_13f(self.conn, "berkshire")
        self.assertEqual(len(stored), 2)
        self.assertEqual(stored[0]["symbol"], "AAPL")
        self.assertEqual(stored[0]["weight_pct"], 60.0)

    def test_symbol_resolution_and_dashboard_ast_validity(self) -> None:
        self.assertEqual(resolve_holding_symbol("BRK.B", None, "BERKSHIRE"), "BRK-B")
        self.assertEqual(resolve_holding_symbol("GOOG", None, "ALPHABET"), "GOOGL")
        self.assertEqual(resolve_holding_symbol(None, "594918104", "MICROSOFT CORP"), "MSFT")

        dashboard_src = Path("app/dashboard.py").read_text(encoding="utf-8")
        tree = ast.parse(dashboard_src, filename="app/dashboard.py")
        func_names = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        self.assertTrue(
            {
                "render_propicks_view",
                "render_stock_analyzer_view",
                "render_screener_view",
                "render_ideas_13f_view",
                "main",
            }.issubset(func_names)
        )


if __name__ == "__main__":
    unittest.main()
