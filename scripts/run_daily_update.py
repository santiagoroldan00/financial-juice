"""Daily incremental data ingestion pipeline.

Usage:
    python3 -m scripts.run_daily_update --limit 20
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.alerts.notifier import format_pipeline_summary, send_telegram_message
from src.db.repository import get_active_tickers, get_table_counts
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.ingestion.fundamentals import ingest_fundamentals
from src.ingestion.macro import ingest_macro
from src.ingestion.news import ingest_news_and_earnings
from src.ingestion.prices import ingest_prices
from src.ingestion.rate_limiter import load_env_file
from src.ingestion.universe import normalize_symbol, sync_universe
from src.models.scorer import run_scoring_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run incremental daily data ingestion into SQLite."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Number of equity tickers to process from config/universe (default: 20).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Explicit list of ticker symbols to process (overrides --limit).",
    )
    parser.add_argument(
        "--refresh-universe",
        action="store_true",
        help="Force re-fetching S&P 500 / Nasdaq 100 constituents.",
    )
    parser.add_argument("--skip-universe", action="store_true")
    parser.add_argument("--skip-prices", action="store_true")
    parser.add_argument("--skip-macro", action="store_true")
    parser.add_argument("--skip-fundamentals", action="store_true")
    parser.add_argument("--skip-news", action="store_true")
    parser.add_argument(
        "--run-scoring",
        action="store_true",
        help="Run multi-horizon scoring after ingestion.",
    )
    parser.add_argument(
        "--save-signals",
        action="store_true",
        help="Save generated Top-N signals to signals_log (requires --run-scoring).",
    )
    parser.add_argument(
        "--notify",
        action="store_true",
        help="Send summary via Telegram if configured.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser.parse_args(argv)


def _select_target_symbols(
    conn,
    config: dict,
    explicit_symbols: list[str] | None,
    limit: int,
) -> list[str]:
    benchmark = normalize_symbol(config.get("universe", {}).get("benchmark", "SPY"))

    if explicit_symbols:
        selected = [normalize_symbol(s) for s in explicit_symbols]
    else:
        initial = [
            normalize_symbol(s)
            for s in config.get("universe", {}).get("initial_tickers", [])
        ]
        if initial:
            selected = initial[:limit] if limit > 0 else initial
        else:
            selected = get_active_tickers(conn, limit=limit if limit > 0 else None)

    if benchmark and benchmark not in selected:
        selected.append(benchmark)
    return selected


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("run_daily_update")

    load_env_file()
    config = load_config(args.config)
    db_path = init_db(config["database"]["path"])

    with get_connection(db_path) as conn:
        if not args.skip_universe:
            universe_written = sync_universe(
                conn, config, force_refresh=args.refresh_universe
            )
            logger.info("Universe: %d tickers upserted", universe_written)

        symbols = _select_target_symbols(conn, config, args.symbols, args.limit)
        logger.info("Target symbols (%d): %s", len(symbols), ", ".join(symbols))

        if not args.skip_prices:
            price_stats = ingest_prices(conn, symbols, config)
            logger.info("Prices: %s", price_stats)

        if not args.skip_macro:
            macro_stats = ingest_macro(conn, config)
            logger.info("Macro: %s", macro_stats)

        if not args.skip_fundamentals:
            fund_stats = ingest_fundamentals(conn, symbols, config)
            logger.info("Fundamentals: %s", fund_stats)

        if not args.skip_news:
            news_stats = ingest_news_and_earnings(conn, symbols, config)
            logger.info("News & Earnings: %s", news_stats)

        counts = get_table_counts(conn)
        logger.info("SQLite row counts: %s", counts)

        if args.run_scoring:
            scoring = run_scoring_pipeline(
                conn,
                config,
                save_signals=args.save_signals,
            )
            logger.info(
                "Scoring completed: Macro=%s, signals_saved=%d",
                scoring["macro_regime"]["regime"],
                scoring["signals_saved"],
            )
            if args.notify:
                msg = format_pipeline_summary(
                    "Actualización Diaria",
                    scoring["macro_regime"],
                    {"Corto Plazo": scoring["short_term"]},
                )
                send_telegram_message(msg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
