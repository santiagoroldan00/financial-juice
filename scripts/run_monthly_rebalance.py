"""Monthly rebalance pipeline: closes prior open signals, scores all horizons,
logs new signals into signals_log, generates AI explanations, and sends summary.

Usage:
    python3 -m scripts.run_monthly_rebalance
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from src.ai_analyst.explainer import explain_top_picks
from src.alerts.notifier import format_pipeline_summary, send_telegram_message
from src.db.repository import close_open_signals, get_active_tickers
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.ingestion.fundamentals import ingest_fundamentals
from src.ingestion.macro import ingest_macro
from src.ingestion.prices import ingest_prices
from src.ingestion.rate_limiter import load_env_file
from src.ingestion.universe import normalize_symbol, sync_universe
from src.models.scorer import run_scoring_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run unattended monthly rebalance pipeline."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--skip-ingestion", action="store_true")
    parser.add_argument("--skip-ai", action="store_true")
    parser.add_argument("--no-sec", action="store_true")
    parser.add_argument("--notify", action="store_true")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("run_monthly_rebalance")

    load_env_file()
    config = load_config(args.config)
    db_path = init_db(config["database"]["path"])
    today_str = date.today().isoformat()

    with get_connection(db_path) as conn:
        if not args.skip_ingestion:
            sync_universe(conn, config)
            initial = [
                normalize_symbol(s)
                for s in config.get("universe", {}).get("initial_tickers", [])
            ]
            symbols = initial[: args.limit] if initial else get_active_tickers(conn, limit=args.limit)
            benchmark = normalize_symbol(config.get("universe", {}).get("benchmark", "SPY"))
            if benchmark and benchmark not in symbols:
                symbols.append(benchmark)

            logger.info("Ingesting prices, macro, and fundamentals for %d symbols...", len(symbols))
            logger.info("Prices: %s", ingest_prices(conn, symbols, config))
            logger.info("Macro: %s", ingest_macro(conn, config))
            logger.info("Fundamentals: %s", ingest_fundamentals(conn, symbols, config))

        closed_count = close_open_signals(conn, exit_date=today_str)
        logger.info("Closed prior open signals in signals_log: %d", closed_count)

        scoring = run_scoring_pipeline(
            conn,
            config,
            top_n=args.top_n,
            save_signals=True,
        )
        logger.info(
            "Macro=%s | Saved %d new signals to signals_log.",
            scoring["macro_regime"]["regime"],
            scoring["signals_saved"],
        )

        if not args.skip_ai:
            for horizon in ("short_term", "medium_term", "long_term"):
                explain_top_picks(
                    conn,
                    scoring[horizon],
                    horizon=horizon,
                    as_of_date=today_str,
                    include_sec_excerpts=not args.no_sec,
                )
            logger.info("AI explanations cached for all horizons (Top-%d).", args.top_n)

        if args.notify:
            msg = format_pipeline_summary(
                f"Rebalanceo Mensual ({today_str})",
                scoring["macro_regime"],
                {
                    "Corto": scoring["short_term"],
                    "Mediano": scoring["medium_term"],
                    "Largo": scoring["long_term"],
                },
            )
            send_telegram_message(msg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
