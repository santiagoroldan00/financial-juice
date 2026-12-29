"""Monthly rebalance pipeline: updates valuations, closes prior open signals,
runs the 3 ProPicks strategies, logs new signals, caches Gemini explanations, and sends summary.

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
from src.models.propicks import PROPICKS_STRATEGIES, run_propicks_pipeline
from src.models.valuation import compute_and_store_valuations


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run unattended monthly ProPicks rebalance pipeline."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--skip-ingestion", action="store_true")
    parser.add_argument("--skip-valuation", action="store_true")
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
        initial = [
            normalize_symbol(s)
            for s in config.get("universe", {}).get("initial_tickers", [])
        ]
        symbols = initial[: args.limit] if initial else get_active_tickers(conn, limit=args.limit)
        benchmark = normalize_symbol(config.get("universe", {}).get("benchmark", "SPY"))

        if not args.skip_ingestion:
            sync_universe(conn, config)
            ingest_syms = [*symbols, benchmark] if (benchmark and benchmark not in symbols) else symbols
            logger.info("Ingesting prices, macro, and 10-K fundamentals for %d symbols...", len(ingest_syms))
            logger.info("Prices: %s", ingest_prices(conn, ingest_syms, config))
            logger.info("Macro: %s", ingest_macro(conn, config))
            logger.info("Fundamentals (10-K): %s", ingest_fundamentals(conn, symbols, config, max_filings_per_symbol=5))

        if not args.skip_valuation:
            vals = compute_and_store_valuations(
                conn, symbols, config, fetch_yfinance=not args.skip_ingestion
            )
            logger.info("Valuations updated for %d symbols.", len(vals))

        closed_count = close_open_signals(conn, exit_date=today_str)
        logger.info("Closed prior open signals in signals_log: %d", closed_count)

        propicks = run_propicks_pipeline(
            conn,
            config,
            symbols=symbols,
            top_n=args.top_n,
            persist=True,
            save_signals_log=True,
        )
        eff_date = propicks["as_of_date"]
        logger.info(
            "ProPicks rebalance complete (as_of=%s, Macro=%s).",
            eff_date,
            propicks["macro_regime"]["regime"],
        )

        if not args.skip_ai:
            for strat_id in PROPICKS_STRATEGIES:
                active = propicks["strategies"][strat_id]["active_picks"]
                if not active:
                    continue
                picks_for_ai = [
                    {**p, "score": p["strategy_score"]}
                    for p in active
                ]
                explain_top_picks(
                    conn,
                    picks_for_ai,
                    horizon=strat_id,
                    as_of_date=eff_date,
                    include_sec_excerpts=not args.no_sec,
                )
            logger.info("Gemini explanations cached for ProPicks strategies.")

        if args.notify:
            summary_picks = {
                data["meta"]["name"]: [
                    {"symbol": p["symbol"], "score": p["strategy_score"]}
                    for p in data["active_picks"]
                ]
                for data in propicks["strategies"].values()
            }
            msg = format_pipeline_summary(
                f"ProPicks Mensual ({eff_date})",
                propicks["macro_regime"],
                summary_picks,
            )
            send_telegram_message(msg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
