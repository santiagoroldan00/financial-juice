"""Consolidator and CLI runner for multi-horizon scoring and signals_log persistence."""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.db.repository import get_active_tickers, insert_signals
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.models.long_term import score_long_term
from src.models.macro_regime import evaluate_macro_regime
from src.models.medium_term import score_medium_term
from src.models.short_term import score_short_term


def _assert_no_nans(records: list[dict[str, Any]]) -> None:
    """Verify no float field contains NaN or Inf."""
    for rec in records:
        for k, v in rec.items():
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"Uncontrolled non-finite float in field '{k}': {v}")


def run_scoring_pipeline(
    conn: sqlite3.Connection,
    config: dict[str, Any],
    as_of_date: str | None = None,
    top_n: int | None = None,
    save_signals: bool = False,
    use_ml: bool = True,
) -> dict[str, Any]:
    """Run macro regime + short/medium/long-term scoring from SQLite cache."""
    universe_cfg = config.get("universe", {})
    benchmark = universe_cfg.get("benchmark", "SPY")
    vol_symbol = universe_cfg.get("volatility_symbol", "^VIX")
    limit_n = int(top_n or config.get("models", {}).get("top_n", 10))

    all_active = get_active_tickers(conn)
    symbols = [s for s in all_active if s not in (benchmark, vol_symbol)]
    if not symbols:
        symbols = [
            s
            for s in universe_cfg.get("initial_tickers", [])
            if s not in (benchmark, vol_symbol)
        ]

    macro = evaluate_macro_regime(conn, config, as_of_date=as_of_date)
    short_all = score_short_term(conn, symbols, config, as_of_date=as_of_date)
    medium_all = score_medium_term(
        conn, symbols, config, as_of_date=as_of_date, use_ml=use_ml
    )
    long_all = score_long_term(conn, symbols, config, as_of_date=as_of_date)

    short_top = short_all[:limit_n]
    medium_top = medium_all[:limit_n]
    long_top = long_all[:limit_n]

    _assert_no_nans(short_top)
    _assert_no_nans(medium_top)
    _assert_no_nans(long_top)

    signals_saved = 0
    if save_signals:
        created_at = (
            f"{as_of_date}T00:00:00+00:00"
            if as_of_date
            else datetime.now(timezone.utc).isoformat()
        )
        to_insert: list[dict[str, Any]] = []
        for horizon, rows in (
            ("short_term", short_top),
            ("medium_term", medium_top),
            ("long_term", long_top),
        ):
            for row in rows:
                to_insert.append(
                    {
                        "created_at": created_at,
                        "symbol": row["symbol"],
                        "horizon": horizon,
                        "score": row["score"],
                        "regime": macro["regime"],
                        "entry_price": row.get("close"),
                        "exit_date": None,
                        "exit_price": None,
                        "return_pct": None,
                        "rationale": row.get("rationale"),
                    }
                )
        signals_saved = insert_signals(conn, to_insert)

    return {
        "macro_regime": macro,
        "short_term": short_top,
        "medium_term": medium_top,
        "long_term": long_top,
        "signals_saved": signals_saved,
    }


def _print_table(title: str, rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> None:
    print(f"\n=== {title} (Top {len(rows)}) ===")
    if not rows:
        print("  (Sin datos suficientes en SQLite)")
        return

    widths = [max(len(label), *(len(str(r.get(key, ""))) for r in rows)) for key, label in columns]
    header = " | ".join(label.ljust(w) for (_, label), w in zip(columns, widths))
    print(header)
    print("-" * len(header))
    for r in rows:
        line = " | ".join(str(r.get(key, "")).ljust(w) for (key, _), w in zip(columns, widths))
        print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run multi-horizon scoring engine from local SQLite cache."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--as-of-date", default=None, help="YYYY-MM-DD cutoff date.")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--save-signals", action="store_true")
    parser.add_argument("--no-ml", action="store_true", help="Disable LightGBM ranker in medium_term.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    db_path = init_db(config["database"]["path"])

    with get_connection(db_path) as conn:
        output = run_scoring_pipeline(
            conn,
            config,
            as_of_date=args.as_of_date,
            top_n=args.top_n,
            save_signals=args.save_signals,
            use_ml=not args.no_ml,
        )

    m = output["macro_regime"]
    print(
        f"Macro Regime: {m['regime']} (score={m['regime_score']}, as_of={m['as_of_date']}) | "
        f"SPY={m['spy_price']} vs SMA200={m['spy_sma200']} | "
        f"VIX={m['vix_level']} | 10Y-2Y={m['t10y2y']} | HY={m['hy_spread']}"
    )

    _print_table(
        "Corto Plazo (Short Term)",
        output["short_term"],
        [
            ("symbol", "Symbol"),
            ("score", "Score"),
            ("close", "Close"),
            ("rsi14", "RSI14"),
            ("atr_pct", "ATR%"),
            ("volume_ratio", "VolRatio"),
            ("dist_52w_high_pct", "Dist52w%"),
            ("is_breakout", "Breakout"),
            ("earnings_alert", "EarnAlert"),
        ],
    )

    _print_table(
        "Mediano Plazo (Medium Term)",
        output["medium_term"],
        [
            ("symbol", "Symbol"),
            ("score", "Score"),
            ("close", "Close"),
            ("rs_1m_pct", "RS1M%"),
            ("rs_3m_pct", "RS3M%"),
            ("rs_6m_pct", "RS6M%"),
            ("trend_consistency_pct", "Cons%"),
            ("vol_ann_pct", "VolAnn%"),
            ("risk_adj_momentum", "RAM"),
        ],
    )

    _print_table(
        "Largo Plazo (Long Term)",
        output["long_term"],
        [
            ("symbol", "Symbol"),
            ("score", "Score"),
            ("quality_score", "Qual"),
            ("growth_score", "Grow"),
            ("valuation_score", "ValH"),
            ("roic_pct", "ROIC%"),
            ("op_margin_pct", "OpM%"),
            ("rev_cagr_pct", "RevCAGR%"),
            ("net_debt_to_ebitda", "ND/EBITDA"),
        ],
    )

    if args.save_signals:
        print(f"\nSignals saved to signals_log: {output['signals_saved']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
