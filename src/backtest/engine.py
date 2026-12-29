"""Walk-forward monthly/weekly backtesting engine reading strictly from SQLite."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.backtest.metrics import compute_backtest_metrics
from src.db.repository import get_active_tickers, get_prices_for_symbol
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.models.long_term import score_long_term
from src.models.macro_regime import evaluate_macro_regime
from src.models.medium_term import score_medium_term
from src.models.short_term import score_short_term


def _build_price_lookup(
    conn: sqlite3.Connection,
    symbols: list[str],
    end_date: str | None = None,
) -> dict[str, dict[str, float]]:
    """Return {symbol: {date: adj_close_or_close}} strictly <= end_date."""
    lookup: dict[str, dict[str, float]] = {}
    for sym in symbols:
        bars = get_prices_for_symbol(conn, sym, end_date=end_date)
        sym_map: dict[str, float] = {}
        for b in bars:
            px = b.get("adj_close") or b.get("close")
            if px is not None and float(px) > 0:
                sym_map[b["date"]] = float(px)
        lookup[sym] = sym_map
    return lookup


def _select_rebalance_dates(
    spy_dates: list[str],
    start_date: str,
    end_date: str,
    frequency: str = "monthly",
) -> list[str]:
    """Pick the last available trading date of each month (or week) within [start_date, end_date]."""
    filtered = [d for d in spy_dates if start_date <= d <= end_date]
    if not filtered:
        return []

    rebalance: list[str] = []
    if frequency == "weekly":
        prev_key = None
        for d in filtered:
            dt = date.fromisoformat(d)
            iso = dt.isocalendar()
            key = (iso[0], iso[1])
            if prev_key is not None and key != prev_key:
                rebalance.append(prev_date)  # type: ignore[name-defined]
            prev_key = key
            prev_date = d
        rebalance.append(filtered[-1])
        return rebalance

    # Monthly: last trading day of each YYYY-MM
    prev_ym = None
    prev_d = filtered[0]
    for d in filtered:
        ym = d[:7]
        if prev_ym is not None and ym != prev_ym:
            rebalance.append(prev_d)
        prev_ym = ym
        prev_d = d
    rebalance.append(filtered[-1])
    return rebalance


def _score_universe_as_of(
    conn: sqlite3.Connection,
    symbols: list[str],
    config: dict[str, Any],
    horizon: str,
    as_of_date: str,
    use_ml: bool,
) -> list[dict[str, Any]]:
    if horizon == "short_term":
        return score_short_term(conn, symbols, config, as_of_date=as_of_date)
    if horizon == "long_term":
        return score_long_term(conn, symbols, config, as_of_date=as_of_date)
    return score_medium_term(
        conn, symbols, config, as_of_date=as_of_date, use_ml=use_ml
    )


def run_backtest(
    conn: sqlite3.Connection,
    config: dict[str, Any],
    horizon: str = "medium_term",
    top_n: int = 10,
    years: int = 5,
    start_date: str | None = None,
    end_date: str | None = None,
    slippage_bps: float | None = None,
    risk_off_cash_pct: float | None = None,
    use_ml: bool = True,
) -> dict[str, Any]:
    """Run an equal-weight Top-N backtest with friction costs and macro regime protection."""
    universe_cfg = config.get("universe", {})
    bt_cfg = config.get("backtest", {})

    benchmark = universe_cfg.get("benchmark", "SPY")
    vol_symbol = universe_cfg.get("volatility_symbol", "^VIX")
    freq = bt_cfg.get("rebalance_frequency", "monthly")
    slippage_rate = (
        float(slippage_bps if slippage_bps is not None else bt_cfg.get("slippage_bps", 10))
        / 10_000.0
    )
    cash_pct_risk_off = float(
        risk_off_cash_pct
        if risk_off_cash_pct is not None
        else bt_cfg.get("risk_off_cash_pct", 0.50)
    )

    all_active = get_active_tickers(conn)
    candidates = [s for s in all_active if s not in (benchmark, vol_symbol)]
    if not candidates:
        candidates = [
            s
            for s in universe_cfg.get("initial_tickers", [])
            if s not in (benchmark, vol_symbol)
        ]

    price_lookup = _build_price_lookup(conn, [*candidates, benchmark], end_date=end_date)
    spy_map = price_lookup.get(benchmark, {})
    spy_dates = sorted(spy_map.keys())
    if len(spy_dates) < 2:
        raise ValueError("Insufficient SPY price history in SQLite for backtesting.")

    eff_end = end_date or spy_dates[-1]
    if start_date:
        eff_start = start_date
    else:
        target_start = (date.fromisoformat(eff_end) - timedelta(days=365 * years)).isoformat()
        # Ensure at least 130 trading days of warmup if available
        warmup_floor = spy_dates[min(130, len(spy_dates) - 2)]
        eff_start = max(target_start, warmup_floor)

    rebalance_dates = _select_rebalance_dates(spy_dates, eff_start, eff_end, frequency=freq)
    if len(rebalance_dates) < 2:
        raise ValueError("Not enough rebalance periods in the selected date range.")

    equity_curve: list[dict[str, Any]] = [
        {
            "date": rebalance_dates[0],
            "strategy_equity": 1.0,
            "spy_equity": 1.0,
            "strategy_ret": 0.0,
            "spy_ret": 0.0,
            "turnover": 0.0,
            "regime": "INIT",
            "equity_exposure": 1.0,
        }
    ]
    trades: list[dict[str, Any]] = []

    strat_eq = 1.0
    spy_eq = 1.0
    prev_weights: dict[str, float] = {}

    for i in range(len(rebalance_dates) - 1):
        reb_date = rebalance_dates[i]
        next_date = rebalance_dates[i + 1]

        macro = evaluate_macro_regime(conn, config, as_of_date=reb_date)
        regime = macro["regime"]
        equity_alloc = (1.0 - cash_pct_risk_off) if regime == "RISK_OFF" else 1.0

        ranked = _score_universe_as_of(
            conn, candidates, config, horizon=horizon, as_of_date=reb_date, use_ml=use_ml
        )
        selected = [
            r
            for r in ranked
            if r["symbol"] in price_lookup
            and reb_date in price_lookup[r["symbol"]]
            and next_date in price_lookup[r["symbol"]]
        ][:top_n]

        new_weights: dict[str, float] = {}
        if selected and equity_alloc > 0:
            w_each = equity_alloc / len(selected)
            for r in selected:
                new_weights[r["symbol"]] = w_each

        all_syms = set(prev_weights.keys()) | set(new_weights.keys())
        gross_traded = sum(abs(new_weights.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in all_syms)
        turnover = 0.5 * gross_traded
        slippage_cost = gross_traded * slippage_rate

        gross_port_ret = 0.0
        for r in selected:
            sym = r["symbol"]
            w = new_weights[sym]
            p_entry = price_lookup[sym][reb_date]
            p_exit = price_lookup[sym][next_date]
            sym_ret = (p_exit / p_entry) - 1.0
            gross_port_ret += w * sym_ret

            trades.append(
                {
                    "rebalance_date": reb_date,
                    "exit_date": next_date,
                    "symbol": sym,
                    "score": r["score"],
                    "regime": regime,
                    "weight": round(w, 4),
                    "entry_price": round(p_entry, 4),
                    "exit_price": round(p_exit, 4),
                    "period_return_pct": round(sym_ret * 100.0, 2),
                }
            )

        net_strat_ret = gross_port_ret - slippage_cost
        spy_p0 = spy_map[reb_date]
        spy_p1 = spy_map[next_date]
        spy_ret = (spy_p1 / spy_p0) - 1.0

        strat_eq *= 1.0 + net_strat_ret
        spy_eq *= 1.0 + spy_ret

        equity_curve.append(
            {
                "date": next_date,
                "strategy_equity": round(strat_eq, 6),
                "spy_equity": round(spy_eq, 6),
                "strategy_ret": round(net_strat_ret, 6),
                "spy_ret": round(spy_ret, 6),
                "turnover": round(turnover, 4),
                "regime": regime,
                "equity_exposure": round(equity_alloc, 2),
            }
        )
        prev_weights = new_weights

    periods_per_year = 52.0 if freq == "weekly" else 12.0
    metrics = compute_backtest_metrics(
        equity_curve, trades, periods_per_year=periods_per_year
    )

    return {
        "params": {
            "horizon": horizon,
            "top_n": top_n,
            "frequency": freq,
            "start_date": rebalance_dates[0],
            "end_date": rebalance_dates[-1],
            "slippage_bps": round(slippage_rate * 10_000.0, 2),
            "risk_off_cash_pct": cash_pct_risk_off,
        },
        "metrics": metrics,
        "equity_curve": equity_curve,
        "trades": trades,
    }


def export_backtest_results(
    result: dict[str, Any],
    output_dir: str | Path = "data/raw",
) -> dict[str, Path]:
    """Export equity curve (CSV), trades (CSV), and summary metrics (JSON)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    eq_path = out / "backtest_equity.csv"
    trades_path = out / "backtest_trades.csv"
    metrics_path = out / "backtest_metrics.json"

    eq_rows = result.get("equity_curve", [])
    if eq_rows:
        with eq_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(eq_rows[0].keys()))
            writer.writeheader()
            writer.writerows(eq_rows)

    trade_rows = result.get("trades", [])
    if trade_rows:
        with trades_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(trade_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trade_rows)
    else:
        trades_path.write_text("", encoding="utf-8")

    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {"params": result.get("params"), "metrics": result.get("metrics")},
            fh,
            indent=2,
        )

    return {
        "equity_csv": eq_path,
        "trades_csv": trades_path,
        "metrics_json": metrics_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run historical walk-forward backtest.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--horizon",
        default="medium_term",
        choices=("short_term", "medium_term", "long_term"),
    )
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--no-ml", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args(argv)

    config = load_config(args.config)
    db_path = init_db(config["database"]["path"])

    with get_connection(db_path) as conn:
        result = run_backtest(
            conn,
            config,
            horizon=args.horizon,
            top_n=args.top_n,
            years=args.years,
            start_date=args.start_date,
            end_date=args.end_date,
            use_ml=not args.no_ml,
        )

    p = result["params"]
    m = result["metrics"]
    s = m["strategy"]
    b = m["benchmark_spy"]
    c = m["comparison"]

    print(
        f"Backtest [{p['horizon']}] Top {p['top_n']} ({p['start_date']} -> {p['end_date']}, "
        f"slippage={p['slippage_bps']}bps, risk_off_cash={p['risk_off_cash_pct']*100:.0f}%)"
    )
    print("\nMetric               | Strategy   | SPY")
    print("---------------------+------------+-----------")
    print(f"Total Return (%)     | {s['total_return_pct']:<10} | {b['total_return_pct']}")
    print(f"CAGR (%)             | {s['cagr_pct']:<10} | {b['cagr_pct']}")
    print(f"Ann. Volatility (%)  | {s['annualized_volatility_pct']:<10} | {b['annualized_volatility_pct']}")
    print(f"Max Drawdown (%)     | {s['max_drawdown_pct']:<10} | {b['max_drawdown_pct']}")
    print(f"Sharpe Ratio         | {s['sharpe_ratio']:<10} | {b['sharpe_ratio']}")
    print(f"Sortino Ratio        | {s['sortino_ratio']:<10} | {b['sortino_ratio']}")
    print(
        f"\nAlpha (CAGR): {c['alpha_cagr_pct']:+.2f}% | "
        f"Win Rate: {c['win_rate_pct']:.1f}% | "
        f"Ann. Turnover: {c['annual_turnover_pct']:.1f}% | "
        f"Trades: {c['total_trades']} ({c['total_periods']} periods)"
    )

    if args.export:
        paths = export_backtest_results(result, output_dir=args.output_dir)
        print(f"\nExported: {paths['equity_csv']}, {paths['trades_csv']}, {paths['metrics_json']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
