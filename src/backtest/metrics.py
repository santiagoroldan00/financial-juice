"""Performance and risk metrics for strategy backtesting vs. SPY benchmark."""

from __future__ import annotations

import math
from typing import Any


def _safe_float(val: float, default: float = 0.0) -> float:
    return val if math.isfinite(val) else default


def _series_stats(
    equities: list[float],
    period_returns: list[float],
    periods_per_year: float,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    if len(equities) < 2 or equities[0] <= 0:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "annualized_volatility_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
        }

    total_ret = (equities[-1] / equities[0]) - 1.0
    n_periods = max(len(period_returns), 1)
    years = n_periods / periods_per_year
    if years > 0 and equities[-1] > 0:
        cagr = (equities[-1] / equities[0]) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    mean_r = sum(period_returns) / n_periods
    if n_periods > 1:
        var = sum((r - mean_r) ** 2 for r in period_returns) / (n_periods - 1)
        std_r = math.sqrt(max(var, 0.0))
    else:
        std_r = 0.0

    ann_vol = std_r * math.sqrt(periods_per_year)
    rf_period = risk_free_rate / periods_per_year
    excess_mean = mean_r - rf_period
    sharpe = (excess_mean / std_r * math.sqrt(periods_per_year)) if std_r > 0 else 0.0

    downside = [min(0.0, r - rf_period) ** 2 for r in period_returns]
    downside_dev = math.sqrt(sum(downside) / n_periods) if n_periods > 0 else 0.0
    sortino = (
        (excess_mean / downside_dev * math.sqrt(periods_per_year))
        if downside_dev > 0
        else 0.0
    )

    peak = equities[0]
    max_dd = 0.0
    for eq in equities:
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (eq / peak) - 1.0
            if dd < max_dd:
                max_dd = dd

    return {
        "total_return_pct": round(_safe_float(total_ret * 100.0), 2),
        "cagr_pct": round(_safe_float(cagr * 100.0), 2),
        "annualized_volatility_pct": round(_safe_float(ann_vol * 100.0), 2),
        "max_drawdown_pct": round(_safe_float(max_dd * 100.0), 2),
        "sharpe_ratio": round(_safe_float(sharpe), 2),
        "sortino_ratio": round(_safe_float(sortino), 2),
    }


def compute_backtest_metrics(
    equity_curve: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    periods_per_year: float = 12.0,
    risk_free_rate: float = 0.0,
) -> dict[str, Any]:
    """Compute strategy vs. SPY metrics, win rate, and annualized turnover."""
    strat_eq = [float(p["strategy_equity"]) for p in equity_curve]
    spy_eq = [float(p["spy_equity"]) for p in equity_curve]
    strat_rets = [float(p["strategy_ret"]) for p in equity_curve[1:]]
    spy_rets = [float(p["spy_ret"]) for p in equity_curve[1:]]

    strat_stats = _series_stats(strat_eq, strat_rets, periods_per_year, risk_free_rate)
    spy_stats = _series_stats(spy_eq, spy_rets, periods_per_year, risk_free_rate)

    # Win rate across closed holding periods
    closed = [
        float(t["period_return_pct"])
        for t in trades
        if t.get("period_return_pct") is not None
    ]
    win_rate = (
        (sum(1 for r in closed if r > 0) / len(closed) * 100.0)
        if closed
        else 0.0
    )

    # Annualized turnover from period turnover entries
    turnovers = [
        float(p.get("turnover", 0.0))
        for p in equity_curve[1:]
    ]
    avg_period_turnover = (sum(turnovers) / len(turnovers)) if turnovers else 0.0
    annual_turnover_pct = avg_period_turnover * periods_per_year * 100.0

    alpha_cagr = strat_stats["cagr_pct"] - spy_stats["cagr_pct"]

    return {
        "strategy": strat_stats,
        "benchmark_spy": spy_stats,
        "comparison": {
            "alpha_cagr_pct": round(_safe_float(alpha_cagr), 2),
            "win_rate_pct": round(_safe_float(win_rate), 2),
            "annual_turnover_pct": round(_safe_float(annual_turnover_pct), 2),
            "total_trades": len(trades),
            "total_periods": max(len(equity_curve) - 1, 0),
        },
    }
