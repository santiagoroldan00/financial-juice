"""Medium-term horizon model (1 to 6 months): Relative Strength, trend consistency, and optional LightGBM ranker."""

from __future__ import annotations

import logging
import math
import sqlite3
from typing import Any, Iterable

from src.db.repository import get_prices_for_symbol

logger = logging.getLogger(__name__)


def _pct_return(closes: list[float], lookback: int) -> float:
    if len(closes) <= lookback or closes[-lookback - 1] <= 0:
        if len(closes) >= 2 and closes[0] > 0:
            return (closes[-1] / closes[0]) - 1.0
        return 0.0
    return (closes[-1] / closes[-lookback - 1]) - 1.0


def _annualized_volatility(closes: list[float], window: int = 63) -> float:
    sub = closes[-window - 1 :] if len(closes) > window else closes
    if len(sub) < 3:
        return 0.25
    rets = [
        (sub[i] / sub[i - 1]) - 1.0
        for i in range(1, len(sub))
        if sub[i - 1] > 0
    ]
    if len(rets) < 2:
        return 0.25
    mean_r = sum(rets) / len(rets)
    var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
    daily_vol = math.sqrt(max(var, 0.0))
    return max(daily_vol * math.sqrt(252.0), 0.05)


def _trend_consistency(closes: list[float], window: int = 63) -> float:
    """Fraction of trading days in `window` where close > trailing 50-day SMA."""
    if len(closes) < 55:
        return 0.5
    hits = 0
    total = 0
    start = max(50, len(closes) - window)
    for i in range(start, len(closes)):
        sma50 = sum(closes[i - 50 : i]) / 50.0
        if closes[i] > sma50:
            hits += 1
        total += 1
    return (hits / total) if total > 0 else 0.5


def _train_and_predict_lgbm_cross_sectional(
    symbol_series: dict[str, list[float]],
    spy_closes: list[float],
    horizon_days: int = 21,
) -> dict[str, float]:
    """Train a cross-sectional LightGBM model on historical 1M/3M/6M features to predict future return rank.

    Returns {symbol: predicted_percentile_0_to_100}. Returns {} if lightgbm/numpy unavailable or insufficient history.
    """
    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError:
        return {}

    min_len = 130 + horizon_days
    eligible = {s: c for s, c in symbol_series.items() if len(c) >= min_len}
    if len(eligible) < 5 or len(spy_closes) < min_len:
        return {}

    X_train: list[list[float]] = []
    y_train: list[float] = []

    # Sample monthly rebalance points up to `horizon_days` before the end (no look-ahead)
    sample_offsets = list(range(130, len(spy_closes) - horizon_days, 21))
    if not sample_offsets:
        return {}

    for offset in sample_offsets:
        spy_slice = spy_closes[:offset]
        spy_r1 = _pct_return(spy_slice, 21)
        spy_r3 = _pct_return(spy_slice, 63)
        spy_r6 = _pct_return(spy_slice, 126)

        snapshot_feats: list[tuple[str, list[float], float]] = []
        for sym, closes in eligible.items():
            if len(closes) < offset + horizon_days:
                continue
            c_slice = closes[:offset]
            fwd_ret = (closes[offset + horizon_days - 1] / closes[offset - 1]) - 1.0
            feats = [
                _pct_return(c_slice, 21) - spy_r1,
                _pct_return(c_slice, 63) - spy_r3,
                _pct_return(c_slice, 126) - spy_r6,
                _trend_consistency(c_slice, 63),
                _pct_return(c_slice, 126) / _annualized_volatility(c_slice, 63),
            ]
            if all(math.isfinite(x) for x in feats) and math.isfinite(fwd_ret):
                snapshot_feats.append((sym, feats, fwd_ret))

        if len(snapshot_feats) < 4:
            continue

        # Convert forward returns to cross-sectional percentile [0, 1]
        order = sorted(range(len(snapshot_feats)), key=lambda idx: snapshot_feats[idx][2])
        n_items = len(order)
        for rank_pos, orig_idx in enumerate(order):
            X_train.append(snapshot_feats[orig_idx][1])
            y_train.append(rank_pos / max(n_items - 1, 1))

    if len(X_train) < 20:
        return {}

    model = lgb.LGBMRegressor(
        n_estimators=60,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )
    model.fit(np.array(X_train, dtype=float), np.array(y_train, dtype=float))

    spy_r1_now = _pct_return(spy_closes, 21)
    spy_r3_now = _pct_return(spy_closes, 63)
    spy_r6_now = _pct_return(spy_closes, 126)

    preds: dict[str, float] = {}
    for sym, closes in eligible.items():
        feats = [
            _pct_return(closes, 21) - spy_r1_now,
            _pct_return(closes, 63) - spy_r3_now,
            _pct_return(closes, 126) - spy_r6_now,
            _trend_consistency(closes, 63),
            _pct_return(closes, 126) / _annualized_volatility(closes, 63),
        ]
        pred = float(model.predict(np.array([feats], dtype=float))[0])
        preds[sym] = max(0.0, min(100.0, pred * 100.0))

    return preds


def score_medium_term(
    conn: sqlite3.Connection,
    symbols: Iterable[str],
    config: dict[str, Any],
    as_of_date: str | None = None,
    use_ml: bool = True,
) -> list[dict[str, Any]]:
    """Compute medium-term (1-6M) Relative Strength + risk-adjusted momentum + optional LightGBM score."""
    universe_cfg = config.get("universe", {})
    mt_cfg = config.get("models", {}).get("medium_term", {})
    windows = mt_cfg.get("rs_windows_days", [21, 63, 126])
    w1, w3, w6 = int(windows[0]), int(windows[1]), int(windows[2])

    benchmark = universe_cfg.get("benchmark", "SPY")
    spy_bars = get_prices_for_symbol(conn, benchmark, end_date=as_of_date)
    spy_closes = [
        float(b.get("adj_close") or b.get("close"))
        for b in spy_bars
        if (b.get("adj_close") or b.get("close")) is not None
    ]

    spy_r1 = _pct_return(spy_closes, w1) if spy_closes else 0.0
    spy_r3 = _pct_return(spy_closes, w3) if spy_closes else 0.0
    spy_r6 = _pct_return(spy_closes, w6) if spy_closes else 0.0

    symbol_closes: dict[str, list[float]] = {}
    symbol_last_info: dict[str, tuple[str, float]] = {}

    for symbol in symbols:
        bars = get_prices_for_symbol(conn, symbol, end_date=as_of_date)
        closes = [
            float(b.get("adj_close") or b.get("close"))
            for b in bars
            if (b.get("adj_close") or b.get("close")) is not None
            and math.isfinite(float(b.get("adj_close") or b.get("close")))
        ]
        if len(closes) < 25:
            continue
        symbol_closes[symbol] = closes
        symbol_last_info[symbol] = (bars[-1]["date"], closes[-1])

    ml_scores = (
        _train_and_predict_lgbm_cross_sectional(symbol_closes, spy_closes)
        if use_ml and spy_closes
        else {}
    )

    results: list[dict[str, Any]] = []
    for symbol, closes in symbol_closes.items():
        r1 = _pct_return(closes, w1)
        r3 = _pct_return(closes, w3)
        r6 = _pct_return(closes, w6)

        rs_1m = (r1 - spy_r1) * 100.0
        rs_3m = (r3 - spy_r3) * 100.0
        rs_6m = (r6 - spy_r6) * 100.0

        consistency = _trend_consistency(closes, w3)
        vol_ann = _annualized_volatility(closes, w3)
        risk_adj_mom = r6 / vol_ann

        # Quantitative score (0-100)
        # RS weighted: 20% 1M, 40% 3M, 40% 6M; mapped from [-20%, +30%] -> [0, 55]
        blended_rs = 0.20 * rs_1m + 0.40 * rs_3m + 0.40 * rs_6m
        rs_pts = max(0.0, min(55.0, (blended_rs + 20.0) / 50.0 * 55.0))
        cons_pts = consistency * 25.0
        ram_pts = max(0.0, min(20.0, (risk_adj_mom + 0.5) / 2.5 * 20.0))
        quant_score = rs_pts + cons_pts + ram_pts

        ml_score = ml_scores.get(symbol)
        final_score = (
            (0.70 * quant_score + 0.30 * ml_score)
            if ml_score is not None
            else quant_score
        )
        final_score = round(max(0.0, min(100.0, final_score)), 2)

        last_date, last_close = symbol_last_info[symbol]
        rationale = (
            f"RS(1M/3M/6M)={rs_1m:+.1f}%/{rs_3m:+.1f}%/{rs_6m:+.1f}%, "
            f"Consistency={consistency * 100:.0f}%, RiskAdjMom={risk_adj_mom:.2f}"
        )
        if ml_score is not None:
            rationale += f", LGBM={ml_score:.1f}"

        results.append(
            {
                "symbol": symbol,
                "date": last_date,
                "close": round(last_close, 2),
                "score": final_score,
                "quant_score": round(quant_score, 2),
                "ml_score": round(ml_score, 2) if ml_score is not None else None,
                "rs_1m_pct": round(rs_1m, 2),
                "rs_3m_pct": round(rs_3m, 2),
                "rs_6m_pct": round(rs_6m, 2),
                "trend_consistency_pct": round(consistency * 100.0, 1),
                "vol_ann_pct": round(vol_ann * 100.0, 1),
                "risk_adj_momentum": round(risk_adj_mom, 2),
                "rationale": rationale,
            }
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
