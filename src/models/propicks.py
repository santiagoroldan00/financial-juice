"""InvestingPro-style ProPicks strategy engine, monthly diff tracker, and walk-forward backtester.

Implements 3 concrete monthly-rebalanced Top-10 strategies:
1. `sp500_beater` ("Venciendo al S&P 500"):
   Medium-term relative strength momentum + Financial Health >= 3.0 + Macro Regime adaptation.
2. `strong_upside` ("Strong Upside (Infravaloradas)"):
   Filters companies with fair_value_upside_pct > 10%, analyst_upside_pct > 10%, and Financial Health >= 3.5.
3. `buffett_quality` ("Calidad tipo Buffett"):
   Filters superior ROIC, stable annual operating margins, positive FCF, and controlled debt.

For each strategy, computes and stores in SQLite:
- Current month Top 10 vs. previous month tagged as `NUEVA ENTRADA`, `SE MANTIENE`, or `SALIDA`.
- Walk-forward cumulative backtest vs. SPY (zero look-ahead bias, split-adjusted point-in-time 10-K valuations).
- Historical closed selections & "Acciones Ganadoras Anteriores" (entry date, exit date, real return %).
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
import logging
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

from src.backtest.metrics import compute_backtest_metrics
from src.db.repository import (
    get_active_tickers,
    get_annual_fundamentals_as_of,
    get_latest_valuations,
    get_macro_series_up_to,
    get_prices_for_symbol,
    get_ticker_metadata,
    insert_signals,
    upsert_propicks_history,
    upsert_propicks_picks,
)
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.ingestion.fundamentals import compute_annual_cagr, ingest_fundamentals
from src.ingestion.prices import ingest_prices
from src.ingestion.rate_limiter import load_env_file
from src.ingestion.universe import normalize_symbol
from src.models.valuation import (
    SECTOR_BENCHMARK_DEFAULTS,
    _compute_four_models,
    compute_and_store_valuations,
    compute_financial_health,
    recalculate_fair_value,
)

logger = logging.getLogger(__name__)

PROPICKS_STRATEGIES: dict[str, dict[str, str]] = {
    "sp500_beater": {
        "id": "sp500_beater",
        "name": "Venciendo al S&P 500",
        "subtitle": "Momentum Mediano Plazo + Salud >= 3.0 + Régimen Macro",
        "description": (
            "Combina Fuerza Relativa frente al S&P 500 (1M/3M/6M y consistencia de tendencia) "
            "con Salud Financiera >= 3.0 y protección dinámica según el régimen macroeconómico."
        ),
    },
    "strong_upside": {
        "id": "strong_upside",
        "name": "Strong Upside (Infravaloradas)",
        "subtitle": "Potencial Valor Justo > 10% + Analistas > 10% + Salud >= 3.5",
        "description": (
            "Filtra empresas con Salud Financiera >= 3.5 que cotizan con descuento superior al 10% "
            "tanto frente a su Valor Justo intrínseco como frente al consenso de analistas."
        ),
    },
    "buffett_quality": {
        "id": "buffett_quality",
        "name": "Calidad tipo Buffett",
        "subtitle": "Alto ROIC + Margen Operativo Estable + FCF Positivo + Baja Deuda",
        "description": (
            "Selecciona empresas con ventajas competitivas duraderas: elevado ROIC, márgenes "
            "operativos estables en reportes 10-K, flujo de caja libre positivo y deuda controlada."
        ),
    },
}


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _median(vals: list[float], fallback: float) -> float:
    if not vals:
        return fallback
    s = sorted(vals)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _pct_return(closes: list[float], end_idx: int, lookback: int) -> float:
    """Compute return ending at closes[end_idx - 1] over `lookback` bars."""
    if end_idx <= 1:
        return 0.0
    start_pos = max(0, end_idx - 1 - lookback)
    p0 = closes[start_pos]
    p1 = closes[end_idx - 1]
    return ((p1 / p0) - 1.0) if p0 > 0 else 0.0


def _annualized_vol(closes: list[float], end_idx: int, window: int = 63) -> float:
    start_pos = max(0, end_idx - 1 - window)
    sub = closes[start_pos:end_idx]
    if len(sub) < 3:
        return 0.25
    rets = [(sub[i] / sub[i - 1]) - 1.0 for i in range(1, len(sub)) if sub[i - 1] > 0]
    if len(rets) < 2:
        return 0.25
    mean_r = sum(rets) / len(rets)
    var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
    return max(math.sqrt(max(var, 0.0)) * math.sqrt(252.0), 0.05)


def _trend_consistency(closes: list[float], end_idx: int, window: int = 63) -> float:
    if end_idx < 55:
        return 0.5
    hits = 0
    total = 0
    start_pos = max(50, end_idx - window)
    for i in range(start_pos, end_idx):
        sma50 = sum(closes[i - 50 : i]) / 50.0
        if closes[i] > sma50:
            hits += 1
        total += 1
    return (hits / total) if total > 0 else 0.5


class _PointInTimeUniverse:
    """Preloads SQLite prices, macro, and 10-K filings once for fast, zero-look-ahead evaluation."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        symbols: list[str],
        config: dict[str, Any],
        max_date: str | None = None,
    ) -> None:
        self.config = config
        universe_cfg = config.get("universe", {})
        self.benchmark = universe_cfg.get("benchmark", "SPY")
        self.vol_symbol = universe_cfg.get("volatility_symbol", "^VIX")
        self.symbols = [
            s for s in symbols if s not in (self.benchmark, self.vol_symbol) and not s.startswith("^")
        ]
        self.metadata = get_ticker_metadata(conn, self.symbols)

        # Preload prices (dates, raw close, split-adjusted adj_close)
        self.price_dates: dict[str, list[str]] = {}
        self.raw_closes: dict[str, list[float]] = {}
        self.adj_closes: dict[str, list[float]] = {}
        self.adj_lookup: dict[str, dict[str, float]] = {}

        for sym in [*self.symbols, self.benchmark, self.vol_symbol]:
            bars = get_prices_for_symbol(conn, sym, end_date=max_date)
            dates: list[str] = []
            raws: list[float] = []
            adjs: list[float] = []
            amap: dict[str, float] = {}
            for b in bars:
                c = _safe_float(b.get("close"))
                ac = _safe_float(b.get("adj_close")) or c
                if c is not None and c > 0 and ac is not None and ac > 0:
                    d = b["date"]
                    dates.append(d)
                    raws.append(c)
                    adjs.append(ac)
                    amap[d] = ac
            self.price_dates[sym] = dates
            self.raw_closes[sym] = raws
            self.adj_closes[sym] = adjs
            self.adj_lookup[sym] = amap

        # Preload macro series
        self.macro_data: dict[str, tuple[list[str], list[float]]] = {}
        for sid in ("VIXCLS", "T10Y2Y", "BAMLH0A0HYM2", "FEDFUNDS"):
            obs = get_macro_series_up_to(conn, sid, end_date=max_date)
            m_dates = [r["date"] for r in obs if _safe_float(r.get("value")) is not None]
            m_vals = [float(r["value"]) for r in obs if _safe_float(r.get("value")) is not None]
            self.macro_data[sid] = (m_dates, m_vals)

        # Preload strictly annual (10-K) fundamentals up to max_date
        eff_max = max_date or "9999-12-31"
        self.annual_filings: dict[str, list[dict[str, Any]]] = {}
        for sym in self.symbols:
            # Load all 10-K rows <= eff_max; at each as_of_date we filter filing_date <= as_of_date
            self.annual_filings[sym] = get_annual_fundamentals_as_of(conn, sym, eff_max)

        # Preload stored live valuations keyed by symbol
        self.stored_valuations: dict[str, dict[str, Any]] = {
            r["symbol"]: r
            for r in get_latest_valuations(conn, symbols=self.symbols, as_of_date=max_date)
        }

    def latest_trading_date(self) -> str:
        spy_d = self.price_dates.get(self.benchmark, [])
        if spy_d:
            return spy_d[-1]
        all_last = [d[-1] for d in self.price_dates.values() if d]
        return max(all_last) if all_last else date.today().isoformat()

    def monthly_rebalance_dates(self, start_date: str, end_date: str) -> list[str]:
        """Return last trading day of each calendar month in [start_date, end_date]."""
        spy_d = [d for d in self.price_dates.get(self.benchmark, []) if start_date <= d <= end_date]
        if not spy_d:
            return []
        rebalance: list[str] = []
        prev_ym = None
        prev_d = spy_d[0]
        for d in spy_d:
            ym = d[:7]
            if prev_ym is not None and ym != prev_ym:
                rebalance.append(prev_d)
            prev_ym = ym
            prev_d = d
        rebalance.append(spy_d[-1])
        return rebalance

    def _latest_macro_val(self, series_id: str, as_of_date: str) -> float | None:
        m_dates, m_vals = self.macro_data.get(series_id, ([], []))
        idx = bisect_right(m_dates, as_of_date)
        return m_vals[idx - 1] if idx > 0 else None

    def evaluate_macro_as_of(self, as_of_date: str) -> dict[str, Any]:
        models_cfg = self.config.get("models", {}).get("macro_regime", {})
        sma_period = int(models_cfg.get("sma_period", 200))
        vix_low = float(models_cfg.get("vix_low", 15.0))
        vix_high = float(models_cfg.get("vix_high", 25.0))

        spy_d = self.price_dates.get(self.benchmark, [])
        spy_c = self.adj_closes.get(self.benchmark, [])
        idx = bisect_right(spy_d, as_of_date)
        spy_price = spy_c[idx - 1] if idx > 0 else 0.0
        win = spy_c[max(0, idx - sma_period) : idx]
        spy_sma200 = (sum(win) / len(win)) if win else 0.0
        above_sma = bool(win and spy_price >= spy_sma200)

        vix = self._latest_macro_val("VIXCLS", as_of_date)
        if vix is None:
            vd = self.price_dates.get(self.vol_symbol, [])
            vc = self.raw_closes.get(self.vol_symbol, [])
            v_idx = bisect_right(vd, as_of_date)
            vix = vc[v_idx - 1] if v_idx > 0 else 20.0

        t10y2y = self._latest_macro_val("T10Y2Y", as_of_date)
        if t10y2y is None:
            t10y2y = 0.0
        hy = self._latest_macro_val("BAMLH0A0HYM2", as_of_date)
        if hy is None:
            hy = 4.0

        score = 0.0
        if win:
            score += 1.0 if above_sma else -1.0
        if vix < vix_low:
            score += 1.0
        elif vix > vix_high:
            score -= 1.0
        if t10y2y >= 0.0:
            score += 0.5
        elif t10y2y < -0.5:
            score -= 0.5
        if hy < 4.0:
            score += 0.5
        elif hy > 5.5:
            score -= 0.5

        regime = "RISK_ON" if score >= 1.0 else ("RISK_OFF" if score <= -1.0 else "NEUTRAL")
        return {
            "regime": regime,
            "regime_score": round(score, 2),
            "as_of_date": as_of_date,
            "spy_price": round(spy_price, 2),
            "spy_sma200": round(spy_sma200, 2),
            "vix_level": round(vix, 2),
            "t10y2y": round(t10y2y, 2),
            "hy_spread": round(hy, 2),
        }

    def _resolve_point_in_time_shares(
        self,
        sym: str,
        latest_10k: dict[str, Any],
        as_of_idx: int,
    ) -> float | None:
        """Return split-adjusted share count matching raw_closes[sym][as_of_idx - 1], using only data <= as_of_date."""
        sec_shares = _safe_float(latest_10k.get("shares_outstanding"))
        if sec_shares is None or sec_shares <= 0:
            return None

        dates = self.price_dates[sym]
        raws = self.raw_closes[sym]
        adjs = self.adj_closes[sym]

        f_idx = bisect_right(dates, latest_10k["filing_date"])
        if f_idx <= 0:
            f_idx = 1

        raw_now = raws[as_of_idx - 1]
        adj_now = adjs[as_of_idx - 1]
        raw_fil = raws[f_idx - 1]
        adj_fil = adjs[f_idx - 1]

        shares = sec_shares
        if raw_now > 0 and adj_now > 0 and raw_fil > 0 and adj_fil > 0:
            ratio_fil = raw_fil / adj_fil
            ratio_now = raw_now / adj_now
            split_ratio = ratio_fil / ratio_now
            # Apply split adjustment only on actual stock splits (>= 1.4x or <= 0.7x), ignoring tiny dividend drift
            if split_ratio >= 1.4 or split_ratio <= 0.7:
                shares = sec_shares * split_ratio

        # Dual-class Class A vs Class B share unit check at filing_date (e.g. BRK-B 1500:1 conversion)
        rev = _safe_float(latest_10k.get("revenue")) or 0.0
        if rev > 1e9 and (shares * raw_fil) < (0.015 * rev):
            if 0.2 * rev <= (shares * 1500.0 * raw_fil) <= 15.0 * rev:
                shares *= 1500.0

        return shares

    def build_snapshots_as_of(
        self,
        as_of_date: str,
        use_stored_live_valuations: bool = False,
    ) -> list[dict[str, Any]]:
        """Build point-in-time fundamental, valuation, health, and momentum metrics for all symbols <= as_of_date."""
        val_cfg = self.config.get("valuation", {})
        pe_cfg = val_cfg.get("pe_target", {})
        ev_cfg = val_cfg.get("ev_ebitda", {})
        default_pe = float(pe_cfg.get("default_sector_pe", 24.0))
        min_pe = float(pe_cfg.get("min_target_pe", 12.0))
        max_pe = float(pe_cfg.get("max_target_pe", 32.0))
        default_ev = float(ev_cfg.get("default_sector_ev_ebitda", 16.0))
        min_ev = float(ev_cfg.get("min_target_ev_ebitda", 8.0))
        max_ev = float(ev_cfg.get("max_target_ev_ebitda", 24.0))

        spy_d = self.price_dates.get(self.benchmark, [])
        spy_c = self.adj_closes.get(self.benchmark, [])
        spy_idx = bisect_right(spy_d, as_of_date)
        spy_r1 = _pct_return(spy_c, spy_idx, 21) if spy_idx > 1 else 0.0
        spy_r3 = _pct_return(spy_c, spy_idx, 63) if spy_idx > 1 else 0.0
        spy_r6 = _pct_return(spy_c, spy_idx, 126) if spy_idx > 1 else 0.0

        interim: list[dict[str, Any]] = []
        sector_pes: dict[str, list[float]] = {}
        sector_evs: dict[str, list[float]] = {}
        univ_pes: list[float] = []
        univ_evs: list[float] = []

        for sym in self.symbols:
            dates = self.price_dates.get(sym, [])
            idx = bisect_right(dates, as_of_date)
            if idx < 25:
                continue

            # Strictly filter 10-K filings available on or before as_of_date (zero look-ahead)
            avail_10k = [
                r for r in self.annual_filings.get(sym, []) if r["filing_date"] <= as_of_date
            ]
            if not avail_10k:
                continue

            # Deduplicate by period_end keeping latest filing_date <= as_of_date
            seen_pe: set[str] = set()
            periods: list[dict[str, Any]] = []
            for rec in avail_10k:
                pe = rec["period_end"]
                if pe not in seen_pe:
                    seen_pe.add(pe)
                    periods.append(rec)
            periods.sort(key=lambda r: r["period_end"], reverse=True)

            latest = periods[0]
            current_price = self.raw_closes[sym][idx - 1]
            adjs = self.adj_closes[sym]

            # Momentum metrics (using split-adjusted prices)
            r1 = _pct_return(adjs, idx, 21)
            r3 = _pct_return(adjs, idx, 63)
            r6 = _pct_return(adjs, idx, 126)
            rs_1m = (r1 - spy_r1) * 100.0
            rs_3m = (r3 - spy_r3) * 100.0
            rs_6m = (r6 - spy_r6) * 100.0
            consistency = _trend_consistency(adjs, idx, 63)
            vol_ann = _annualized_vol(adjs, idx, 63)
            ram = r6 / vol_ann

            blended_rs = 0.20 * rs_1m + 0.40 * rs_3m + 0.40 * rs_6m
            rs_pts = _clamp((blended_rs + 20.0) / 50.0 * 55.0, 0.0, 55.0)
            cons_pts = consistency * 25.0
            ram_pts = _clamp((ram + 0.5) / 2.5 * 20.0, 0.0, 20.0)
            momentum_score = round(rs_pts + cons_pts + ram_pts, 2)

            # Annual fundamental metrics & multi-year operating margin stability
            revenue = _safe_float(latest.get("revenue")) or 0.0
            op_inc = _safe_float(latest.get("operating_income"))
            ebitda = _safe_float(latest.get("ebitda")) or 0.0
            if op_inc is None:
                op_inc = ebitda
            net_income = _safe_float(latest.get("net_income")) or 0.0
            raw_fcf = _safe_float(latest.get("fcf"))
            fcf = raw_fcf if raw_fcf is not None else (0.85 * net_income if net_income > 0 else 0.0)
            total_debt = _safe_float(latest.get("total_debt")) or 0.0
            cash = _safe_float(latest.get("cash")) or 0.0
            net_debt = total_debt - cash
            roic = _safe_float(latest.get("roic")) or 0.0
            roe = _safe_float(latest.get("roe")) or 0.0

            op_margin = (op_inc / revenue) if (revenue > 0 and op_inc is not None) else 0.0
            fcf_margin = (fcf / revenue) if revenue > 0 else 0.0
            nd_ebitda = (net_debt / ebitda) if ebitda > 0 else (5.0 if net_debt > 0 else 0.0)

            # Operating margin stability across available 10-K years
            hist_op_margins: list[float] = []
            for p in periods[:5]:
                p_rev = _safe_float(p.get("revenue")) or 0.0
                p_op = _safe_float(p.get("operating_income"))
                if p_op is None:
                    p_op = _safe_float(p.get("ebitda"))
                if p_rev > 0 and p_op is not None:
                    hist_op_margins.append((p_op / p_rev) * 100.0)

            if len(hist_op_margins) >= 2:
                mean_opm = sum(hist_op_margins) / len(hist_op_margins)
                op_margin_std_pct = math.sqrt(
                    sum((m - mean_opm) ** 2 for m in hist_op_margins) / len(hist_op_margins)
                )
                op_margin_min_pct = min(hist_op_margins)
            else:
                op_margin_std_pct = 3.0
                op_margin_min_pct = op_margin * 100.0

            rev_cagr = compute_annual_cagr(periods, "revenue", target_years=3.0)
            fcf_cagr = compute_annual_cagr(periods, "fcf", target_years=3.0)
            ni_cagr = compute_annual_cagr(periods, "net_income", target_years=3.0)
            if raw_fcf is None or fcf_cagr == 0.0:
                fcf_cagr = ni_cagr if ni_cagr != 0.0 else rev_cagr

            annual_dict = {
                "revenue": revenue,
                "operating_income": op_inc or 0.0,
                "net_income": net_income,
                "ebitda": ebitda,
                "fcf": fcf,
                "fcf_reported": raw_fcf is not None,
                "total_debt": total_debt,
                "cash": cash,
                "net_debt": net_debt,
                "equity": _safe_float(latest.get("equity")),
                "roic": roic,
                "roe": roe,
                "op_margin": op_margin,
                "fcf_margin": fcf_margin,
                "rev_cagr": rev_cagr,
                "fcf_cagr": fcf_cagr,
                "ni_cagr": ni_cagr,
                "net_debt_to_ebitda": nd_ebitda,
            }
            health = compute_financial_health(annual_dict)

            shares = self._resolve_point_in_time_shares(sym, latest, idx)
            pe_ratio: float | None = None
            ev_to_ebitda: float | None = None
            if shares is not None and shares > 0:
                mkt_cap = current_price * shares
                pe_ratio = (mkt_cap / net_income) if net_income > 0 else None
                ev = mkt_cap + net_debt
                ev_to_ebitda = (ev / ebitda) if (ebitda > 0 and ev > 0) else None

            meta = self.metadata.get(sym) or {}
            sector = (meta.get("sector") or "Unknown").strip()
            industry = (meta.get("industry") or "").strip()

            if pe_ratio is not None and 5.0 <= pe_ratio <= 60.0:
                sector_pes.setdefault(sector.lower(), []).append(pe_ratio)
                univ_pes.append(pe_ratio)
            if ev_to_ebitda is not None and 3.0 <= ev_to_ebitda <= 45.0:
                sector_evs.setdefault(sector.lower(), []).append(ev_to_ebitda)
                univ_evs.append(ev_to_ebitda)

            interim.append(
                {
                    "symbol": sym,
                    "sector": sector,
                    "industry": industry,
                    "current_price": round(current_price, 2),
                    "shares": shares,
                    "annual": annual_dict,
                    "health": health,
                    "pe_ratio": pe_ratio,
                    "ev_to_ebitda": ev_to_ebitda,
                    "op_margin_std_pct": round(op_margin_std_pct, 2),
                    "op_margin_min_pct": round(op_margin_min_pct, 2),
                    "has_momentum": idx >= 63,
                    "momentum_score": momentum_score,
                    "rs_3m_pct": round(rs_3m, 2),
                    "rs_6m_pct": round(rs_6m, 2),
                    "vol_ann_pct": round(vol_ann * 100.0, 2),
                }
            )

        univ_med_pe = _median(univ_pes, default_pe)
        univ_med_ev = _median(univ_evs, default_ev)

        snapshots: list[dict[str, Any]] = []
        for item in interim:
            sym = item["symbol"]
            annual = item["annual"]
            health = item["health"]
            current_price = item["current_price"]
            stored = self.stored_valuations.get(sym)

            # Use stored valuation snapshot on live current evaluation so UI numbers match 100%
            if (
                use_stored_live_valuations
                and stored is not None
                and stored.get("fair_value") is not None
                and stored.get("as_of_date", "")[:7] == as_of_date[:7]
            ):
                fair_value = float(stored["fair_value"])
                fv_upside = float(stored["fair_value_upside_pct"])
                analyst_upside = _safe_float(stored.get("analyst_upside_pct"))
                health_score = float(stored["health_score"])
                health_label = str(stored["health_label"])
                pe_val = _safe_float(stored.get("pe_ratio")) or item["pe_ratio"]
            else:
                analyst_upside = (
                    _safe_float(stored.get("analyst_upside_pct"))
                    if (
                        use_stored_live_valuations
                        and stored is not None
                        and stored.get("as_of_date") == as_of_date
                    )
                    else None
                )
                health_score = health["health_score"]
                health_label = health["health_label"]
                pe_val = item["pe_ratio"]
                shares = item["shares"]

                fair_value = None
                fv_upside = None
                if shares is not None and shares > 0:
                    sec_key = item["sector"].lower()
                    bench_pe, bench_ev = SECTOR_BENCHMARK_DEFAULTS.get(
                        sec_key, (univ_med_pe, univ_med_ev)
                    )
                    if "credit services" in item["industry"].lower() or (
                        sec_key in ("financial services", "financials")
                        and float(annual["roic"]) > 0.35
                        and float(annual["op_margin"]) > 0.40
                    ):
                        bench_pe, bench_ev = (27.0, 19.5)

                    raw_t_pe = (
                        _median(sector_pes[sec_key], bench_pe)
                        if len(sector_pes.get(sec_key, [])) >= 3
                        else bench_pe
                    )
                    raw_t_ev = (
                        _median(sector_evs[sec_key], bench_ev)
                        if len(sector_evs.get(sec_key, [])) >= 3
                        else bench_ev
                    )
                    q_mult = _clamp(0.85 + 0.065 * health_score, 0.90, 1.15)
                    t_pe = _clamp(raw_t_pe * q_mult, min_pe, max_pe)
                    t_ev = _clamp(raw_t_ev * q_mult, min_ev, max_ev)

                    models = _compute_four_models(
                        annual=annual,
                        current_price=current_price,
                        shares=shares,
                        target_pe=t_pe,
                        target_ev_ebitda=t_ev,
                        val_cfg=val_cfg,
                    )
                    fair_value, fv_upside = recalculate_fair_value(models, current_price)
                    # Guard against historical data-unit outliers (> +350% or < -90%)
                    if fv_upside is not None and (fv_upside > 350.0 or fv_upside < -90.0):
                        fair_value, fv_upside = None, None

            snapshots.append(
                {
                    "symbol": sym,
                    "current_price": current_price,
                    "fair_value": fair_value,
                    "fair_value_upside_pct": fv_upside,
                    "analyst_upside_pct": analyst_upside,
                    "health_score": health_score,
                    "health_label": health_label,
                    "fcf": annual["fcf"],
                    "roic_pct": round(float(annual["roic"]) * 100.0, 2),
                    "op_margin_pct": round(float(annual["op_margin"]) * 100.0, 2),
                    "op_margin_std_pct": item["op_margin_std_pct"],
                    "op_margin_min_pct": item["op_margin_min_pct"],
                    "fcf_margin_pct": round(float(annual["fcf_margin"]) * 100.0, 2),
                    "rev_cagr_pct": round(float(annual["rev_cagr"]) * 100.0, 2),
                    "net_debt_to_ebitda": round(float(annual["net_debt_to_ebitda"]), 2),
                    "pe_ratio": round(pe_val, 2) if pe_val is not None else None,
                    "has_momentum": item["has_momentum"],
                    "momentum_score": item["momentum_score"],
                    "rs_3m_pct": item["rs_3m_pct"],
                    "rs_6m_pct": item["rs_6m_pct"],
                    "vol_ann_pct": item["vol_ann_pct"],
                }
            )

        return snapshots


def select_strategy_top_picks(
    strategy_id: str,
    snapshots: list[dict[str, Any]],
    macro_regime: dict[str, Any],
    top_n: int = 10,
    require_analyst_for_strong_upside: bool = True,
) -> list[dict[str, Any]]:
    """Filter and rank candidate snapshots for one ProPicks strategy (up to Top N)."""
    regime = macro_regime.get("regime", "NEUTRAL")
    scored: list[dict[str, Any]] = []

    if strategy_id == "sp500_beater":
        for s in snapshots:
            if not s["has_momentum"] or s["health_score"] < 3.0:
                continue
            mom = s["momentum_score"]
            hlth = (s["health_score"] / 5.0) * 100.0
            low_vol = _clamp((45.0 - s["vol_ann_pct"]) / 30.0 * 100.0, 0.0, 100.0)
            fv_up = s["fair_value_upside_pct"] if s["fair_value_upside_pct"] is not None else 0.0
            val_cushion = _clamp((fv_up + 35.0) / 70.0 * 100.0, 0.0, 100.0)

            if regime == "RISK_ON":
                score = 0.62 * mom + 0.25 * hlth + 0.13 * val_cushion
            elif regime == "NEUTRAL":
                score = 0.50 * mom + 0.32 * hlth + 0.18 * (0.5 * low_vol + 0.5 * val_cushion)
            else:
                score = 0.35 * mom + 0.40 * hlth + 0.25 * (0.6 * low_vol + 0.4 * val_cushion)

            rationale = (
                f"RS 3M/6M: {s['rs_3m_pct']:+.1f}%/{s['rs_6m_pct']:+.1f}% | "
                f"Salud {s['health_score']:.2f}/5 ({s['health_label']}) | Régimen {regime}"
            )
            scored.append({**s, "strategy_score": round(score, 2), "rationale": rationale})

    elif strategy_id == "strong_upside":
        has_any_analyst = any(s.get("analyst_upside_pct") is not None for s in snapshots)
        enforce_analyst = require_analyst_for_strong_upside and has_any_analyst

        for s in snapshots:
            fv_up = s.get("fair_value_upside_pct")
            an_up = s.get("analyst_upside_pct")
            if fv_up is None or fv_up <= 10.0:
                continue
            if s["health_score"] < 3.5:
                continue
            if enforce_analyst and (an_up is None or an_up <= 10.0):
                continue

            fv_pts = _clamp(fv_up / 60.0 * 100.0, 0.0, 100.0)
            an_eff = an_up if an_up is not None else fv_up
            an_pts = _clamp(an_eff / 60.0 * 100.0, 0.0, 100.0)
            hlth_pts = (s["health_score"] / 5.0) * 100.0
            score = 0.45 * fv_pts + 0.25 * an_pts + 0.30 * hlth_pts

            an_txt = f"Analistas {an_up:+.1f}%" if an_up is not None else "Descuento intrínseco"
            rationale = (
                f"Potencial Valor Justo {fv_up:+.1f}% | {an_txt} | "
                f"Salud {s['health_score']:.2f}/5 ({s['health_label']})"
            )
            scored.append({**s, "strategy_score": round(score, 2), "rationale": rationale})

    elif strategy_id == "buffett_quality":
        # Prefer ROIC >= 15%; allow >= 12% only if < 5 candidates pass 15%
        for roic_floor in (15.0, 12.0):
            scored.clear()
            for s in snapshots:
                if s["fcf"] <= 0:
                    continue
                if s["roic_pct"] < roic_floor:
                    continue
                if s["op_margin_pct"] < 12.0 or s["op_margin_min_pct"] <= 0.0:
                    continue
                if s["op_margin_std_pct"] > 8.5:
                    continue
                if s["net_debt_to_ebitda"] > 2.2:
                    continue

                roic_pts = _clamp(s["roic_pct"] / 35.0 * 100.0, 0.0, 100.0)
                stab_mult = _clamp(1.0 - (s["op_margin_std_pct"] / 10.0), 0.25, 1.0)
                margin_pts = _clamp(s["op_margin_pct"] / 35.0 * 100.0, 0.0, 100.0) * stab_mult
                debt_fcf_pts = 0.55 * _clamp(
                    s["fcf_margin_pct"] / 25.0 * 100.0, 0.0, 100.0
                ) + 0.45 * _clamp((2.5 - s["net_debt_to_ebitda"]) / 2.5 * 100.0, 0.0, 100.0)
                fv_up = s["fair_value_upside_pct"] if s["fair_value_upside_pct"] is not None else 0.0
                val_pts = _clamp((fv_up + 30.0) / 60.0 * 100.0, 0.0, 100.0)

                score = 0.35 * roic_pts + 0.25 * margin_pts + 0.25 * debt_fcf_pts + 0.15 * val_pts
                rationale = (
                    f"ROIC {s['roic_pct']:.1f}% | Margen Op {s['op_margin_pct']:.1f}% "
                    f"(±{s['op_margin_std_pct']:.1f}%) | ND/EBITDA {s['net_debt_to_ebitda']:.2f}x"
                )
                scored.append({**s, "strategy_score": round(score, 2), "rationale": rationale})

            if len(scored) >= 5:
                break
    else:
        raise ValueError(f"Unknown ProPicks strategy_id: {strategy_id}")

    scored.sort(key=lambda r: (r["strategy_score"], r["health_score"]), reverse=True)
    top = scored[:top_n]
    for idx, item in enumerate(top, start=1):
        item["rank"] = idx
    return top


def tag_monthly_changes(
    current_picks: list[dict[str, Any]],
    previous_picks: list[dict[str, Any]],
    current_snapshots_by_sym: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare current month Top-N against previous month Top-N.

    Tags each active pick as `NUEVA ENTRADA` or `SE MANTIENE`, and builds `SALIDA` items
    for stocks that were in last month's portfolio and exited this month.
    """
    prev_syms = {p["symbol"] for p in previous_picks}
    curr_syms = {p["symbol"] for p in current_picks}

    tagged_active: list[dict[str, Any]] = []
    for pick in current_picks:
        status = "SE MANTIENE" if pick["symbol"] in prev_syms else "NUEVA ENTRADA"
        tagged_active.append({**pick, "status": status})

    exited: list[dict[str, Any]] = []
    for prev in previous_picks:
        sym = prev["symbol"]
        if sym in curr_syms:
            continue
        snap = current_snapshots_by_sym.get(sym, prev)
        exited.append(
            {
                **snap,
                "rank": None,
                "status": "SALIDA",
                "strategy_score": prev.get("strategy_score"),
                "rationale": f"Salió de la selección mensual (mes previo score={prev.get('strategy_score')}).",
            }
        )

    return tagged_active, exited


def _run_strategy_walkforward_backtest(
    strategy_id: str,
    pit: _PointInTimeUniverse,
    rebalance_dates: list[str],
    snapshots_by_date: dict[str, list[dict[str, Any]]],
    macros_by_date: dict[str, dict[str, Any]],
    top_n: int,
    slippage_rate: float,
    risk_off_cash_pct: float,
) -> dict[str, Any]:
    """Simulate monthly walk-forward portfolio and track multi-month closed positions."""
    spy_map = pit.adj_lookup.get(pit.benchmark, {})
    equity_curve: list[dict[str, Any]] = [
        {
            "date": rebalance_dates[0],
            "strategy_equity": 1.0,
            "spy_equity": 1.0,
            "strategy_ret": 0.0,
            "spy_ret": 0.0,
            "turnover": 0.0,
            "regime": macros_by_date[rebalance_dates[0]]["regime"],
            "holdings_count": 0,
        }
    ]

    strat_eq = 1.0
    spy_eq = 1.0
    prev_weights: dict[str, float] = {}
    period_trades: list[dict[str, Any]] = []

    # Continuous position tracking from actual NUEVA ENTRADA until SALIDA
    open_positions: dict[str, dict[str, Any]] = {}
    closed_positions: list[dict[str, Any]] = []

    for i in range(len(rebalance_dates) - 1):
        reb_date = rebalance_dates[i]
        next_date = rebalance_dates[i + 1]
        macro = macros_by_date[reb_date]
        regime = macro["regime"]

        picks = select_strategy_top_picks(
            strategy_id,
            snapshots_by_date[reb_date],
            macro,
            top_n=top_n,
            require_analyst_for_strong_upside=False,  # Avoid historical analyst look-ahead
        )

        tradable = [
            p
            for p in picks
            if reb_date in pit.adj_lookup.get(p["symbol"], {})
            and next_date in pit.adj_lookup.get(p["symbol"], {})
        ]

        # Close positions that exited at reb_date
        curr_set = {p["symbol"] for p in tradable}
        for sym in list(open_positions.keys()):
            if sym not in curr_set:
                pos = open_positions.pop(sym)
                exit_adj = pit.adj_lookup[sym].get(reb_date, pos["last_adj_price"])
                ret_pct = ((exit_adj / pos["entry_adj_price"]) - 1.0) * 100.0
                closed_positions.append(
                    {
                        "strategy_id": strategy_id,
                        "symbol": sym,
                        "entry_date": pos["entry_date"],
                        "exit_date": reb_date,
                        "entry_price": round(pos["entry_raw_price"], 2),
                        "exit_price": round(self_raw_price(pit, sym, reb_date, exit_adj), 2),
                        "return_pct": round(ret_pct, 2),
                        "months_held": pos["months_held"],
                    }
                )

        # Open or advance active positions
        for p in tradable:
            sym = p["symbol"]
            adj_entry = pit.adj_lookup[sym][reb_date]
            if sym not in open_positions:
                open_positions[sym] = {
                    "entry_date": reb_date,
                    "entry_adj_price": adj_entry,
                    "entry_raw_price": p["current_price"],
                    "last_adj_price": pit.adj_lookup[sym][next_date],
                    "months_held": 1,
                }
            else:
                open_positions[sym]["last_adj_price"] = pit.adj_lookup[sym][next_date]
                open_positions[sym]["months_held"] += 1

        # Portfolio allocation (cap single-stock weight at 25% when < 4 qualify)
        base_alloc = (
            (1.0 - risk_off_cash_pct)
            if (strategy_id == "sp500_beater" and regime == "RISK_OFF")
            else 1.0
        )
        new_weights: dict[str, float] = {}
        if tradable and base_alloc > 0:
            w_each = min(base_alloc / len(tradable), 0.25)
            for p in tradable:
                new_weights[p["symbol"]] = w_each

        all_syms = set(prev_weights.keys()) | set(new_weights.keys())
        gross_traded = sum(abs(new_weights.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in all_syms)
        turnover = 0.5 * gross_traded
        slippage_cost = gross_traded * slippage_rate

        gross_ret = 0.0
        for p in tradable:
            sym = p["symbol"]
            w = new_weights[sym]
            p0 = pit.adj_lookup[sym][reb_date]
            p1 = pit.adj_lookup[sym][next_date]
            s_ret = (p1 / p0) - 1.0
            gross_ret += w * s_ret
            period_trades.append(
                {
                    "rebalance_date": reb_date,
                    "exit_date": next_date,
                    "symbol": sym,
                    "period_return_pct": round(s_ret * 100.0, 2),
                }
            )

        net_ret = gross_ret - slippage_cost
        spy_ret = (spy_map[next_date] / spy_map[reb_date]) - 1.0

        strat_eq *= 1.0 + net_ret
        spy_eq *= 1.0 + spy_ret

        equity_curve.append(
            {
                "date": next_date,
                "strategy_equity": round(strat_eq, 6),
                "spy_equity": round(spy_eq, 6),
                "strategy_ret": round(net_ret, 6),
                "spy_ret": round(spy_ret, 6),
                "turnover": round(turnover, 4),
                "regime": regime,
                "holdings_count": len(tradable),
            }
        )
        prev_weights = new_weights

    metrics = compute_backtest_metrics(equity_curve, period_trades, periods_per_year=12.0)
    # Sort closed positions newest exit first
    closed_positions.sort(key=lambda r: (r["exit_date"], r["return_pct"]), reverse=True)
    past_winners = [c for c in closed_positions if c["return_pct"] > 0]
    past_winners.sort(key=lambda r: r["return_pct"], reverse=True)

    return {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "closed_positions": closed_positions,
        "past_winners": past_winners,
    }


def self_raw_price(pit: _PointInTimeUniverse, sym: str, target_date: str, fallback: float) -> float:
    dates = pit.price_dates.get(sym, [])
    idx = bisect_right(dates, target_date)
    if idx > 0:
        return pit.raw_closes[sym][idx - 1]
    return fallback


def run_propicks_pipeline(
    conn: sqlite3.Connection,
    config: dict[str, Any],
    symbols: list[str] | None = None,
    as_of_date: str | None = None,
    top_n: int = 10,
    years: int = 4,
    persist: bool = True,
    save_signals_log: bool = False,
) -> dict[str, Any]:
    """Run all 3 ProPicks strategies: current vs. prior month diff, walk-forward backtests, and SQLite persistence."""
    universe_cfg = config.get("universe", {})
    bt_cfg = config.get("backtest", {})
    slippage_rate = float(bt_cfg.get("slippage_bps", 10)) / 10_000.0
    risk_off_cash_pct = float(bt_cfg.get("risk_off_cash_pct", 0.50))

    if symbols is None:
        symbols = get_active_tickers(conn)
        if not symbols:
            symbols = [normalize_symbol(s) for s in universe_cfg.get("initial_tickers", [])]

    pit = _PointInTimeUniverse(conn, symbols, config, max_date=as_of_date)
    eff_date = as_of_date or pit.latest_trading_date()

    # Determine earliest date where >= 3 tickers have filed 10-Ks so backtest starts with real fundamental coverage
    earliest_filings = sorted(
        min(r["filing_date"] for r in rows)
        for rows in pit.annual_filings.values()
        if rows
    )
    min_fund_date = (
        earliest_filings[min(2, len(earliest_filings) - 1)]
        if earliest_filings
        else eff_date
    )
    target_start = (date.fromisoformat(eff_date) - timedelta(days=365 * years)).isoformat()
    bt_start = max(target_start, min_fund_date)

    rebalance_dates = pit.monthly_rebalance_dates(bt_start, eff_date)
    # Ensure at least current and previous month dates if available
    all_recent_months = pit.monthly_rebalance_dates(
        (date.fromisoformat(eff_date) - timedelta(days=95)).isoformat(), eff_date
    )
    prev_month_date = all_recent_months[-2] if len(all_recent_months) >= 2 else None

    # Precompute point-in-time snapshots once across all needed dates
    needed_dates = set(rebalance_dates)
    needed_dates.add(eff_date)
    if prev_month_date:
        needed_dates.add(prev_month_date)

    snapshots_by_date: dict[str, list[dict[str, Any]]] = {}
    macros_by_date: dict[str, dict[str, Any]] = {}
    for d in sorted(needed_dates):
        macros_by_date[d] = pit.evaluate_macro_as_of(d)
        snapshots_by_date[d] = pit.build_snapshots_as_of(
            d,
            use_stored_live_valuations=(d == eff_date),
        )

    current_macro = macros_by_date[eff_date]
    curr_snaps = snapshots_by_date[eff_date]
    curr_snaps_by_sym = {s["symbol"]: s for s in curr_snaps}

    now_iso = datetime.now(timezone.utc).isoformat()
    strategies_out: dict[str, Any] = {}
    signals_to_log: list[dict[str, Any]] = []

    for strat_id, meta in PROPICKS_STRATEGIES.items():
        curr_picks = select_strategy_top_picks(
            strat_id,
            curr_snaps,
            current_macro,
            top_n=top_n,
            require_analyst_for_strong_upside=True,
        )
        if prev_month_date:
            prev_picks = select_strategy_top_picks(
                strat_id,
                snapshots_by_date[prev_month_date],
                macros_by_date[prev_month_date],
                top_n=top_n,
                require_analyst_for_strong_upside=False,
            )
        else:
            prev_picks = []

        active_tagged, exited_tagged = tag_monthly_changes(
            curr_picks, prev_picks, curr_snaps_by_sym
        )

        if len(rebalance_dates) >= 2:
            bt = _run_strategy_walkforward_backtest(
                strategy_id=strat_id,
                pit=pit,
                rebalance_dates=rebalance_dates,
                snapshots_by_date=snapshots_by_date,
                macros_by_date=macros_by_date,
                top_n=top_n,
                slippage_rate=slippage_rate,
                risk_off_cash_pct=risk_off_cash_pct,
            )
        else:
            bt = {
                "metrics": {"strategy": {}, "benchmark_spy": {}, "comparison": {}},
                "equity_curve": [],
                "closed_positions": [],
                "past_winners": [],
            }

        if persist:
            upsert_propicks_picks(
                conn,
                strategy_id=strat_id,
                as_of_date=eff_date,
                rows=[*active_tagged, *exited_tagged],
            )
            upsert_propicks_history(
                conn,
                strategy_id=strat_id,
                as_of_date=eff_date,
                metrics=bt["metrics"],
                equity_curve=bt["equity_curve"],
                closed_positions=bt["closed_positions"],
                updated_at=now_iso,
            )

        if save_signals_log:
            for p in active_tagged:
                signals_to_log.append(
                    {
                        "created_at": f"{eff_date}T00:00:00+00:00",
                        "symbol": p["symbol"],
                        "horizon": strat_id,
                        "score": p["strategy_score"],
                        "regime": current_macro["regime"],
                        "entry_price": p["current_price"],
                        "rationale": f"[{p['status']}] {p['rationale']}",
                    }
                )

        strategies_out[strat_id] = {
            "meta": meta,
            "as_of_date": eff_date,
            "previous_month_date": prev_month_date,
            "active_picks": active_tagged,
            "exited_picks": exited_tagged,
            "backtest": bt,
        }

    if save_signals_log and signals_to_log:
        insert_signals(conn, signals_to_log)

    return {
        "as_of_date": eff_date,
        "previous_month_date": prev_month_date,
        "macro_regime": current_macro,
        "strategies": strategies_out,
    }


def _render_table(headers: list[str], rows: list[list[str]]) -> None:
    if not rows:
        print("  (Sin acciones que cumplan todos los filtros estrictos en este corte)")
        return
    widths = [
        max(len(headers[c]), *(len(r[c]) for r in rows))
        for c in range(len(headers))
    ]
    line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print(" | ".join(cell.ljust(w) for cell, w in zip(r, widths)))


def print_propicks_report(report: dict[str, Any]) -> None:
    """Print human-readable ProPicks monthly lists, status diffs, backtest metrics, and past winners."""
    m = report["macro_regime"]
    print(
        f"\nSemáforo Macro ({report['as_of_date']}, comparado vs {report['previous_month_date'] or 'N/A'}): "
        f"{m['regime']} (score={m['regime_score']}) | SPY=${m['spy_price']} vs SMA200=${m['spy_sma200']} | VIX={m['vix_level']}"
    )

    for strat_id, data in report["strategies"].items():
        meta = data["meta"]
        bt = data["backtest"]
        sm = bt["metrics"].get("strategy", {})
        bm = bt["metrics"].get("benchmark_spy", {})
        cm = bt["metrics"].get("comparison", {})

        print(f"\n================================================================================")
        print(f"ESTRATEGIA: {meta['name']}  [{strat_id}]")
        print(f"Regla: {meta['subtitle']}")
        if sm:
            eq = bt["equity_curve"]
            span_txt = f"{eq[0]['date']} -> {eq[-1]['date']}" if eq else "N/A"
            print(
                f"Backtest ({span_txt}): Estrategia {sm.get('total_return_pct', 0):+.1f}% "
                f"(CAGR {sm.get('cagr_pct', 0):+.1f}%, Sharpe {sm.get('sharpe_ratio', 0):.2f}, "
                f"MaxDD {sm.get('max_drawdown_pct', 0):.1f}%) vs SPY {bm.get('total_return_pct', 0):+.1f}% "
                f"(CAGR {bm.get('cagr_pct', 0):+.1f}%) | Alpha: {cm.get('alpha_cagr_pct', 0):+.2f}%"
            )
        print("================================================================================")

        active_rows = [
            [
                str(p.get("rank", "")),
                p["symbol"],
                p["status"],
                f"${p['current_price']:,.2f}",
                f"${p['fair_value']:,.2f} ({p['fair_value_upside_pct']:+.1f}%)"
                if p.get("fair_value") is not None and p.get("fair_value_upside_pct") is not None
                else "N/A",
                f"{p['analyst_upside_pct']:+.1f}%" if p.get("analyst_upside_pct") is not None else "N/A",
                f"{p['health_score']:.2f}/5 ({p['health_label']})",
                f"{p['roic_pct']:.1f}%",
                f"{p['strategy_score']:.1f}",
            ]
            for p in data["active_picks"]
        ]
        print(f"\nSelecciones Activas del Mes ({len(active_rows)}):")
        _render_table(
            ["#", "Ticker", "Estado del Mes", "Precio", "Valor Justo (% Pot.)", "Analistas", "Salud (1-5)", "ROIC%", "Score"],
            active_rows,
        )

        if data["exited_picks"]:
            ex_syms = ", ".join(p["symbol"] for p in data["exited_picks"])
            print(f"Salidas este mes (SALIDA): {ex_syms}")

        winners = bt.get("past_winners", [])[:5]
        if winners:
            print("\nTop Acciones Ganadoras Anteriores (Cerradas):")
            w_rows = [
                [
                    w["symbol"],
                    w["entry_date"],
                    w["exit_date"],
                    str(w["months_held"]),
                    f"${w['entry_price']:,.2f}",
                    f"${w['exit_price']:,.2f}",
                    f"{w['return_pct']:+.1f}%",
                ]
                for w in winners
            ]
            _render_table(
                ["Ticker", "Entrada", "Salida", "Meses", "P. Entrada", "P. Salida", "Retorno Real"],
                w_rows,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ProPicks strategies, monthly status diffs, and walk-forward backtests."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--years", type=int, default=4)
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Number of universe tickers to evaluate/refresh (default: 25).",
    )
    parser.add_argument(
        "--refresh-universe-valuations",
        action="store_true",
        help="Ensure prices, annual 10-K filings, and live valuations/analyst targets are populated for --limit tickers.",
    )
    parser.add_argument("--save-signals", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    load_env_file()
    config = load_config(args.config)
    db_path = init_db(config["database"]["path"])

    with get_connection(db_path) as conn:
        initial = [
            normalize_symbol(s)
            for s in config.get("universe", {}).get("initial_tickers", [])
        ]
        target_symbols = initial[: args.limit] if (initial and args.limit > 0) else get_active_tickers(conn)

        if args.refresh_universe_valuations:
            missing_px = [s for s in target_symbols if not get_prices_for_symbol(conn, s)]
            if missing_px:
                logger.info("Downloading price history for %d additional symbols...", len(missing_px))
                ingest_prices(conn, missing_px, config)
            logger.info("Ensuring clean 10-K annual fundamentals for %d symbols...", len(target_symbols))
            ingest_fundamentals(conn, target_symbols, config, max_filings_per_symbol=5, force_refresh=False)
            logger.info("Computing Fair Value, Financial Health, and Analyst Targets for %d symbols...", len(target_symbols))
            compute_and_store_valuations(conn, target_symbols, config, as_of_date=args.as_of_date, fetch_yfinance=True)

        report = run_propicks_pipeline(
            conn,
            config,
            symbols=target_symbols,
            as_of_date=args.as_of_date,
            top_n=args.top_n,
            years=args.years,
            persist=True,
            save_signals_log=args.save_signals,
        )

    print_propicks_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
