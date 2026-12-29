"""Interactive Streamlit dashboard reading exclusively from local SQLite cache."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

# Ensure project root is on sys.path when invoked via `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtest.engine import run_backtest
from src.db.repository import (
    get_all_upcoming_earnings,
    get_cached_explanation,
    get_signals_log,
    get_table_counts,
)
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.models.scorer import run_scoring_pipeline

st.set_page_config(
    page_title="Financial Juice — Stock Advisor",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(ttl=300)
def load_dashboard_snapshot(config_path: str = str(DEFAULT_CONFIG_PATH)):
    """Load macro regime, Top-10 picks, earnings, signals_log, and AI cache from SQLite."""
    config = load_config(config_path)
    db_path = init_db(config["database"]["path"])
    today_str = date.today().isoformat()

    with get_connection(db_path) as conn:
        counts = get_table_counts(conn)
        scoring = run_scoring_pipeline(conn, config, top_n=10, save_signals=False, use_ml=True)
        eff_date = scoring["macro_regime"].get("as_of_date") or today_str
        if eff_date == "N/A":
            eff_date = today_str
        earnings = get_all_upcoming_earnings(conn, eff_date, within_days=14)
        signals = get_signals_log(conn, limit=500)

        ai_cache: dict[tuple[str, str], dict] = {}
        for horizon in ("short_term", "medium_term", "long_term"):
            for row in scoring[horizon]:
                sym = row["symbol"]
                cached = get_cached_explanation(conn, sym, eff_date, horizon)
                if cached is None:
                    # Also check today's date in case explainer was run with today's date
                    cached = get_cached_explanation(conn, sym, today_str, horizon)
                if cached is not None:
                    ai_cache[(horizon, sym)] = cached

    return {
        "config": config,
        "counts": counts,
        "scoring": scoring,
        "earnings": earnings,
        "signals": signals,
        "ai_cache": ai_cache,
    }


@st.cache_data(ttl=300)
def load_backtest_view(horizon: str, years: int, config_path: str = str(DEFAULT_CONFIG_PATH)):
    """Run backtest strictly from SQLite for the selected horizon and lookback."""
    config = load_config(config_path)
    db_path = init_db(config["database"]["path"])
    with get_connection(db_path) as conn:
        return run_backtest(conn, config, horizon=horizon, top_n=10, years=years, use_ml=False)


def render_market_summary(data: dict) -> None:
    st.header("Resumen de Mercado")
    macro = data["scoring"]["macro_regime"]
    regime = macro.get("regime", "NEUTRAL")

    color_map = {"RISK_ON": "🟢", "NEUTRAL": "🟡", "RISK_OFF": "🔴"}
    badge = f"{color_map.get(regime, '⚪')} Régimen Actual: **{regime}** (Score: {macro.get('regime_score')}, Fecha: {macro.get('as_of_date')})"
    if regime == "RISK_ON":
        st.success(badge)
    elif regime == "RISK_OFF":
        st.error(badge)
    else:
        st.warning(badge)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("SPY vs SMA 200", f"${macro.get('spy_price', 0):.2f}", f"SMA200: ${macro.get('spy_sma200', 0):.2f}")
    c2.metric("VIX", f"{macro.get('vix_level', 0):.2f}")
    c3.metric("Curva 10Y-2Y", f"{macro.get('t10y2y', 0):.2f}%")
    c4.metric("Spread HY", f"{macro.get('hy_spread', 0):.2f}%")
    c5.metric("Fed Funds", f"{macro.get('fedfunds', 0):.2f}%")

    st.subheader("Alertas de Earnings Próximos (14 días)")
    earnings = data["earnings"]
    if earnings:
        st.dataframe(pd.DataFrame(earnings), use_container_width=True, hide_index=True)
    else:
        st.info("No hay eventos de earnings registrados en los próximos 14 días.")


def render_top_picks(data: dict) -> None:
    st.header("Selecciones Actuales (Top Picks)")
    horizon_labels = {
        "Corto Plazo (Días a Semanas)": "short_term",
        "Mediano Plazo (1 a 6 Meses)": "medium_term",
        "Largo Plazo (1 a 5+ Años)": "long_term",
    }
    choice = st.selectbox("Selecciona horizonte", list(horizon_labels.keys()))
    horizon = horizon_labels[choice]

    rows = data["scoring"][horizon]
    if not rows:
        st.warning("No hay suficientes datos en SQLite para este horizonte.")
        return

    ai_cache = data["ai_cache"]
    enriched = []
    for r in rows:
        sym = r["symbol"]
        ai = ai_cache.get((horizon, sym))
        why = ai["resumen_tesis"] if ai else r.get("rationale", "")
        conv = ai["nivel_conviccion_cualitativa"] if ai else "N/A"
        enriched.append({**r, "Por qué fue seleccionada": why, "Convicción IA": conv})

    df = pd.DataFrame(enriched)
    drop_cols = [c for c in ("rationale",) if c in df.columns]
    st.dataframe(df.drop(columns=drop_cols), use_container_width=True, hide_index=True)

    st.subheader("Detalle Cualitativo y Banderas Rojas")
    for r in rows:
        sym = r["symbol"]
        ai = ai_cache.get((horizon, sym))
        with st.expander(f"{sym} — Score {r['score']}"):
            if ai:
                st.markdown(f"**Convicción:** `{ai['nivel_conviccion_cualitativa']}`")
                st.markdown(f"**Tesis:** {ai['resumen_tesis']}")
                st.markdown("**Catalizadores:**")
                for cat in ai.get("catalizadores", []):
                    st.markdown(f"- {cat}")
                st.markdown("**Banderas Rojas:**")
                for flag in ai.get("banderas_rojas", []):
                    st.markdown(f"- ⚠️ {flag}")
            else:
                st.caption(
                    "Sin análisis IA cacheado para esta fecha/horizonte. "
                    "Ejecuta `python3 -m src.ai_analyst.explainer` para generarlo."
                )
                st.write(r.get("rationale", ""))


def render_backtest(data: dict) -> None:
    st.header("Backtest vs. Benchmark (SPY)")
    col1, col2 = st.columns(2)
    horizon = col1.selectbox(
        "Horizonte del Backtest",
        ["medium_term", "short_term", "long_term"],
        index=0,
    )
    window_label = col2.selectbox("Ventana", ["1A", "5A", "Máx."], index=1)
    years_map = {"1A": 1, "5A": 5, "Máx.": 10}

    try:
        res = load_backtest_view(horizon, years_map[window_label])
    except Exception as exc:
        st.error(f"No se pudo ejecutar el backtest con los datos actuales: {exc}")
        return

    eq_df = pd.DataFrame(res["equity_curve"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eq_df["date"],
            y=(eq_df["strategy_equity"] - 1.0) * 100.0,
            mode="lines",
            name="Estrategia Top 10",
            line=dict(width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eq_df["date"],
            y=(eq_df["spy_equity"] - 1.0) * 100.0,
            mode="lines",
            name="Benchmark SPY",
            line=dict(width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"Rendimiento Acumulado ({horizon}, {window_label})",
        xaxis_title="Fecha",
        yaxis_title="Retorno Acumulado (%)",
        hovermode="x unified",
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    m = res["metrics"]
    metrics_df = pd.DataFrame(
        [
            {"Métrica": "Retorno Total (%)", "Estrategia": m["strategy"]["total_return_pct"], "SPY": m["benchmark_spy"]["total_return_pct"]},
            {"Métrica": "CAGR (%)", "Estrategia": m["strategy"]["cagr_pct"], "SPY": m["benchmark_spy"]["cagr_pct"]},
            {"Métrica": "Volatilidad Anual (%)", "Estrategia": m["strategy"]["annualized_volatility_pct"], "SPY": m["benchmark_spy"]["annualized_volatility_pct"]},
            {"Métrica": "Max Drawdown (%)", "Estrategia": m["strategy"]["max_drawdown_pct"], "SPY": m["benchmark_spy"]["max_drawdown_pct"]},
            {"Métrica": "Sharpe Ratio", "Estrategia": m["strategy"]["sharpe_ratio"], "SPY": m["benchmark_spy"]["sharpe_ratio"]},
            {"Métrica": "Sortino Ratio", "Estrategia": m["strategy"]["sortino_ratio"], "SPY": m["benchmark_spy"]["sortino_ratio"]},
        ]
    )
    c1, c2 = st.columns([2, 1])
    c1.dataframe(metrics_df, use_container_width=True, hide_index=True)
    comp = m["comparison"]
    c2.metric("Alpha (CAGR)", f"{comp['alpha_cagr_pct']:+.2f}%")
    c2.metric("Win Rate", f"{comp['win_rate_pct']:.1f}%")
    c2.metric("Turnover Anual", f"{comp['annual_turnover_pct']:.1f}%")


def render_signals_history(data: dict) -> None:
    st.header("Historial de Señales (Paper Trading)")
    signals = data["signals"]
    if not signals:
        st.info(
            "Aún no hay señales registradas en `signals_log`. "
            "Ejecuta `python3 -m scripts.run_monthly_rebalance` o `python3 -m src.models.scorer --save-signals`."
        )
        return

    df = pd.DataFrame(signals)
    horizons = ["Todos"] + sorted(df["horizon"].dropna().unique().tolist())
    sel_h = st.selectbox("Filtrar por horizonte", horizons)
    if sel_h != "Todos":
        df = df[df["horizon"] == sel_h]

    closed = df[df["return_pct"].notna()]
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Señales", len(df))
    if not closed.empty:
        win_rate = (closed["return_pct"] > 0).mean() * 100.0
        avg_ret = closed["return_pct"].mean()
        c2.metric("Win Rate Cerradas", f"{win_rate:.1f}%")
        c3.metric("Retorno Promedio", f"{avg_ret:+.2f}%")
    else:
        c2.metric("Señales Abiertas", len(df))
        c3.metric("Cerradas", 0)

    st.dataframe(df, use_container_width=True, hide_index=True)


def main() -> None:
    st.sidebar.title("Financial Juice")
    view = st.sidebar.radio(
        "Navegación",
        [
            "Resumen de Mercado",
            "Selecciones Actuales",
            "Backtest vs. Benchmark",
            "Historial de Señales",
        ],
    )

    data = load_dashboard_snapshot()
    counts = data["counts"]
    if st.sidebar.button("🔄 Actualizar vista"):
        st.cache_data.clear()
        st.rerun()
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"SQLite: {counts.get('tickers', 0)} tickers | "
        f"{counts.get('daily_prices', 0):,} precios | "
        f"{counts.get('signals_log', 0)} señales"
    )

    if view == "Resumen de Mercado":
        render_market_summary(data)
    elif view == "Selecciones Actuales":
        render_top_picks(data)
    elif view == "Backtest vs. Benchmark":
        render_backtest(data)
    else:
        render_signals_history(data)


if __name__ == "__main__":
    main()
