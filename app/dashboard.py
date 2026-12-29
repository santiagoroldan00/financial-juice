"""Financial Juice — InvestingPro-style Stock Research & ProPicks Dashboard.

Organized into 4 clean, decision-oriented views reading from local SQLite cache:
1. ProPicks IA (Vista Principal): Strategy cards, Backtest vs. SPY + Macro semaphore,
   6-column monthly table (`Ticker`, `Estado del Mes`, `Precio`, `Valor Justo (% Potencial)`,
   `Salud (1-5)`, `Por qué fue seleccionada (Gemini)`), and Closed Selections history.
2. Analizador de Acción (Ficha Individual): 3 top cards — (1) Interactive Fair Value with
   checkboxes for each of the 4 models, (2) Visual Analyst Price Target bar (min/mean/max vs price),
   (3) Financial Health 1-5 + 4 pillars; below: Gemini thesis, catalysts, and red flags.
3. Screener Inteligente: Quick presets ("Strong Upside", "Alta Calidad", "Baratas y Sanas")
   + sliders for `Upside %`, `Salud >= X`, and `P/E`.
4. Ideas (Portafolios 13F): Latest SEC Form 13F top holdings of Berkshire Hathaway + 2 funds
   crossed with our Fair Value and Financial Health.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ai_analyst.explainer import explain_top_picks
from src.db.repository import (
    get_latest_explanation_for_symbol,
    get_latest_holdings_13f,
    get_latest_propicks_history,
    get_latest_propicks_picks,
    get_latest_valuations,
    get_table_counts,
    get_ticker_metadata,
)
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.ingestion.holdings_13f import TRACKED_13F_FUNDS, ingest_13f_portfolios
from src.ingestion.rate_limiter import load_env_file
from src.models.macro_regime import evaluate_macro_regime
from src.models.propicks import PROPICKS_STRATEGIES, run_propicks_pipeline
from src.models.valuation import recalculate_fair_value

st.set_page_config(
    page_title="Financial Juice — ProPicks & Análisis",
    page_icon="📈",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.fj-card {
    background-color: #161b26;
    border: 1px solid #262f40;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
}
.fj-card-active {
    background-color: #162421;
    border: 2px solid #10b981;
    border-radius: 12px;
    padding: 15px 17px;
    margin-bottom: 12px;
}
.fj-title {
    font-size: 1.05rem;
    font-weight: 700;
    margin-bottom: 4px;
    color: #f9fafb;
}
.fj-sub {
    font-size: 0.84rem;
    color: #9ca3af;
    margin-bottom: 8px;
}
.fj-big-num {
    font-size: 1.85rem;
    font-weight: 800;
    line-height: 1.15;
}
.fj-green { color: #10b981; }
.fj-red { color: #ef4444; }
.fj-amber { color: #f59e0b; }
.fj-blue { color: #3b82f6; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

NAV_OPTIONS = [
    "ProPicks IA",
    "Analizador de Acción",
    "Screener Inteligente",
    "Ideas (Portafolios 13F)",
]


@st.cache_data(ttl=300)
def load_cached_app_data(config_path: str = str(DEFAULT_CONFIG_PATH)) -> dict[str, Any]:
    """Read all precomputed valuations, ProPicks strategies, AI explanations, and 13F portfolios from SQLite."""
    load_env_file()
    config = load_config(config_path)
    db_path = init_db(config["database"]["path"])

    with get_connection(db_path) as conn:
        counts = get_table_counts(conn)
        macro = evaluate_macro_regime(conn, config)
        valuations = get_latest_valuations(conn)
        val_by_sym = {v["symbol"]: v for v in valuations}
        metadata = get_ticker_metadata(conn)

        # Ensure ProPicks tables are populated if empty and fundamentals exist
        has_propicks = any(
            get_latest_propicks_picks(conn, sid) for sid in PROPICKS_STRATEGIES
        )
        if not has_propicks and counts.get("fundamentals", 0) > 0:
            run_propicks_pipeline(conn, config, persist=True, save_signals_log=False)

        propicks_data: dict[str, dict[str, Any]] = {}
        ai_by_strategy_sym: dict[tuple[str, str], dict[str, Any]] = {}
        ai_by_sym: dict[str, dict[str, Any]] = {}

        for sid, smeta in PROPICKS_STRATEGIES.items():
            picks = get_latest_propicks_picks(conn, sid)
            hist = get_latest_propicks_history(conn, sid) or {
                "metrics": {"strategy": {}, "benchmark_spy": {}, "comparison": {}},
                "equity_curve": [],
                "closed_positions": [],
            }
            propicks_data[sid] = {
                "meta": smeta,
                "picks": picks,
                "history": hist,
            }
            for p in picks:
                sym = p["symbol"]
                exp = get_latest_explanation_for_symbol(conn, sym, preferred_horizon=sid)
                if exp:
                    ai_by_strategy_sym[(sid, sym)] = exp
                    ai_by_sym.setdefault(sym, exp)

        for sym in val_by_sym:
            if sym not in ai_by_sym:
                exp = get_latest_explanation_for_symbol(conn, sym)
                if exp:
                    ai_by_sym[sym] = exp

        funds_13f: dict[str, list[dict[str, Any]]] = {
            fid: get_latest_holdings_13f(conn, fid) for fid in TRACKED_13F_FUNDS
        }

    return {
        "config": config,
        "db_path": str(db_path),
        "counts": counts,
        "macro": macro,
        "valuations": valuations,
        "val_by_sym": val_by_sym,
        "metadata": metadata,
        "propicks": propicks_data,
        "ai_by_strategy_sym": ai_by_strategy_sym,
        "ai_by_sym": ai_by_sym,
        "funds_13f": funds_13f,
    }


def _format_status_badge(status: str) -> str:
    if status == "NUEVA ENTRADA":
        return "🟢 NUEVA ENTRADA"
    if status == "SE MANTIENE":
        return "🔵 SE MANTIENE"
    if status == "SALIDA":
        return "🔴 SALIDA"
    return status


def _format_fv_cell(fv: float | None, upside: float | None) -> str:
    if fv is None or upside is None:
        return "N/A"
    sign_icon = "🟢" if upside > 5.0 else ("🔴" if upside < -10.0 else "⚪")
    return f"${fv:,.2f} ({sign_icon} {upside:+.1f}%)"


def _format_health_cell(score: float | None, label: str | None) -> str:
    if score is None:
        return "N/A"
    return f"{score:.2f} / 5 ({label or ''})"


def _jump_to_analyzer(symbol: str) -> None:
    st.session_state["selected_ticker"] = symbol
    st.session_state["nav_view"] = "Analizador de Acción"
    st.rerun()


# ==============================================================================
# VIEW 1: PROPICKS IA (VISTA PRINCIPAL)
# ==============================================================================
def render_propicks_view(data: dict[str, Any]) -> None:
    st.title("ProPicks IA — Estrategias Mensuales")
    st.caption("Selecciones cuantitativas auditadas mensualmente contra el S&P 500, sin columnas técnicas innecesarias.")

    if "selected_strategy" not in st.session_state:
        st.session_state["selected_strategy"] = "buffett_quality"

    strat_ids = list(PROPICKS_STRATEGIES.keys())
    icons = {"sp500_beater": "🏆", "strong_upside": "💎", "buffett_quality": "🏛️"}

    # 1. Strategy Selector Cards
    card_cols = st.columns(3)
    for col, sid in zip(card_cols, strat_ids):
        sdata = data["propicks"][sid]
        smeta = sdata["meta"]
        sm = sdata["history"]["metrics"].get("strategy", {})
        cm = sdata["history"]["metrics"].get("comparison", {})
        active_cnt = sum(1 for p in sdata["picks"] if p["status"] != "SALIDA")
        is_active = st.session_state["selected_strategy"] == sid
        css_cls = "fj-card-active" if is_active else "fj-card"

        tot_ret = sm.get("total_return_pct", 0.0)
        alpha = cm.get("alpha_cagr_pct", 0.0)
        ret_cls = "fj-green" if tot_ret >= 0 else "fj-red"

        with col:
            st.markdown(
                f"""
                <div class="{css_cls}">
                    <div class="fj-title">{icons.get(sid, '📈')} {smeta['name']}</div>
                    <div class="fj-sub">{smeta['subtitle']}</div>
                    <div class="fj-big-num {ret_cls}">{tot_ret:+.1f}%</div>
                    <div class="fj-sub">Alpha anual vs SPY: <b>{alpha:+.2f}%</b> · {active_cnt} activas</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            btn_label = "✓ Estrategia Activa" if is_active else f"Ver {smeta['name']}"
            if st.button(btn_label, key=f"btn_strat_{sid}", use_container_width=True, disabled=is_active):
                st.session_state["selected_strategy"] = sid
                st.rerun()

    sel_id = st.session_state["selected_strategy"]
    sel_bundle = data["propicks"][sel_id]
    sel_meta = sel_bundle["meta"]
    hist = sel_bundle["history"]
    eq_curve = hist.get("equity_curve", [])
    metrics = hist.get("metrics", {})
    macro = data["macro"]

    st.markdown("---")

    # 2. Top Panel: Backtest vs. SPY Chart (Left) + Return Summary & Macro Semaphore (Right)
    left_col, right_col = st.columns([2.1, 1.0])

    with left_col:
        hdr_c1, hdr_c2 = st.columns([3, 1])
        hdr_c1.subheader(f"Backtest Acumulado: {sel_meta['name']} vs. S&P 500")
        win_choice = hdr_c2.selectbox("Periodo", ["1A", "3A", "Máx."], index=2, label_visibility="collapsed")

        if eq_curve:
            eq_df = pd.DataFrame(eq_curve)
            if win_choice == "1A" and len(eq_df) > 13:
                eq_df = eq_df.iloc[-13:].copy()
            elif win_choice == "3A" and len(eq_df) > 37:
                eq_df = eq_df.iloc[-37:].copy()

            # Rebase selected window to 0% at start of window
            base_s = float(eq_df["strategy_equity"].iloc[0]) or 1.0
            base_b = float(eq_df["spy_equity"].iloc[0]) or 1.0
            eq_df["strat_pct"] = ((eq_df["strategy_equity"] / base_s) - 1.0) * 100.0
            eq_df["spy_pct"] = ((eq_df["spy_equity"] / base_b) - 1.0) * 100.0

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=eq_df["date"],
                    y=eq_df["strat_pct"],
                    mode="lines",
                    name=sel_meta["name"],
                    line=dict(color="#10b981", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(16, 185, 129, 0.10)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=eq_df["date"],
                    y=eq_df["spy_pct"],
                    mode="lines",
                    name="S&P 500 (SPY)",
                    line=dict(color="#9ca3af", width=2, dash="dash"),
                )
            )
            fig.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=340,
                hovermode="x unified",
                yaxis_title="Retorno Acumulado (%)",
                xaxis_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Ejecuta `python3 -m src.models.propicks` para poblar la curva histórica.")

    with right_col:
        regime = macro.get("regime", "NEUTRAL")
        reg_icons = {"RISK_ON": "🟢 RISK-ON (Alcista)", "NEUTRAL": "🟡 NEUTRAL (Cautela)", "RISK_OFF": "🔴 RISK-OFF (Defensivo)"}
        reg_cls = "fj-green" if regime == "RISK_ON" else ("fj-red" if regime == "RISK_OFF" else "fj-amber")

        st.markdown(
            f"""
            <div class="fj-card">
                <div class="fj-sub">Semáforo Macro ({macro.get('as_of_date', '')})</div>
                <div class="fj-title {reg_cls}" style="font-size:1.2rem;">{reg_icons.get(regime, regime)}</div>
                <div class="fj-sub" style="margin-top:6px;">
                    SPY: <b>${macro.get('spy_price', 0):,.2f}</b> (SMA200: ${macro.get('spy_sma200', 0):,.2f})<br>
                    VIX: <b>{macro.get('vix_level', 0):.2f}</b> · Curva 10Y-2Y: <b>{macro.get('t10y2y', 0):+.2f}%</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        sm = metrics.get("strategy", {})
        bm = metrics.get("benchmark_spy", {})
        cm = metrics.get("comparison", {})
        m1, m2 = st.columns(2)
        m1.metric("Retorno Total", f"{sm.get('total_return_pct', 0):+.1f}%", f"SPY: {bm.get('total_return_pct', 0):+.1f}%")
        m2.metric("CAGR Anual", f"{sm.get('cagr_pct', 0):+.1f}%", f"Alpha: {cm.get('alpha_cagr_pct', 0):+.2f}%")
        m3, m4 = st.columns(2)
        m3.metric("Ratio de Sharpe", f"{sm.get('sharpe_ratio', 0):.2f}", f"SPY: {bm.get('sharpe_ratio', 0):.2f}")
        m4.metric("Max Drawdown", f"{sm.get('max_drawdown_pct', 0):.1f}%", f"SPY: {bm.get('max_drawdown_pct', 0):.1f}%")

    # 3. Clean 6-Column Monthly Picks Table
    st.subheader(f"Selección Mensual — {sel_meta['name']}")
    st.caption(sel_meta["description"])

    picks = sel_bundle["picks"]
    val_by_sym = data["val_by_sym"]
    ai_strat = data["ai_by_strategy_sym"]
    ai_any = data["ai_by_sym"]

    if picks:
        clean_rows: list[dict[str, str]] = []
        pick_symbols: list[str] = []
        for p in picks:
            sym = p["symbol"]
            pick_symbols.append(sym)
            v = val_by_sym.get(sym, {})
            price = v.get("current_price") or p.get("current_price") or 0.0
            fv = v.get("fair_value") if v.get("fair_value") is not None else p.get("fair_value")
            fv_up = (
                v.get("fair_value_upside_pct")
                if v.get("fair_value_upside_pct") is not None
                else p.get("fair_value_upside_pct")
            )
            hlth_s = v.get("health_score") if v.get("health_score") is not None else p.get("health_score")
            hlth_l = v.get("health_label") or p.get("health_label")

            ai_rec = ai_strat.get((sel_id, sym)) or ai_any.get(sym)
            why_text = ai_rec["resumen_tesis"] if ai_rec else (p.get("rationale") or "")

            clean_rows.append(
                {
                    "Ticker": sym,
                    "Estado del Mes": _format_status_badge(p["status"]),
                    "Precio": f"${price:,.2f}",
                    "Valor Justo (% Potencial)": _format_fv_cell(fv, fv_up),
                    "Salud (1-5)": _format_health_cell(hlth_s, hlth_l),
                    "Por qué fue seleccionada (Gemini)": why_text,
                }
            )

        st.dataframe(pd.DataFrame(clean_rows), use_container_width=True, hide_index=True)

        jc1, jc2 = st.columns([2, 1])
        chosen_sym = jc1.selectbox(
            "Inspeccionar acción en detalle:",
            pick_symbols,
            key=f"jump_sel_{sel_id}",
            label_visibility="collapsed",
        )
        if jc2.button(f"🔍 Abrir ficha de {chosen_sym}", use_container_width=True):
            _jump_to_analyzer(chosen_sym)
    else:
        st.info("Ninguna empresa cumple simultáneamente todos los filtros estrictos de esta estrategia en el corte actual.")

    # 4. Closed Past Selections ("Selecciones Anteriores Cerradas")
    st.markdown("---")
    st.subheader("Selecciones Anteriores Cerradas")
    closed = hist.get("closed_positions", [])
    if closed:
        tab_win, tab_all = st.tabs(["🏆 Acciones Ganadoras Anteriores", "📋 Historial Completo Cerrado (Auditoría)"])
        winners = sorted([c for c in closed if c.get("return_pct", 0) > 0], key=lambda x: x["return_pct"], reverse=True)

        for tab_obj, subset in ((tab_win, winners), (tab_all, closed)):
            with tab_obj:
                if subset:
                    closed_df = pd.DataFrame(
                        [
                            {
                                "Ticker": c["symbol"],
                                "Fecha Entrada": c["entry_date"],
                                "Fecha Salida": c["exit_date"],
                                "Meses": c["months_held"],
                                "P. Entrada (Ajust.)": f"${c['entry_price']:,.2f}",
                                "P. Salida (Ajust.)": f"${c['exit_price']:,.2f}",
                                "Retorno Real": f"{c['return_pct']:+.1f}%",
                            }
                            for c in subset
                        ]
                    )
                    st.dataframe(closed_df, use_container_width=True, hide_index=True)
                else:
                    st.caption("No hay posiciones cerradas en esta categoría.")
    else:
        st.caption("Aún no hay rotaciones históricas cerradas para esta estrategia.")


# ==============================================================================
# VIEW 2: ANALIZADOR DE ACCIÓN (FICHA INDIVIDUAL)
# ==============================================================================
def render_stock_analyzer_view(data: dict[str, Any]) -> None:
    st.title("Analizador de Acción — Ficha Individual")

    val_by_sym = data["val_by_sym"]
    metadata = data["metadata"]
    available_syms = sorted(val_by_sym.keys())

    if not available_syms:
        st.warning("No hay valoraciones cargadas en SQLite. Ejecuta `python3 -m src.models.propicks --refresh-universe-valuations`.")
        return

    default_sym = st.session_state.get("selected_ticker", available_syms[0])
    if default_sym not in available_syms:
        default_sym = available_syms[0]

    sc1, sc2 = st.columns([2, 3])
    selected_sym = sc1.selectbox(
        "Buscar o seleccionar Ticker",
        available_syms,
        index=available_syms.index(default_sym),
        format_func=lambda s: f"{s} — {(metadata.get(s) or {}).get('name') or 'Acción EE. UU.'}",
    )
    st.session_state["selected_ticker"] = selected_sym

    v = val_by_sym[selected_sym]
    meta = metadata.get(selected_sym) or {}
    price = float(v.get("current_price") or 0.0)

    with sc2:
        st.markdown(
            f"""
            <div class="fj-card" style="padding:12px 18px;">
                <span style="font-size:1.35rem;font-weight:800;">{selected_sym}</span>
                <span style="color:#9ca3af;margin-left:8px;">{meta.get('name') or ''} · {meta.get('sector') or 'S&P 500'}</span><br>
                <span style="font-size:1.5rem;font-weight:800;color:#f9fafb;">${price:,.2f}</span>
                <span style="color:#9ca3af;margin-left:14px;">
                    P/E: <b>{f"{v['pe_ratio']:.1f}x" if v.get('pe_ratio') else 'N/A'}</b> ·
                    EV/EBITDA: <b>{f"{v['ev_to_ebitda']:.1f}x" if v.get('ev_to_ebitda') else 'N/A'}</b> ·
                    ROIC: <b>{v.get('roic_pct', 0):.1f}%</b> ·
                    Crec. Ventas (10-K): <b>{v.get('rev_cagr_pct', 0):+.1f}%</b>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3 Top Decision Cards
    card1, card2, card3 = st.columns(3)

    # --- CARD 1: FAIR VALUE WITH 4 INTERACTIVE MODEL CHECKBOXES ---
    with card1:
        st.subheader("1. Valor Justo (Fair Value)")
        model_labels = [
            ("fv_dcf", "DCF Simplificado (5 Años)"),
            ("fv_pe", "Múltiplo P/E Objetivo"),
            ("fv_ev_ebitda", "EV/EBITDA Relativo"),
            ("fv_graham_fcf", "Graham / Múltiplo FCF"),
        ]
        enabled_keys: list[str] = []
        for mkey, mlabel in model_labels:
            mval = v.get(mkey)
            val_txt = f"${mval:,.2f}" if mval is not None else "N/A"
            checked = st.checkbox(
                f"{mlabel}: **{val_txt}**",
                value=(mval is not None),
                key=f"chk_{selected_sym}_{mkey}",
                disabled=(mval is None),
            )
            if checked and mval is not None:
                enabled_keys.append(mkey)

        dyn_fv, dyn_upside = recalculate_fair_value(v, price, enabled_models=enabled_keys)
        if dyn_fv is not None and dyn_upside is not None:
            up_cls = "fj-green" if dyn_upside > 5.0 else ("fj-red" if dyn_upside < -10.0 else "fj-amber")
            tag_txt = (
                "Infravalorada"
                if dyn_upside > 10.0
                else ("Sobrevalorada" if dyn_upside < -10.0 else "Cerca de Precio Justo")
            )
            st.markdown(
                f"""
                <div class="fj-card" style="margin-top:8px;">
                    <div class="fj-sub">Valor Justo ({len(enabled_keys)} modelos activos)</div>
                    <div class="fj-big-num {up_cls}">${dyn_fv:,.2f}</div>
                    <div style="font-weight:700;" class="{up_cls}">{dyn_upside:+.1f}% ({tag_txt})</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("Activa al menos un modelo válido para calcular el Valor Justo.")

    # --- CARD 2: ANALYST PRICE TARGETS VISUAL BAR ---
    with card2:
        st.subheader("2. Pronóstico Analistas (12M)")
        t_low = v.get("analyst_target_low")
        t_mean = v.get("analyst_target_mean")
        t_high = v.get("analyst_target_high")
        a_cnt = v.get("analyst_count")
        a_up = v.get("analyst_upside_pct")

        if t_mean is not None and t_low is not None and t_high is not None:
            a_cls = "fj-green" if (a_up or 0) > 5.0 else ("fj-red" if (a_up or 0) < -5.0 else "fj-amber")
            cnt_txt = f"{a_cnt} analistas" if a_cnt else "Consenso Wall Street"
            st.markdown(
                f"""
                <div class="fj-card">
                    <div class="fj-sub">Objetivo Promedio ({cnt_txt})</div>
                    <div class="fj-big-num {a_cls}">${t_mean:,.2f}</div>
                    <div style="font-weight:700;" class="{a_cls}">Potencial: {a_up:+.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig_bar = go.Figure()
            # Range bar from low to high
            fig_bar.add_trace(
                go.Scatter(
                    x=[t_low, t_high],
                    y=["Rango", "Rango"],
                    mode="lines+markers+text",
                    line=dict(color="#374151", width=12),
                    marker=dict(size=12, color=["#ef4444", "#10b981"]),
                    text=[f"Mín ${t_low:,.0f}", f"Máx ${t_high:,.0f}"],
                    textposition=["bottom center", "bottom center"],
                    name="Rango Mín-Máx",
                    showlegend=False,
                )
            )
            # Mean target marker
            fig_bar.add_trace(
                go.Scatter(
                    x=[t_mean],
                    y=["Rango"],
                    mode="markers+text",
                    marker=dict(size=16, color="#10b981", symbol="diamond"),
                    text=[f"Obj ${t_mean:,.0f}"],
                    textposition="top center",
                    name="Objetivo Promedio",
                )
            )
            # Current price marker
            fig_bar.add_trace(
                go.Scatter(
                    x=[price],
                    y=["Rango"],
                    mode="markers+text",
                    marker=dict(size=15, color="#3b82f6", symbol="circle", line=dict(width=2, color="#ffffff")),
                    text=[f"Actual ${price:,.0f}"],
                    textposition="bottom center",
                    name="Precio Actual",
                )
            )
            pad = max((t_high - t_low) * 0.18, price * 0.08)
            fig_bar.update_layout(
                height=165,
                margin=dict(l=15, r=15, t=28, b=28),
                xaxis=dict(
                    range=[min(t_low, price) - pad, max(t_high, price) + pad],
                    showgrid=False,
                    zeroline=False,
                ),
                yaxis=dict(showticklabels=False, showgrid=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("Sin cobertura de precios objetivo de analistas registrada en caché.")

    # --- CARD 3: FINANCIAL HEALTH 1-5 & 4 PILLARS ---
    with card3:
        st.subheader("3. Salud Financiera (1 - 5)")
        h_score = float(v.get("health_score") or 0.0)
        h_label = v.get("health_label") or "N/A"
        h_cls = (
            "fj-green"
            if h_score >= 4.0
            else ("fj-blue" if h_score >= 3.0 else ("fj-amber" if h_score >= 2.0 else "fj-red"))
        )
        st.markdown(
            f"""
            <div class="fj-card">
                <div class="fj-sub">Puntuación Global (Reportes Anuales 10-K)</div>
                <div class="fj-big-num {h_cls}">{h_score:.2f} / 5.0</div>
                <div style="font-weight:700;" class="{h_cls}">Etiqueta: {h_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pillars = [
            ("Rentabilidad / ROIC", float(v.get("pillar_profitability") or 1.0)),
            ("Crecimiento Anual", float(v.get("pillar_growth") or 1.0)),
            ("Flujo de Caja Libre", float(v.get("pillar_fcf") or 1.0)),
            ("Solvencia y Deuda", float(v.get("pillar_solvency") or 1.0)),
        ]
        for plabel, pval in pillars:
            st.caption(f"{plabel}: **{pval:.1f} / 5.0**")
            st.progress(min(max(pval / 5.0, 0.0), 1.0))

    # --- BELOW: GEMINI QUALITATIVE THESIS, CATALYSTS & RED FLAGS ---
    st.markdown("---")
    st.subheader(f"Análisis Cualitativo IA (Gemini) — {selected_sym}")

    ai_rec = data["ai_by_sym"].get(selected_sym)
    if ai_rec:
        conv = ai_rec.get("nivel_conviccion_cualitativa", "MEDIO")
        conv_badge = {"ALTO": "🟢 ALTA CONVICCIÓN", "MEDIO": "🟡 CONVICCIÓN MEDIA", "PRECAUCION": "🔴 PRECAUCIÓN"}.get(conv, conv)
        st.markdown(
            f"""
            <div class="fj-card">
                <div class="fj-sub">Tesis Principal · <b>{conv_badge}</b> (Fecha caché: {ai_rec.get('as_of_date', '')})</div>
                <div style="font-size:1.05rem;margin-top:4px;">{ai_rec['resumen_tesis']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cat_col, flag_col = st.columns(2)
        with cat_col:
            st.markdown("#### 🚀 Catalizadores")
            for cat in ai_rec.get("catalizadores", []):
                st.markdown(f"- {cat}")
        with flag_col:
            st.markdown("#### ⚠️ Banderas Rojas y Riesgos")
            for flag in ai_rec.get("banderas_rojas", []):
                st.markdown(f"- {flag}")
    else:
        st.info(f"Aún no hay análisis cualitativo de Gemini en caché para **{selected_sym}**.")
        if st.button(f"✨ Generar análisis Gemini para {selected_sym}"):
            with st.spinner(f"Consultando Gemini para {selected_sym}..."):
                with get_connection(data["db_path"]) as conn:
                    pick_payload = [{**v, "score": h_score * 20.0}]
                    explain_top_picks(
                        conn,
                        pick_payload,
                        horizon="stock_profile",
                        as_of_date=date.today().isoformat(),
                        include_sec_excerpts=False,
                    )
                st.cache_data.clear()
                st.rerun()


# ==============================================================================
# VIEW 3: SCREENER INTELIGENTE
# ==============================================================================
def render_screener_view(data: dict[str, Any]) -> None:
    st.title("Screener Inteligente")
    st.caption("Filtra el universo valorado combinando descuento a Valor Justo, Salud Financiera (1-5) y múltiplo P/E.")

    valuations = data["valuations"]
    metadata = data["metadata"]
    if not valuations:
        st.warning("No hay acciones valoradas en SQLite todavía.")
        return

    # Preset filter state defaults
    if "scr_upside" not in st.session_state:
        st.session_state["scr_upside"] = -50.0
    if "scr_health" not in st.session_state:
        st.session_state["scr_health"] = 3.0
    if "scr_pe" not in st.session_state:
        st.session_state["scr_pe"] = 60.0

    p1, p2, p3, p4 = st.columns(4)
    if p1.button("💎 Strong Upside", use_container_width=True):
        st.session_state["scr_upside"] = 10.0
        st.session_state["scr_health"] = 3.5
        st.session_state["scr_pe"] = 60.0
        st.rerun()
    if p2.button("🏆 Alta Calidad", use_container_width=True):
        st.session_state["scr_upside"] = -40.0
        st.session_state["scr_health"] = 4.0
        st.session_state["scr_pe"] = 60.0
        st.rerun()
    if p3.button("💰 Baratas y Sanas", use_container_width=True):
        st.session_state["scr_upside"] = 0.0
        st.session_state["scr_health"] = 3.2
        st.session_state["scr_pe"] = 25.0
        st.rerun()
    if p4.button("🔄 Mostrar Todas", use_container_width=True):
        st.session_state["scr_upside"] = -80.0
        st.session_state["scr_health"] = 1.0
        st.session_state["scr_pe"] = 100.0
        st.rerun()

    sl1, sl2, sl3 = st.columns(3)
    min_upside = sl1.slider(
        "Potencial Valor Justo mínimo (%)",
        min_value=-80.0,
        max_value=80.0,
        step=2.5,
        key="scr_upside",
    )
    min_health = sl2.slider(
        "Salud Financiera mínima (1 - 5)",
        min_value=1.0,
        max_value=5.0,
        step=0.1,
        key="scr_health",
    )
    max_pe = sl3.slider(
        "P/E máximo",
        min_value=5.0,
        max_value=100.0,
        step=1.0,
        key="scr_pe",
    )

    filtered: list[dict[str, Any]] = []
    for v in valuations:
        fv_up = v.get("fair_value_upside_pct")
        hlth = v.get("health_score")
        pe = v.get("pe_ratio")

        if fv_up is None or fv_up < min_upside:
            continue
        if hlth is None or hlth < min_health:
            continue
        if max_pe < 100.0 and (pe is None or pe > max_pe):
            continue

        sym = v["symbol"]
        meta = metadata.get(sym) or {}
        an_up = v.get("analyst_upside_pct")
        filtered.append(
            {
                "Ticker": sym,
                "Empresa": meta.get("name") or sym,
                "Sector": meta.get("sector") or "N/A",
                "Precio": f"${v['current_price']:,.2f}",
                "Valor Justo (% Potencial)": _format_fv_cell(v.get("fair_value"), fv_up),
                "Consenso Analistas": f"{an_up:+.1f}%" if an_up is not None else "N/A",
                "Salud (1-5)": _format_health_cell(hlth, v.get("health_label")),
                "P/E": round(pe, 1) if pe is not None else None,
                "ROIC %": round(v.get("roic_pct") or 0.0, 1),
                "_sort_upside": fv_up,
            }
        )

    filtered.sort(key=lambda r: r["_sort_upside"], reverse=True)
    st.markdown(f"**Resultados encontrados:** `{len(filtered)}` de `{len(valuations)}` acciones valoradas")

    if filtered:
        df_scr = pd.DataFrame(filtered).drop(columns=["_sort_upside"])
        st.dataframe(df_scr, use_container_width=True, hide_index=True)

        sc_a, sc_b = st.columns([2, 1])
        sym_jump = sc_a.selectbox(
            "Seleccionar acción del Screener:",
            [r["Ticker"] for r in filtered],
            key="scr_jump_sym",
            label_visibility="collapsed",
        )
        if sc_b.button(f"🔍 Abrir ficha de {sym_jump}", key="btn_scr_jump", use_container_width=True):
            _jump_to_analyzer(sym_jump)
    else:
        st.info("Ninguna acción cumple los filtros actuales. Prueba relajar el slider de Potencial o P/E.")


# ==============================================================================
# VIEW 4: IDEAS (PORTAFOLIOS 13F)
# ==============================================================================
def render_ideas_13f_view(data: dict[str, Any]) -> None:
    st.title("Ideas — Portafolios Institucionales (SEC Form 13F)")
    st.caption(
        "Principales posiciones declaradas ante la SEC (Form 13F-HR) cruzadas con nuestro "
        "Valor Justo intrínseco y Salud Financiera."
    )

    funds_13f = data["funds_13f"]
    val_by_sym = data["val_by_sym"]
    any_loaded = any(bool(rows) for rows in funds_13f.values())

    top_bar_l, top_bar_r = st.columns([3, 1])
    fund_ids = list(TRACKED_13F_FUNDS.keys())
    selected_fund_id = top_bar_l.radio(
        "Selecciona Fondo Institucional",
        fund_ids,
        format_func=lambda fid: TRACKED_13F_FUNDS[fid]["name"],
        horizontal=True,
    )
    if top_bar_r.button("📥 Actualizar 13F desde SEC", use_container_width=True):
        with st.spinner("Descargando últimos reportes Form 13F-HR desde SEC EDGAR y valorando posiciones..."):
            with get_connection(data["db_path"]) as conn:
                ingest_13f_portfolios(
                    conn,
                    data["config"],
                    top_n=15,
                    force_refresh=True,
                    value_missing_holdings=True,
                )
            st.cache_data.clear()
            st.rerun()

    if not any_loaded:
        st.info(
            "Aún no se han descargado los portafolios 13F en SQLite. "
            "Haz clic en **📥 Actualizar 13F desde SEC** arriba o ejecuta en consola:\n\n"
            "`sudo docker compose run --rm app python3 -m src.ingestion.holdings_13f`"
        )
        return

    rows = funds_13f.get(selected_fund_id, [])
    fmeta = TRACKED_13F_FUNDS[selected_fund_id]
    if not rows:
        st.warning(f"No hay datos 13F guardados para {fmeta['name']}.")
        return

    filing_date = rows[0]["filing_date"]
    period_end = rows[0]["period_end"]
    top_weight_sum = sum(float(r["weight_pct"]) for r in rows)

    k1, k2, k3 = st.columns(3)
    k1.metric("Gestor / Fondo", fmeta["manager"])
    k2.metric("Periodo Reportado (13F-HR)", period_end, f"Publicado SEC: {filing_date}")
    k3.metric(f"Concentración Top {len(rows)}", f"{top_weight_sum:.1f}% del portafolio")

    table_13f: list[dict[str, Any]] = []
    jumpable_syms: list[str] = []
    for r in rows:
        sym = r.get("symbol")
        v = val_by_sym.get(sym) if sym else None
        if sym and v:
            jumpable_syms.append(sym)
        val_musd = float(r["value_usd"]) / 1_000_000.0
        table_13f.append(
            {
                "#": r["rank"],
                "Ticker": sym or "—",
                "Empresa (13F SEC)": r["issuer_name"],
                "Peso (%)": round(float(r["weight_pct"]), 2),
                "Valor Declarado ($M)": f"${val_musd:,.1f}M",
                "Precio Actual": f"${v['current_price']:,.2f}" if v and v.get("current_price") else "N/A",
                "Nuestro Valor Justo (% Pot.)": _format_fv_cell(
                    v.get("fair_value") if v else None,
                    v.get("fair_value_upside_pct") if v else None,
                ),
                "Nuestra Salud (1-5)": _format_health_cell(
                    v.get("health_score") if v else None,
                    v.get("health_label") if v else None,
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(table_13f),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Peso (%)": st.column_config.ProgressColumn(
                "Peso en Portafolio (%)",
                format="%.2f%%",
                min_value=0.0,
                max_value=max(float(rows[0]["weight_pct"]) * 1.1, 10.0),
            )
        },
    )

    if jumpable_syms:
        ic1, ic2 = st.columns([2, 1])
        idea_sym = ic1.selectbox(
            "Inspeccionar posición en Analizador de Acción:",
            jumpable_syms,
            key=f"jump_13f_{selected_fund_id}",
            label_visibility="collapsed",
        )
        if ic2.button(f"🔍 Abrir ficha de {idea_sym}", key=f"btn_13f_{selected_fund_id}", use_container_width=True):
            _jump_to_analyzer(idea_sym)


# ==============================================================================
# MAIN NAVIGATION
# ==============================================================================
def main() -> None:
    if "nav_view" not in st.session_state:
        st.session_state["nav_view"] = "ProPicks IA"

    st.sidebar.title("📈 Financial Juice")
    st.sidebar.caption("Decisiones Cuantitativas + Valor Justo")

    selected_nav = st.sidebar.radio(
        "Navegación Principal",
        NAV_OPTIONS,
        index=NAV_OPTIONS.index(st.session_state["nav_view"]),
    )
    if selected_nav != st.session_state["nav_view"]:
        st.session_state["nav_view"] = selected_nav
        st.rerun()

    data = load_cached_app_data()
    counts = data["counts"]

    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Actualizar caché local", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.caption(
        f"Base SQLite: **{counts.get('valuations', 0)}** acciones valoradas · "
        f"**{counts.get('daily_prices', 0):,}** precios · "
        f"**{counts.get('fundamentals', 0)}** reportes SEC"
    )

    view = st.session_state["nav_view"]
    if view == "ProPicks IA":
        render_propicks_view(data)
    elif view == "Analizador de Acción":
        render_stock_analyzer_view(data)
    elif view == "Screener Inteligente":
        render_screener_view(data)
    else:
        render_ideas_13f_view(data)


if __name__ == "__main__":
    main()
