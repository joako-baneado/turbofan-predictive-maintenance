"""Vista 3: Priorización Top 10 Turbinas Críticas y Contexto Histórico Real C-MAPSS.

Consume el estado propagado de la flota desde Vista 1 y el modelo activo, ordena las 10
turbinas con mayor probabilidad de falla a 30 ciclos y contrasta contra la durabilidad
histórica real de train_FD001.txt.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from app.components.cards import (
        render_active_scenario_banner,
        render_header,
        render_metric_card,
    )
    from app.services.inference_service import (
        DEFAULT_SCENARIO_PARAMS,
        compute_scenario_wear_factor,
        get_model_display_name,
        load_artifacts,
        load_fd001_data,
    )
    from app.views.vista2_flota import _evaluate_propagated_fleet
    from src.config import RISK_ALERT_THRESHOLD, RISK_CRITICAL_THRESHOLD
except (ModuleNotFoundError, ImportError):
    from components.cards import (
        render_active_scenario_banner,
        render_header,
        render_metric_card,
    )
    from services.inference_service import (
        DEFAULT_SCENARIO_PARAMS,
        compute_scenario_wear_factor,
        get_model_display_name,
        load_artifacts,
        load_fd001_data,
    )
    from views.vista2_flota import _evaluate_propagated_fleet
    from src.config import RISK_ALERT_THRESHOLD, RISK_CRITICAL_THRESHOLD


def render_vista_priorizacion():
    """Render Vista 3 Top 10 risk ranking and real historical context view."""
    render_header(
        title="Vista 3: Priorización Top 10 y Contexto Histórico NASA",
        subtitle="Ranking dinámico de las 10 turbinas con mayor probabilidad de falla a 30 ciclos bajo el escenario activo y contraste histórico real FD001.",
    )

    artifacts = load_artifacts()
    fd001_data = load_fd001_data()
    active_model = st.session_state.get(
        "active_model", artifacts["available_models"][0]
    )
    scenario_params = st.session_state.get(
        "scenario_params", dict(DEFAULT_SCENARIO_PARAMS)
    )
    wear_factor = compute_scenario_wear_factor(scenario_params)
    render_active_scenario_banner(
        scenario_params, get_model_display_name(active_model), wear_factor
    )

    fleet_rows = _evaluate_propagated_fleet(
        artifacts, fd001_data, active_model, scenario_params
    )

    # Exclude grounded engines from critical ranking (or fall back if all grounded)
    active_engines = [r for r in fleet_rows if not r["is_grounded"]]
    if not active_engines:
        active_engines = fleet_rows

    top_10 = sorted(
        active_engines, key=lambda x: x["prob_falla_30"], reverse=True
    )[:10]

    hist_lifespans = fd001_data["train_lifespans"]
    mean_life = float(np.mean(hist_lifespans))
    fleet_total_projected = [
        r["current_cycle"] + r["rul_pred"] for r in active_engines
    ]
    avg_top10_risk = (
        float(np.mean([r["prob_falla_30"] for r in top_10])) * 100.0
        if top_10
        else 0.0
    )
    avg_fleet_life = float(np.mean(fleet_total_projected)) if fleet_total_projected else 0.0

    k1, k2, k3 = st.columns(3)
    with k1:
        top1 = top_10[0]
        top1_status = (
            "critico"
            if top1["prob_falla_30"] >= RISK_CRITICAL_THRESHOLD
            else "alerta"
            if top1["prob_falla_30"] >= RISK_ALERT_THRESHOLD
            else "normal"
        )
        render_metric_card(
            label="Turbina Más Crítica",
            value=top1["engine_id"],
            delta=f"Riesgo a 30 ciclos: {top1['prob_falla_30']:.1%}",
            status=top1_status,
        )
    with k2:
        avg_status = (
            "critico"
            if avg_top10_risk >= RISK_CRITICAL_THRESHOLD * 100.0
            else "alerta"
            if avg_top10_risk >= RISK_ALERT_THRESHOLD * 100.0
            else "normal"
        )
        render_metric_card(
            label="Riesgo Promedio (Top 10)",
            value=f"{avg_top10_risk:.1f}%",
            delta="Probabilidad media de falla en 30 vuelos",
            status=avg_status,
        )
    with k3:
        render_metric_card(
            label="Vida Media Histórica (NASA)",
            value=f"{mean_life:.0f} ciclos",
            delta=f"Flota activa proyectada: {avg_fleet_life:.0f} ciclos",
            status="normal",
        )

    df_top10 = pd.DataFrame(
        [
            {
                "Turbina": r["engine_id"],
                "Vida Útil Estimada (ciclos)": r["rul_pred"],
                "Salud (%)": r["health_pct"],
                "Probabilidad Falla 30c (%)": round(r["prob_falla_30"] * 100.0, 1),
                "Ciclo Actual": r["current_cycle"],
            }
            for r in top_10
        ]
    )

    col_rank, col_hist = st.columns([1.15, 1])

    with col_rank:
        st.markdown("### 🚨 Top 10 Turbinas con Mayor Riesgo de Falla (30 Ciclos)")
        bar_colors = [
            "#E63946"
            if p >= RISK_CRITICAL_THRESHOLD * 100.0
            else "#F4A261"
            if p >= RISK_ALERT_THRESHOLD * 100.0
            else "#2A9D8F"
            for p in df_top10["Probabilidad Falla 30c (%)"]
        ]

        fig_top10 = go.Figure(
            go.Bar(
                x=df_top10["Probabilidad Falla 30c (%)"],
                y=df_top10["Turbina"],
                orientation="h",
                marker_color=bar_colors,
                text=[
                    f"{p:.1f}% (Vida útil: {rul} ciclos)"
                    for p, rul in zip(
                        df_top10["Probabilidad Falla 30c (%)"],
                        df_top10["Vida Útil Estimada (ciclos)"],
                    )
                ],
                textposition="auto",
            )
        )
        fig_top10.update_layout(
            xaxis_title="Probabilidad de Falla en los Próximos 30 Ciclos (%)",
            xaxis_range=[0, 110],
            yaxis=dict(autorange="reversed"),
            height=440,
            margin=dict(l=20, r=20, t=20, b=30),
        )
        st.plotly_chart(fig_top10, use_container_width=True)

    with col_hist:
        st.markdown("### 📚 Contexto Histórico Real de Durabilidad (NASA FD001)")
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Histogram(
                x=hist_lifespans,
                nbinsx=20,
                name="Flota Histórica FD001 (100 motores)",
                marker_color="#457B9D",
                opacity=0.65,
            )
        )
        fig_hist.add_trace(
            go.Histogram(
                x=fleet_total_projected,
                nbinsx=12,
                name="Vida Total Proyectada (Flota Activa)",
                marker_color="#E63946",
                opacity=0.75,
            )
        )
        fig_hist.add_vline(
            x=mean_life,
            line_dash="dash",
            line_color="#1D3557",
            annotation_text=f"Media Histórica: {mean_life:.0f} ciclos",
        )
        fig_hist.update_layout(
            barmode="overlay",
            xaxis_title="Ciclos Totales de Vida Útil hasta Falla",
            yaxis_title="Cantidad de Turbinas",
            height=440,
            margin=dict(l=20, r=20, t=20, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📝 Recomendaciones Operacionales Dinámicas")
    top3_names = ", ".join(
        f"**{r['engine_id']}** ({r['prob_falla_30']:.1%}, Vida útil: {r['rul_pred']} ciclos)"
        for r in top_10[:3]
    )
    st.success(
        f"**Plan de Acción Prioritario:** Bajo el escenario actual, las unidades con mayor urgencia son "
        f"{top3_names}. La vida media histórica de la flota FD001 es de **{mean_life:.0f} ciclos**; "
        "programe inspección preventiva para cualquier turbina con probabilidad >= 50% antes de superar ese umbral."
    )
