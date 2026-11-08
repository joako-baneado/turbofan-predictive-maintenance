"""Reusable UI Metric Cards and Visual Gauges for Streamlit Dashboard."""

import streamlit as st


def render_header(title: str, subtitle: str):
    """Render a clean industrial dashboard header."""
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #1D3557, #457B9D); padding: 20px; border-radius: 10px; margin-bottom: 25px; color: white;">
            <h2 style="margin: 0; padding: 0; font-weight: 700;">{title}</h2>
            <p style="margin: 5px 0 0 0; opacity: 0.9; font-size: 1.05rem;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str, value: str, delta: str = "", status: str = "normal"
):
    """Render an industrial status KPI card."""
    color_map = {
        "normal": "#2A9D8F",   # Verde
        "alerta": "#F4A261",   # Ámbar
        "critico": "#E63946",  # Rojo
    }
    border_color = color_map.get(status.lower(), "#457B9D")

    st.markdown(
        f"""
        <div style="background: white; border-left: 6px solid {border_color}; padding: 15px 20px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 15px;">
            <div style="color: #6C757D; font-size: 0.85rem; font-weight: 600; text-transform: uppercase;">{label}</div>
            <div style="color: #1D3557; font-size: 1.7rem; font-weight: 800; margin: 4px 0;">{value}</div>
            <div style="color: {border_color}; font-size: 0.85rem; font-weight: 600;">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_health_semaphore(risk_class: str, prob_failure_30: float):
    """Render visual semaphore indicating turbine health status."""
    if risk_class == "Crítico":
        badge = "🔴 ESTADO CRÍTICO — PARADA INMEDIATA REQUERIDA"
        color = "#E63946"
        desc = "Alta probabilidad de fallo inminente en menos de 10 ciclos de vuelo."
    elif risk_class == "Alerta":
        badge = "🟡 ESTADO DE ALERTA — INSPECCIÓN TÉCNICA PROGRAMADA"
        color = "#F4A261"
        desc = "Desgaste acelerado detectado. Se recomienda servicio antes de 30 ciclos."
    else:
        badge = "🟢 ESTADO ÓPTIMO — OPERACIÓN SEGURA"
        color = "#2A9D8F"
        desc = "Parámetros termo-mecánicos estables dentro de los límites de diseño."

    st.markdown(
        f"""
        <div style="background: {color}15; border: 1.5px solid {color}; padding: 18px; border-radius: 10px; margin: 15px 0;">
            <div style="color: {color}; font-size: 1.15rem; font-weight: 800;">{badge}</div>
            <div style="color: #2B2D42; font-size: 0.95rem; margin-top: 6px;">{desc}</div>
            <div style="color: #495057; font-size: 0.9rem; margin-top: 8px;">
                <strong>Riesgo estimado a 30 ciclos:</strong> {prob_failure_30:.1%}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
