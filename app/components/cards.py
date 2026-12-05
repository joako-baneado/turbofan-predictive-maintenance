"""Reusable UI Metric Cards and Visual Gauges for Streamlit Dashboard."""

import streamlit as st


def render_header(title: str, subtitle: str):
    """Render a clean industrial dashboard header."""
    html = "".join(
        [
            '<div style="background: linear-gradient(135deg, #1D3557, #457B9D); padding: 20px; border-radius: 10px; margin-bottom: 25px; color: white;">',
            f'<h2 style="margin: 0; padding: 0; font-weight: 700;">{title}</h2>',
            f'<p style="margin: 5px 0 0 0; opacity: 0.9; font-size: 1.05rem;">{subtitle}</p>',
            "</div>",
        ]
    )
    st.markdown(html, unsafe_allow_html=True)


def render_metric_card(
    label: str,
    value: str,
    delta: str = "",
    status: str = "normal",
    baseline_text: str = "",
    delta_badge: str = "",
):
    """Render an industrial status KPI card with optional baseline & simulated delta."""
    color_map = {
        "normal": "#2A9D8F",   # Verde
        "alerta": "#F4A261",   # Ámbar
        "critico": "#E63946",  # Rojo
    }
    border_color = color_map.get(status.lower(), "#457B9D")

    badge_html = (
        f'<span style="background: {border_color}22; color: {border_color}; padding: 2px 8px; border-radius: 12px; font-size: 0.78rem; font-weight: 700; margin-left: 6px;">{delta_badge}</span>'
        if delta_badge
        else ""
    )

    parts = [
        f'<div style="background: white; border-left: 6px solid {border_color}; padding: 15px 20px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 15px;">',
        f'<div style="color: #6C757D; font-size: 0.85rem; font-weight: 600; text-transform: uppercase;">{label}</div>',
        f'<div style="color: #1D3557; font-size: 1.7rem; font-weight: 800; margin: 4px 0;">{value}{badge_html}</div>',
    ]
    if baseline_text:
        parts.append(
            f'<div style="color: #6C757D; font-size: 0.78rem; margin-top: 2px;">Base: {baseline_text}</div>'
        )
    if delta:
        parts.append(
            f'<div style="color: {border_color}; font-size: 0.85rem; font-weight: 600; margin-top: 3px;">{delta}</div>'
        )
    parts.append("</div>")

    st.markdown("".join(parts), unsafe_allow_html=True)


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

    html = "".join(
        [
            f'<div style="background: {color}15; border: 1.5px solid {color}; padding: 18px; border-radius: 10px; margin: 15px 0;">',
            f'<div style="color: {color}; font-size: 1.15rem; font-weight: 800;">{badge}</div>',
            f'<div style="color: #2B2D42; font-size: 0.95rem; margin-top: 6px;">{desc}</div>',
            f'<div style="color: #495057; font-size: 0.9rem; margin-top: 8px;"><strong>Riesgo estimado a 30 ciclos:</strong> {prob_failure_30:.1%}</div>',
            "</div>",
        ]
    )
    st.markdown(html, unsafe_allow_html=True)


def render_active_scenario_banner(
    scenario_params: dict, model_label: str, wear_factor: float
):
    """Render a compact context bar summarizing the active Vista 1 scenario and model."""
    altitud = int(scenario_params.get("altitud", 30000))
    mach = float(scenario_params.get("mach", 0.75))
    tra = int(scenario_params.get("acelerador_tra", 80))
    sev = str(scenario_params.get("severidad_termica", "Estándar (ISA)"))
    accent = "#E63946" if wear_factor >= 1.25 else "#F4A261" if wear_factor > 1.05 else "#2A9D8F"

    html = "".join(
        [
            f'<div style="background: #FFFFFF; border: 1px solid #DEE2E6; border-left: 5px solid {accent}; padding: 10px 16px; border-radius: 8px; margin-bottom: 18px; display: flex; flex-wrap: wrap; gap: 18px; align-items: center; font-size: 0.88rem; color: #1D3557; box-shadow: 0 1px 4px rgba(0,0,0,0.04);">',
            "<span><strong>🎛️ Escenario Activo:</strong></span>",
            f"<span>Altitud: <strong>{altitud:,} ft</strong></span>",
            f"<span>Mach: <strong>{mach:.2f}</strong></span>",
            f"<span>Acelerador: <strong>{tra}%</strong></span>",
            f"<span>Condición Ambiental: <strong>{sev}</strong></span>",
            f'<span>Desgaste: <strong style="color: {accent};">{wear_factor:.2f}x</strong></span>',
            f"<span>Modelo: <strong>{model_label}</strong></span>",
            "</div>",
        ]
    )
    st.markdown(html, unsafe_allow_html=True)
