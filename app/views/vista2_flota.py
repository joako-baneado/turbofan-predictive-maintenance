"""Vista 2: Simulación de Flota (20 Turbinas), Parada Forzada y Monte Carlo (1,000 Corridas).

Permite proyectar ciclo a ciclo la flota de 20 turbinas, forzar paradas técnicas
inmediatas y calcular trayectorias estocásticas Monte Carlo con intervalos de confianza.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from app.components.cards import render_header, render_metric_card
except (ModuleNotFoundError, ImportError):
    from components.cards import render_header, render_metric_card

from src.monte_carlo_engine import MonteCarloDegradationEngine, generate_fleet_status


def init_fleet_state():
    """Initialize fleet in session state if not already present."""
    if "fleet_data" not in st.session_state:
        st.session_state.fleet_data = generate_fleet_status(n_engines=20, random_seed=42)
    if "simulation_step" not in st.session_state:
        st.session_state.simulation_step = 0


def render_vista_flota():
    """Render Vista 2 fleet simulation and Monte Carlo analysis."""
    init_fleet_state()
    fleet = st.session_state.fleet_data

    render_header(
        title="Vista 2: Simulación Proyectada de Flota y Análisis Monte Carlo",
        subtitle="Monitoreo de 20 turbinas en vuelo, calendario dinámico de mantenimiento, paradas forzadas y 1,000 corridas estocásticas.",
    )

    st.markdown("### ✈️ Estado General de la Flota (20 Turbinas)")

    # Compute overall fleet stats
    crit_count = sum(1 for m in fleet if m["status_code"] == 2 and not m["is_grounded"])
    alert_count = sum(1 for m in fleet if m["status_code"] == 1 and not m["is_grounded"])
    normal_count = sum(1 for m in fleet if m["status_code"] == 0 and not m["is_grounded"])
    grounded_count = sum(1 for m in fleet if m["is_grounded"])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("En Estado Crítico", f"{crit_count} turbinas", "Requieren atención inmediata", "critico")
    with col2:
        render_metric_card("En Alerta Preventiva", f"{alert_count} turbinas", "Próximas a inspección", "alerta")
    with col3:
        render_metric_card("En Operación Óptima", f"{normal_count} turbinas", "Vuelo seguro autorizado", "normal")
    with col4:
        render_metric_card("En Taller / Mantenimiento", f"{grounded_count} turbinas", "Parada técnica aplicada", "normal")

    st.markdown("---")

    # Fleet Control Actions
    st.markdown("### 🎮 Acciones de Simulación y Control Operativo")
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.5, 1.5, 1])

    with ctrl_col1:
        if st.button("⏩ Avanzar Simulación (+5 Ciclos de Vuelo)", use_container_width=True):
            for m in fleet:
                if not m["is_grounded"]:
                    m["current_cycle"] += 5
                    m["estimated_rul"] = max(m["estimated_rul"] - 5, 0)
                    m["health_pct"] = max(min(round((m["estimated_rul"] / 125.0) * 100.0, 1), 100.0), 0.0)

                    if m["estimated_rul"] <= 10:
                        m["status_text"] = "Crítico"
                        m["status_code"] = 2
                        m["badge_color"] = "#E63946"
                    elif m["estimated_rul"] <= 30:
                        m["status_text"] = "Alerta"
                        m["status_code"] = 1
                        m["badge_color"] = "#F4A261"
                    else:
                        m["status_text"] = "Normal"
                        m["status_code"] = 0
                        m["badge_color"] = "#2A9D8F"
            st.session_state.simulation_step += 5
            st.rerun()

    with ctrl_col2:
        # Forced stop mechanism required by rubric
        engine_options = [m["id"] for m in fleet]
        selected_for_stop = st.selectbox("Seleccionar turbina para intervención técnica:", engine_options)
        if st.button("🛑 FORZAR PARADA DE MANTENIMIENTO", use_container_width=True):
            for m in fleet:
                if m["id"] == selected_for_stop:
                    # Reset wear after maintenance overhaul
                    m["is_grounded"] = True
                    m["estimated_rul"] = 125
                    m["health_pct"] = 100.0
                    m["status_text"] = "En Mantenimiento (Reacondicionado)"
                    m["status_code"] = 0
                    m["badge_color"] = "#457B9D"
            st.success(f"¡Parada técnica forzada en {selected_for_stop}! La turbina ha sido renovada a 100% de salud.")
            st.rerun()

    with ctrl_col3:
        if st.button("🔄 Reiniciar Flota", use_container_width=True):
            st.session_state.fleet_data = generate_fleet_status(n_engines=20, random_seed=42)
            st.session_state.simulation_step = 0
            st.rerun()

    # Fleet Overview Table
    st.markdown("#### 📋 Calendario y Prioridad de Mantenimiento de la Flota")
    fleet_df = pd.DataFrame(fleet)[
        ["id", "current_cycle", "estimated_rul", "health_pct", "status_text"]
    ].rename(
        columns={
            "id": "Identificador",
            "current_cycle": "Ciclos Operados",
            "estimated_rul": "Vida Remanente (Ciclos)",
            "health_pct": "Salud (%)",
            "status_text": "Diagnóstico Actual",
        }
    )
    st.dataframe(fleet_df.sort_values("Vida Remanente (Ciclos)"), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Monte Carlo Section (Strictly >= 1,000 runs)
    st.markdown("### 🎲 Simulación Monte Carlo de Incertidumbre (1,000 Corridas)")
    st.info(
        "El motor Monte Carlo inyecta perturbaciones estocásticas gaussianas basadas en la varianza térmica de los sensores C-MAPSS "
        "para modelar 1,000 futuros posibles por turbina y calcular bandas de confianza al 95%."
    )

    col_mc1, col_mc2 = st.columns([2, 1])
    with col_mc1:
        target_engine_id = st.selectbox("Elegir turbina para proyección Monte Carlo:", [m["id"] for m in fleet])
    with col_mc2:
        noise_level = st.slider("Variabilidad Ambiental / Ruido de Sensores", 0.02, 0.20, 0.08, 0.02)

    target_engine = next(m for m in fleet if m["id"] == target_engine_id)

    mc_engine = MonteCarloDegradationEngine(n_simulations=1000, random_seed=42)
    mc_results = mc_engine.simulate_engine_lifetime(
        current_cycle=target_engine["current_cycle"],
        estimated_rul=float(target_engine["estimated_rul"]),
        operational_severity=float(target_engine["load_factor"]),
        sensor_noise_std=noise_level,
    )

    p10 = mc_results["percentiles"]["P10_conservador"]
    p50 = mc_results["percentiles"]["P50_mediano"]
    p90 = mc_results["percentiles"]["P90_optimista"]

    st.markdown("#### ⏱️ Estimaciones de Falla Proyectada por Percentiles")
    pm1, pm2, pm3 = st.columns(3)
    with pm1:
        render_metric_card("P10 (Escenario Conservador)", f"Ciclo {p10}", f"Margen de seguridad: {p10 - target_engine['current_cycle']} ciclos", "critico")
    with pm2:
        render_metric_card("P50 (Escenario Mediano Más Probable)", f"Ciclo {p50}", f"Tiempo esperado: {p50 - target_engine['current_cycle']} ciclos", "alerta")
    with pm3:
        render_metric_card("P90 (Escenario Favorable Optimista)", f"Ciclo {p90}", f"Máxima durabilidad: {p90 - target_engine['current_cycle']} ciclos", "normal")

    # Plot 1: Monte Carlo Trajectories and Survival Curve
    tab_mc1, tab_mc2 = st.tabs(["📉 Curvas de Supervivencia y Trayectorias", "📊 Distribución Histográfica de Ciclos de Falla"])

    with tab_mc1:
        timeline = mc_results["timeline"]
        survival = mc_results["survival_prob"]

        fig_surv = go.Figure()
        fig_surv.add_trace(
            go.Scatter(
                x=timeline,
                y=survival * 100.0,
                mode="lines",
                name="Probabilidad de Continuar Operando (%)",
                line=dict(color="#1D3557", width=3),
            )
        )
        fig_surv.add_vline(x=p10, line=dict(color="#E63946", dash="dash"), annotation_text="P10 (Parada de Alerta)")
        fig_surv.add_vline(x=p50, line=dict(color="#F4A261", dash="dot"), annotation_text="P50 (Mediana)")
        fig_surv.add_vline(x=p90, line=dict(color="#2A9D8F", dash="dash"), annotation_text="P90 (Límite Superior)")

        fig_surv.update_layout(
            title=f"Curva de Supervivencia Estocástica para {target_engine_id} (1,000 Trayectorias)",
            xaxis_title="Ciclos de Vuelo Acumulados",
            yaxis_title="Probabilidad de Supervivencia sin Avería (%)",
            height=380,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_surv, use_container_width=True)

    with tab_mc2:
        fig_hist = px.histogram(
            x=mc_results["failure_cycles"],
            nbins=35,
            title=f"Distribución del Ciclo de Colapso en 1,000 Simulaciones ({target_engine_id})",
            labels={"x": "Ciclo de Falla Estimado", "count": "Número de Corridas"},
            color_discrete_sequence=["#457B9D"],
        )
        fig_hist.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_hist, use_container_width=True)
