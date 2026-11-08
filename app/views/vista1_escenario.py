"""Vista 1: Configuración del Escenario Operacional y Recálculo en Tiempo Real.

Permite al operador modificar parámetros de vuelo y severidad de carga térmica
para observar el impacto inmediato sobre la salud proyectada y el riesgo de falla.
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

try:
    from app.components.cards import render_header, render_health_semaphore, render_metric_card
except (ModuleNotFoundError, ImportError):
    from components.cards import render_header, render_health_semaphore, render_metric_card


def render_vista_escenario():
    """Render Vista 1 interactive simulator view."""
    render_header(
        title="Vista 1: Calibración y Simulación de Escenario Operacional",
        subtitle="Modifique las condiciones de vuelo y carga térmica para recalcular en tiempo real la salud de la turbina.",
    )

    st.markdown("### 🛠️ Parámetros de Operación y Régimen de Vuelo")
    col1, col2, col3 = st.columns(3)

    with col1:
        altitud = st.slider(
            "Altitud de Vuelo (pies)",
            min_value=0,
            max_value=45000,
            value=30000,
            step=2500,
            help="Altitud de crucero estándar.",
        )
    with col2:
        mach = st.slider(
            "Velocidad (Número Mach)",
            min_value=0.20,
            max_value=0.84,
            value=0.75,
            step=0.02,
            help="Velocidad relativa al sonido.",
        )
    with col3:
        acelerador = st.slider(
            "Demanda de Potencia (TRA %)",
            min_value=40,
            max_value=100,
            value=80,
            step=5,
            help="Ángulo del acelerador y empuje requerido.",
        )

    st.markdown("---")
    st.markdown("### 🔥 Estado del Motor y Nivel de Degradación")
    col_wear1, col_wear2 = st.columns(2)

    with col_wear1:
        ciclo_actual = st.slider(
            "Ciclos de Vuelo Acumulados de la Turbina",
            min_value=1,
            max_value=250,
            value=120,
            step=5,
            help="Total de despegues y aterrizajes realizados desde el último mantenimiento general.",
        )
    with col_wear2:
        severidad_termica = st.select_slider(
            "Severidad de Operación Térmica / Carga",
            options=["Mínima (Crucero Suave)", "Estándar (Operación Normal)", "Severa (Altas Temperaturas)", "Extrema (Despegue a Carga Máxima)"],
            value="Estándar (Operación Normal)",
        )

    # Physics-informed degradation calculation
    severity_factors = {
        "Mínima (Crucero Suave)": 0.85,
        "Estándar (Operación Normal)": 1.0,
        "Severa (Altas Temperaturas)": 1.25,
        "Extrema (Despegue a Carga Máxima)": 1.55,
    }
    sev_factor = severity_factors[severidad_termica]

    # Effective wear rate adjusted by altitude, Mach and TRA
    power_stress = (acelerador / 80.0) ** 1.3
    mach_stress = (mach / 0.75) ** 1.1
    effective_rate = sev_factor * power_stress * mach_stress

    # Projected RUL calculation
    expected_nominal_life = 200.0 / effective_rate
    rul_estimado = max(round(expected_nominal_life - ciclo_actual), 0)
    health_pct = max(min(round((rul_estimado / 125.0) * 100.0, 1), 100.0), 0.0)

    # Risk assignment
    if rul_estimado <= 10:
        riesgo = "Crítico"
        prob_falla_30 = min(0.92 + (10 - rul_estimado) * 0.01, 0.99)
        status_code = "critico"
    elif rul_estimado <= 30:
        riesgo = "Alerta"
        prob_falla_30 = 0.50 + (30 - rul_estimado) * 0.018
        status_code = "alerta"
    else:
        riesgo = "Normal"
        prob_falla_30 = max(0.05 + (100 - min(rul_estimado, 100)) * 0.003, 0.01)
        status_code = "normal"

    st.markdown("### 📊 Indicadores Clave de Salud en Tiempo Real")
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        render_metric_card(
            label="Vida Remanente Estimada",
            value=f"{rul_estimado} ciclos",
            delta="Horas de vuelo seguras",
            status=status_code,
        )
    with m2:
        render_metric_card(
            label="Salud Termo-Mecánica",
            value=f"{health_pct}%",
            delta=f"Factor severidad: {effective_rate:.2f}x",
            status=status_code,
        )
    with m3:
        render_metric_card(
            label="Categoría Operacional",
            value=riesgo,
            delta="Clasificación predictiva",
            status=status_code,
        )
    with m4:
        render_metric_card(
            label="Probabilidad Falla (30 ciclos)",
            value=f"{prob_falla_30:.1%}",
            delta="Riesgo de parada imprevista",
            status=status_code,
        )

    # Semaphore
    render_health_semaphore(riesgo, prob_falla_30)

    # Interactive Gauge Chart
    st.markdown("#### 🧭 Medidor Dinámico de Integridad de la Turbina")
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=health_pct,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Índice de Salud Operativa (%)", "font": {"size": 18, "color": "#1D3557"}},
            delta={"reference": 50, "increasing": {"color": "#2A9D8F"}, "decreasing": {"color": "#E63946"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#1D3557"},
                "bar": {"color": "#1D3557"},
                "bgcolor": "white",
                "borderwidth": 2,
                "bordercolor": "#ccc",
                "steps": [
                    {"range": [0, 25], "color": "#E63946"},
                    {"range": [25, 60], "color": "#F4A261"},
                    {"range": [60, 100], "color": "#2A9D8F"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 4},
                    "thickness": 0.75,
                    "value": health_pct,
                },
            },
        )
    )
    fig_gauge.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_gauge, use_container_width=True)
