"""Industrial Dashboard for Turbofan Engine Predictive Maintenance.

UPC - Introducción al Deep Learning (Proyecto Final TF)
Main interactive entry point orchestrating the 3 views with offline PyTorch inference.
"""

import sys
from pathlib import Path

# Add project root to path for clean package imports
ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure 'app' module does not shadow the 'app' package when run via `streamlit run app/app.py`
if (
    __name__ == "__main__"
    and "app" in sys.modules
    and not hasattr(sys.modules["app"], "__path__")
):
    del sys.modules["app"]

import streamlit as st

from app.services.inference_service import (
    DEFAULT_SCENARIO_PARAMS,
    ENSEMBLE_KEY,
    get_model_display_name,
    init_fleet_state,
    load_artifacts,
    load_fd001_data,
)
from app.views.vista1_escenario import render_vista_escenario
from app.views.vista2_flota import render_vista_flota
from app.views.vista3_priorizacion import render_vista_priorizacion


def main():
    st.set_page_config(
        page_title="Sistema Predictivo de Turbinas Aeronáuticas | UPC",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            .stApp {
                background-color: #F8F9FA;
            }
            [data-testid="stSidebar"] {
                background-color: #EEF2F7;
                border-right: 1px solid #DEE2E6;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("### ✈️ NASA C-MAPSS | UPC")
    st.sidebar.title("Monitor de Turbinas")
    st.sidebar.caption("Mantenimiento Predictivo y Simulación | 2026")

    artifacts = load_artifacts()
    if not artifacts["ready"]:
        st.error(
            "⚠️ No se encontraron los modelos entrenados ni el preprocesamiento en disco. "
            "Ejecute `python -m src.train_export` en la raíz del proyecto para generar los archivos necesarios."
        )
        st.stop()

    fd001_data = load_fd001_data()

    if "scenario_params" not in st.session_state:
        params = dict(DEFAULT_SCENARIO_PARAMS)
        params["unit_id"] = fd001_data["stratified_fleet_ids"][0]
        st.session_state["scenario_params"] = params

    init_fleet_state(fd001_data["stratified_fleet_ids"])

    available_models = artifacts["available_models"]
    if (
        "active_model" not in st.session_state
        or st.session_state["active_model"] not in available_models
    ):
        st.session_state["active_model"] = (
            ENSEMBLE_KEY
            if ENSEMBLE_KEY in available_models
            else "LSTM"
            if "LSTM" in available_models
            else available_models[0]
        )

    st.sidebar.markdown("---")
    view_selection = st.sidebar.radio(
        "Seleccionar Módulo del Sistema:",
        [
            "Vista 1: Calibración de Escenario",
            "Vista 2: Proyección de Flota y Monte Carlo",
            "Vista 3: Priorización Top 10 y Contexto",
        ],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧠 Modelo Predictivo Activo")
    selected_model = st.sidebar.selectbox(
        "Seleccione el motor de predicción:",
        options=available_models,
        index=available_models.index(st.session_state["active_model"]),
        format_func=get_model_display_name,
    )
    st.session_state["active_model"] = selected_model

    model_metrics = artifacts["metrics"].get(selected_model, {})
    rmse_txt = (
        f"{model_metrics['rmse']:.2f} ciclos" if "rmse" in model_metrics else "N/D"
    )
    acc_txt = (
        f"{model_metrics['accuracy']:.1%}" if "accuracy" in model_metrics else "N/D"
    )
    st.sidebar.markdown(
        f"""
        - **Datos:** Turbinas NASA (FD001)
        - **Error promedio (prueba):** {rmse_txt}
        - **Precisión en alertas:** {acc_txt}
        - **Ventana temporal:** 30 ciclos de vuelo
        - **Salidas:** Vida Útil y Riesgo a 30 ciclos
        """
    )
    with st.sidebar.expander("ℹ️ Guía Rápida: ¿Qué es un ciclo?"):
        st.markdown(
            "Un **ciclo de vuelo** equivale a una misión completa de la turbina "
            "(despegue, ascenso, crucero y aterrizaje). "
            "El sistema analiza los últimos **30 ciclos** de sensores y clasifica el estado en:\n"
            "- 🟢 **Normal:** más de 30 ciclos estimados de vida útil.\n"
            "- 🟡 **Alerta:** entre 11 y 30 ciclos estimados (inspección programada).\n"
            "- 🔴 **Crítico:** 10 ciclos o menos (parada preventiva inmediata)."
        )
    st.sidebar.markdown("---")
    st.sidebar.caption("Desarrollado para la evaluación individual del Trabajo Final (TF).")

    if view_selection == "Vista 1: Calibración de Escenario":
        render_vista_escenario()
    elif view_selection == "Vista 2: Proyección de Flota y Monte Carlo":
        render_vista_flota()
    elif view_selection == "Vista 3: Priorización Top 10 y Contexto":
        render_vista_priorizacion()


if __name__ == "__main__":
    main()
