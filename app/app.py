"""Industrial Dashboard for Turbofan Engine Predictive Maintenance.

UPC - Introducción al Deep Learning (Proyecto Final TF)
Main interactive entry point orchestrating the 3 views.
"""

import sys
from pathlib import Path

# Add project root and app directory to path for robust imports
ROOT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# Ensure 'app' module does not shadow the 'app' package
if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
    del sys.modules["app"]

import streamlit as st

try:
    from app.views.vista1_escenario import render_vista_escenario
    from app.views.vista2_flota import render_vista_flota
    from app.views.vista3_priorizacion import render_vista_priorizacion
except (ModuleNotFoundError, ImportError):
    from views.vista1_escenario import render_vista_escenario
    from views.vista2_flota import render_vista_flota
    from views.vista3_priorizacion import render_vista_priorizacion


def main():
    st.set_page_config(
        page_title="Sistema Predictivo de Turbinas Aeronáuticas | UPC",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom styling
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #F8F9FA;
            }
            .sidebar .sidebar-content {
                background-color: #1D3557;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e5/NASA_logo.svg/300px-NASA_logo.svg.png",
        width=120,
    )
    st.sidebar.title("Turbofan Prognostics")
    st.sidebar.caption("Deep Learning & Simulación Estocástica | UPC 2026")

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
    st.sidebar.markdown("### ℹ️ Información del Modelo")
    st.sidebar.markdown(
        """
        - **Dataset:** NASA C-MAPSS (FD001 + FD002)
        - **Arquitectura:** Red Neuronal Recurrente (LSTM Dual-Head)
        - **Ventana Lookback:** 30 ciclos de vuelo
        - **Salida:** Vida Útil (RUL) y 3 Clases de Riesgo
        """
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
