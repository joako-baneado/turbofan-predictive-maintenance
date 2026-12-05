"""Vista 2: Proyección de Flota de 20 Turbinas y Motor Monte Carlo (1,000 corridas).

Consume el escenario activo de Vista 1 y el modelo seleccionado en la barra lateral,
muestra las probabilidades de las 3 clases por turbina, permite avanzar ciclos y forzar
paradas preventivas persistentes.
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
        apply_scenario_perturbation,
        compute_scenario_wear_factor,
        get_model_display_name,
        init_fleet_state,
        load_artifacts,
        load_fd001_data,
        predict_batch,
    )
    from src.config import (
        HEALTH_ALERT_PCT,
        HEALTH_CRITICAL_PCT,
        RISK_ALERT_THRESHOLD,
    )
    from src.monte_carlo_engine import MonteCarloDegradationEngine
except (ModuleNotFoundError, ImportError):
    from components.cards import (
        render_active_scenario_banner,
        render_header,
        render_metric_card,
    )
    from services.inference_service import (
        DEFAULT_SCENARIO_PARAMS,
        apply_scenario_perturbation,
        compute_scenario_wear_factor,
        get_model_display_name,
        init_fleet_state,
        load_artifacts,
        load_fd001_data,
        predict_batch,
    )
    from src.config import (
        HEALTH_ALERT_PCT,
        HEALTH_CRITICAL_PCT,
        RISK_ALERT_THRESHOLD,
    )
    from src.monte_carlo_engine import MonteCarloDegradationEngine

CLASS_LABELS = ["Normal", "Alerta", "Crítico"]


def _evaluate_propagated_fleet(artifacts, fd001_data, active_model, scenario_params):
    """Run batched PyTorch inference for all ungrounded engines in fleet_engines."""
    fleet_records = init_fleet_state(fd001_data["stratified_fleet_ids"])
    test_raw = fd001_data["test_raw"]
    prep = artifacts["preprocessing"]
    stds = fd001_data["sensor_stds"]

    ungrounded_indices = [
        i for i, rec in enumerate(fleet_records) if not rec["is_grounded"]
    ]
    preds_by_idx = {}

    if ungrounded_indices:
        windows = np.stack(
            [
                apply_scenario_perturbation(
                    test_raw[test_raw["unit_id"] == fleet_records[i]["unit_id"]],
                    scenario_params,
                    prep,
                    stds,
                    step_offset=int(fleet_records[i]["sim_cycle_offset"]),
                )
                for i in ungrounded_indices
            ],
            axis=0,
        )
        batch_preds = predict_batch(windows, active_model, artifacts)
        for idx, pred in zip(ungrounded_indices, batch_preds):
            preds_by_idx[idx] = pred

    rows = []
    for i, rec in enumerate(fleet_records):
        uid = int(rec["unit_id"])
        base_len = int((test_raw["unit_id"] == uid).sum())
        current_cycle = base_len + int(rec["sim_cycle_offset"])

        if rec["is_grounded"]:
            rows.append(
                {
                    "engine_id": f"Turbina-{uid:03d}",
                    "unit_id": uid,
                    "current_cycle": 0,
                    "rul_pred": 125,
                    "health_pct": 100.0,
                    "probs": [0.98, 0.01, 0.01],
                    "prob_falla_30": 0.01,
                    "status_code": 0,
                    "cls_argmax": 0,
                    "is_grounded": True,
                }
            )
        else:
            p = preds_by_idx[i]
            rows.append(
                {
                    "engine_id": f"Turbina-{uid:03d}",
                    "unit_id": uid,
                    "current_cycle": current_cycle,
                    "rul_pred": p["rul_pred"],
                    "health_pct": p["health_pct"],
                    "probs": p["probs"],
                    "prob_falla_30": p["prob_falla_30"],
                    "status_code": p["status_code"],
                    "cls_argmax": p.get("cls_argmax", p["status_code"]),
                    "is_grounded": False,
                }
            )
    return rows


def render_vista_flota():
    """Render Vista 2 fleet simulation & Monte Carlo view."""
    toast_msg = st.session_state.pop("fleet_toast", None)
    if toast_msg:
        st.toast(toast_msg, icon="🛠️")

    render_header(
        title="Vista 2: Proyección de Flota (20 Turbinas) y Simulación Monte Carlo",
        subtitle="Proyección ciclo a ciclo con el escenario de Vista 1, probabilidades por clase, paradas preventivas y análisis estocástico (1,000 corridas).",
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

    if "simulation_step" not in st.session_state:
        st.session_state["simulation_step"] = 0

    n_critical = sum(1 for r in fleet_rows if r["status_code"] == 2)
    n_alert = sum(1 for r in fleet_rows if r["status_code"] == 1)
    n_grounded = sum(1 for r in fleet_rows if r["is_grounded"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card(
            "Paso de Simulación",
            f"+{st.session_state['simulation_step']} Ciclos",
            f"Factor desgaste escenario: {wear_factor:.2f}x",
            "normal",
        )
    with k2:
        render_metric_card(
            "Turbinas Críticas (≤ 10 ciclos)",
            str(n_critical),
            "Requieren parada inmediata",
            "critico" if n_critical > 0 else "normal",
        )
    with k3:
        render_metric_card(
            "Turbinas en Alerta (≤ 30 ciclos)",
            str(n_alert),
            "Mantenimiento programado",
            "alerta" if n_alert > 0 else "normal",
        )
    with k4:
        render_metric_card(
            "En Taller / Parada Forzada",
            str(n_grounded),
            "Restauradas al 100%",
            "normal",
        )

    ordered_rows = sorted(
        fleet_rows, key=lambda r: (r["is_grounded"], r["rul_pred"])
    )
    rows_by_id = {r["engine_id"]: r for r in ordered_rows}

    st.markdown("### 🎛️ Control Operacional de la Flota")
    c_btn1, c_btn2, c_sel = st.columns([1, 1, 2])

    with c_btn1:
        if st.button("⏩ Avanzar +5 Ciclos de Vuelo", use_container_width=True):
            st.session_state["simulation_step"] += 5
            for rec in st.session_state["fleet_engines"]:
                if not rec["is_grounded"]:
                    rec["sim_cycle_offset"] += 5
            st.rerun()

    with c_btn2:
        if st.button("🔄 Reiniciar Flota Original", use_container_width=True):
            st.session_state["simulation_step"] = 0
            st.session_state["fleet_engines"] = []
            init_fleet_state(fd001_data["stratified_fleet_ids"])
            st.session_state["fleet_toast"] = "Flota reiniciada a su estado inicial."
            st.rerun()

    with c_sel:
        ungrounded_options = [r["engine_id"] for r in ordered_rows if not r["is_grounded"]]
        if ungrounded_options:
            col_s1, col_s2 = st.columns([2, 1])
            with col_s1:
                target_engine = st.selectbox(
                    "Seleccionar Turbina para Parada Preventiva (ordenadas por urgencia):",
                    ungrounded_options,
                    format_func=lambda eid: (
                        f"{eid} — {rows_by_id[eid]['rul_pred']} ciclos restantes "
                        f"(riesgo {rows_by_id[eid]['prob_falla_30']:.0%})"
                    ),
                )
            with col_s2:
                st.write("")
                st.write("")
                if st.button("🛑 Forzar Parada", type="primary", use_container_width=True):
                    target_uid = int(target_engine.split("-")[1])
                    for rec in st.session_state["fleet_engines"]:
                        if rec["unit_id"] == target_uid:
                            rec["is_grounded"] = True
                            rec["sim_cycle_offset"] = 0
                            break
                    st.session_state["fleet_toast"] = (
                        f"Parada forzada ejecutada para {target_engine}. Turbina enviada a taller (restaurada al 100%)."
                    )
                    st.rerun()

    st.markdown("### 📋 Calendario Prioritario de Mantenimiento y Probabilidades (20 Turbinas)")

    def _recommended_action(row: dict) -> str:
        if row["is_grounded"]:
            return "🔧 En Taller (Reacondicionada)"
        if row["status_code"] == 2:
            return "🔴 Parada Inmediata"
        if row["status_code"] == 1:
            return "🟡 Programar Mantenimiento"
        if row["prob_falla_30"] >= RISK_ALERT_THRESHOLD:
            return "🟠 Revisión Preventiva (Riesgo ≥ 50%)"
        return "🟢 Operación Normal"

    def _category_label(row: dict) -> str:
        if row["is_grounded"]:
            return "En Taller (100%)"
        if row["status_code"] == 0 and row["prob_falla_30"] >= RISK_ALERT_THRESHOLD:
            return "Normal (Riesgo Elevado)"
        return CLASS_LABELS[row["status_code"]]

    df_display = pd.DataFrame(
        [
            {
                "Turbina": r["engine_id"],
                "Ciclo Actual": "0 (En taller)" if r["is_grounded"] else str(r["current_cycle"]),
                "Salud (%)": f"{r['health_pct']:.1f}%",
                "Vida Útil (Ciclos)": r["rul_pred"],
                "Prob. Normal": f"{r['probs'][0]:.1%}",
                "Prob. Alerta": f"{r['probs'][1]:.1%}",
                "Prob. Crítico": f"{r['probs'][2]:.1%}",
                "Categoría": _category_label(r),
                "Acción Recomendada": _recommended_action(r),
            }
            for r in ordered_rows
        ]
    )
    st.dataframe(df_display, use_container_width=True, height=340, hide_index=True)

    st.markdown("---")
    st.markdown("### 🎲 Análisis Estocástico Monte Carlo (1,000 Trayectorias)")
    mc_options = [r["engine_id"] for r in ordered_rows]
    ungrounded_sorted = [r for r in ordered_rows if not r["is_grounded"]]
    default_mc_id = (
        ungrounded_sorted[0]["engine_id"] if ungrounded_sorted else mc_options[0]
    )
    def _mc_option_label(eid: str) -> str:
        row = rows_by_id[eid]
        if row["is_grounded"]:
            return f"{eid} — En taller"
        return f"{eid} — {row['rul_pred']} ciclos restantes"

    selected_mc_engine_id = st.selectbox(
        "Turbina bajo análisis probabilístico Monte Carlo (ordenada por urgencia):",
        options=mc_options,
        index=mc_options.index(default_mc_id),
        format_func=_mc_option_label,
    )

    eng_data = rows_by_id[selected_mc_engine_id]
    mc_engine = MonteCarloDegradationEngine(n_simulations=1000, random_seed=42)
    # operational_severity=1.0 because rul_pred already incorporates the active scenario wear_factor
    mc_results = mc_engine.simulate_engine_lifetime(
        current_cycle=eng_data["current_cycle"],
        estimated_rul=eng_data["rul_pred"],
        operational_severity=1.0,
        sensor_noise_std=0.04,
    )

    c_mc1, c_mc2 = st.columns([1.4, 1])
    with c_mc1:
        cycles_x = mc_results["timeline"]
        trajectories = mc_results["trajectories"]
        p10_traj = np.percentile(trajectories, 10, axis=0)
        p50_traj = np.percentile(trajectories, 50, axis=0)
        p90_traj = np.percentile(trajectories, 90, axis=0)

        fig_mc = go.Figure()
        fig_mc.add_trace(
            go.Scatter(
                x=cycles_x,
                y=p90_traj,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=cycles_x,
                y=p10_traj,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(69, 123, 157, 0.25)",
                name="Banda de Incertidumbre (P10 - P90)",
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=cycles_x,
                y=p50_traj,
                mode="lines",
                line=dict(color="#1D3557", width=3),
                name="Trayectoria Mediana Esperada (P50)",
            )
        )
        fig_mc.add_hline(
            y=HEALTH_CRITICAL_PCT,
            line_dash="dash",
            line_color="#E63946",
            annotation_text=f"Umbral Crítico ({HEALTH_CRITICAL_PCT:.0f}% / ≤10 ciclos)",
        )
        fig_mc.add_hline(
            y=HEALTH_ALERT_PCT,
            line_dash="dot",
            line_color="#F4A261",
            annotation_text=f"Umbral Alerta ({HEALTH_ALERT_PCT:.0f}% / ≤30 ciclos)",
        )
        fig_mc.update_layout(
            title=f"Curva de Degradación Estocástica - {selected_mc_engine_id}",
            xaxis_title="Ciclo de Vuelo Proyectado",
            yaxis_title="Salud Termo-Mecánica (%)",
            yaxis_range=[0, 105],
            height=370,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_mc, use_container_width=True)

    p10_fail = mc_results["percentiles"]["P10_conservador"]
    p50_fail = mc_results["percentiles"]["P50_mediano"]
    p90_fail = mc_results["percentiles"]["P90_optimista"]

    with c_mc2:
        tab_hist, tab_surv = st.tabs(
            ["📊 Distribución de Fallas", "📈 Curva de Supervivencia"]
        )
        with tab_hist:
            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Histogram(
                    x=mc_results["failure_cycles"],
                    nbinsx=25,
                    marker_color="#E63946",
                    opacity=0.75,
                    name="Fallas Simuladas",
                )
            )
            fig_hist.add_vline(
                x=p50_fail,
                line_dash="dash",
                line_color="#1D3557",
                annotation_text=f"Mediana: {p50_fail:.0f}",
            )
            fig_hist.update_layout(
                title="Distribución de Ciclos de Falla (1,000 corridas)",
                xaxis_title="Ciclo Estimado de Falla",
                yaxis_title="Frecuencia",
                height=340,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with tab_surv:
            surv_pct = np.asarray(mc_results["survival_prob"]) * 100.0
            fig_surv = go.Figure()
            fig_surv.add_trace(
                go.Scatter(
                    x=cycles_x,
                    y=surv_pct,
                    mode="lines",
                    fill="tozeroy",
                    fillcolor="rgba(42, 157, 143, 0.20)",
                    line=dict(color="#2A9D8F", width=3),
                    name="Probabilidad de Supervivencia",
                )
            )
            fig_surv.add_hline(
                y=50.0,
                line_dash="dash",
                line_color="#1D3557",
                annotation_text=f"Mediana 50% ({p50_fail} ciclos)",
            )
            fig_surv.update_layout(
                title=f"Curva de Supervivencia - {selected_mc_engine_id}",
                xaxis_title="Ciclo de Vuelo Proyectado",
                yaxis_title="Probabilidad de Operación Segura (%)",
                yaxis_range=[0, 105],
                height=340,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_surv, use_container_width=True)

    st.info(
        f"💡 **Resultado Monte Carlo ({selected_mc_engine_id}):** "
        f"Rango de ciclo de falla proyectado (80% confianza): **{p10_fail} a {p90_fail} ciclos**, "
        f"mediana en **{p50_fail} ciclos** y riesgo simulado a 30 ciclos de **{mc_results['risk_next_30_cycles']:.1%}**."
    )
