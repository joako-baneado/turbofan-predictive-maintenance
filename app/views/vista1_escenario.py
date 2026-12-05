"""Vista 1: Configuración del Escenario Operacional y Análisis What-If en Tiempo Real.

Permite al operador seleccionar una turbina real de FD001, modificar parámetros de vuelo
y carga térmica, comparar Baseline vs. What-If por cada métrica, inspeccionar la sensibilidad
por parámetro y contrastar todos los modelos entrenados en el mismo escenario.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from app.components.cards import (
        render_header,
        render_health_semaphore,
        render_metric_card,
    )
    from app.services.inference_service import (
        DEFAULT_SCENARIO_PARAMS,
        SCENARIO_PRESETS,
        SEVERITY_FACTORS,
        apply_scenario_perturbation,
        get_flight_envelope_bounds,
        get_model_display_name,
        load_artifacts,
        load_fd001_data,
        predict_batch,
    )
    from src.config import (
        HEALTH_ALERT_PCT,
        HEALTH_CRITICAL_PCT,
        RISK_ALERT_THRESHOLD,
        SENSOR_METADATA,
    )
except (ModuleNotFoundError, ImportError):
    from components.cards import (
        render_header,
        render_health_semaphore,
        render_metric_card,
    )
    from services.inference_service import (
        DEFAULT_SCENARIO_PARAMS,
        SCENARIO_PRESETS,
        SEVERITY_FACTORS,
        apply_scenario_perturbation,
        get_flight_envelope_bounds,
        get_model_display_name,
        load_artifacts,
        load_fd001_data,
        predict_batch,
    )
    from src.config import (
        HEALTH_ALERT_PCT,
        HEALTH_CRITICAL_PCT,
        RISK_ALERT_THRESHOLD,
        SENSOR_METADATA,
    )

CLASS_LABELS = ["Normal", "Alerta", "Crítico"]
STATUS_KEYS = ["normal", "alerta", "critico"]
CATEGORY_LABELS_ES = {
    "temperature": "Temperatura",
    "pressure": "Presión",
    "speed_rpm": "Velocidad RPM",
    "flow_bleed": "Flujo / Derivación",
}


def _apply_preset_callback(preset_vals: dict) -> None:
    """Synchronize scenario_params and explicit widget keys when a preset button is clicked."""
    unit_id = st.session_state.get("w_unit_id") or st.session_state.get(
        "scenario_params", {}
    ).get("unit_id")
    updated = dict(preset_vals)
    updated["unit_id"] = unit_id
    st.session_state["scenario_params"] = updated
    st.session_state["w_altitud"] = int(updated["altitud"])
    st.session_state["w_mach"] = float(updated["mach"])
    st.session_state["w_tra"] = int(updated["acelerador_tra"])
    st.session_state["w_sev"] = str(updated["severidad_termica"])


def _build_sensitivity_scenarios(current_params: dict) -> list:
    """Build 4 isolated one-at-a-time scenarios relative to Baseline within the flight envelope."""
    scenarios = []
    # 1. Altitud (keep Mach/TRA valid inside target altitude band)
    s_alt = dict(DEFAULT_SCENARIO_PARAMS)
    s_alt["unit_id"] = current_params["unit_id"]
    target_alt = (
        current_params["altitud"]
        if current_params["altitud"] != DEFAULT_SCENARIO_PARAMS["altitud"]
        else 20000
    )
    alt_bounds = get_flight_envelope_bounds(target_alt)
    s_alt["altitud"] = target_alt
    s_alt["mach"] = float(
        min(max(float(s_alt["mach"]), alt_bounds["mach"][0]), alt_bounds["mach"][1])
    )
    s_alt["acelerador_tra"] = int(
        min(
            max(int(s_alt["acelerador_tra"]), alt_bounds["acelerador_tra"][0]),
            alt_bounds["acelerador_tra"][1],
        )
    )
    scenarios.append(("Altitud de Vuelo", s_alt))

    # 2. Mach
    s_mach = dict(DEFAULT_SCENARIO_PARAMS)
    s_mach["unit_id"] = current_params["unit_id"]
    base_mach_bounds = get_flight_envelope_bounds(s_mach["altitud"])["mach"]
    candidate_mach = (
        current_params["mach"]
        if abs(float(current_params["mach"]) - float(DEFAULT_SCENARIO_PARAMS["mach"]))
        > 1e-6
        else 0.84
    )
    s_mach["mach"] = float(
        min(max(float(candidate_mach), base_mach_bounds[0]), base_mach_bounds[1])
    )
    scenarios.append(("Velocidad (Mach)", s_mach))

    # 3. Acelerador
    s_tra = dict(DEFAULT_SCENARIO_PARAMS)
    s_tra["unit_id"] = current_params["unit_id"]
    base_tra_bounds = get_flight_envelope_bounds(s_tra["altitud"])["acelerador_tra"]
    candidate_tra = (
        current_params["acelerador_tra"]
        if current_params["acelerador_tra"] != DEFAULT_SCENARIO_PARAMS["acelerador_tra"]
        else 100
    )
    s_tra["acelerador_tra"] = int(
        min(max(int(candidate_tra), base_tra_bounds[0]), base_tra_bounds[1])
    )
    scenarios.append(("Demanda de Potencia", s_tra))

    # 4. Condición Ambiental Externa (ISA)
    s_sev = dict(DEFAULT_SCENARIO_PARAMS)
    s_sev["unit_id"] = current_params["unit_id"]
    s_sev["severidad_termica"] = (
        current_params["severidad_termica"]
        if current_params["severidad_termica"]
        != DEFAULT_SCENARIO_PARAMS["severidad_termica"]
        else "Ambiente Extremo (ISA +30°C)"
    )
    scenarios.append(("Condición Ambiental (ISA)", s_sev))

    return scenarios


def render_vista_escenario():
    """Render Vista 1 interactive What-If simulator view."""
    render_header(
        title="Vista 1: Calibración y Simulación de Escenario Operacional",
        subtitle="Seleccione una turbina real de prueba y ajuste las condiciones de vuelo para comparar el escenario base frente al escenario simulado.",
    )

    artifacts = load_artifacts()
    fd001_data = load_fd001_data()
    active_model = st.session_state.get(
        "active_model", artifacts["available_models"][0]
    )
    params = st.session_state.get("scenario_params", dict(DEFAULT_SCENARIO_PARAMS))
    all_test_ids = fd001_data["all_test_ids"]
    if params.get("unit_id") not in all_test_ids:
        params["unit_id"] = fd001_data["stratified_fleet_ids"][0]

    # Initialize explicit widget keys if missing
    if "w_unit_id" not in st.session_state or st.session_state["w_unit_id"] not in all_test_ids:
        st.session_state["w_unit_id"] = params["unit_id"]
    if "w_altitud" not in st.session_state:
        st.session_state["w_altitud"] = int(min(max(int(params["altitud"]), 0), 42000))
    if "w_mach" not in st.session_state:
        st.session_state["w_mach"] = float(params["mach"])
    if "w_tra" not in st.session_state:
        st.session_state["w_tra"] = int(params["acelerador_tra"])
    sev_options = list(SEVERITY_FACTORS.keys())
    if "w_sev" not in st.session_state or st.session_state["w_sev"] not in sev_options:
        st.session_state["w_sev"] = (
            params["severidad_termica"]
            if params.get("severidad_termica") in sev_options
            else str(DEFAULT_SCENARIO_PARAMS["severidad_termica"])
        )

    st.markdown("### ✈️ Selección de Turbina y Escenarios Rápidos")
    preset_cols = st.columns(len(SCENARIO_PRESETS))
    for idx_p, (col_p, (preset_name, preset_vals)) in enumerate(
        zip(preset_cols, SCENARIO_PRESETS.items())
    ):
        with col_p:
            st.button(
                preset_name,
                key=f"preset_btn_{idx_p}",
                use_container_width=True,
                on_click=_apply_preset_callback,
                args=(preset_vals,),
            )

    col_eng, col_alt, col_mach = st.columns(3)

    with col_eng:
        selected_unit = st.selectbox(
            "Turbina de Prueba (NASA FD001):",
            options=all_test_ids,
            key="w_unit_id",
            format_func=lambda u: f"Turbina #{u:03d}",
        )
    with col_alt:
        altitud = st.slider(
            "Altitud de Vuelo (pies)",
            min_value=0,
            max_value=42000,
            step=1000,
            key="w_altitud",
            help="Envolvente operativo FD002: de nivel del mar (0 ft) hasta techo de 42,000 ft.",
        )

    envelope = get_flight_envelope_bounds(altitud)
    mach_min, mach_max = envelope["mach"]
    tra_min, tra_max = envelope["acelerador_tra"]

    clamped_messages = []
    cur_mach = float(st.session_state["w_mach"])
    if cur_mach < mach_min or cur_mach > mach_max:
        clamped_mach = round(min(max(cur_mach, mach_min), mach_max), 2)
        st.session_state["w_mach"] = clamped_mach
        clamped_messages.append(
            f"Velocidad Mach ajustada a **{clamped_mach:.2f}** (rango válido a {altitud:,} ft: {mach_min:.2f}–{mach_max:.2f})."
        )

    cur_tra = int(st.session_state["w_tra"])
    if cur_tra < tra_min or cur_tra > tra_max:
        clamped_tra = int(min(max(cur_tra, tra_min), tra_max))
        st.session_state["w_tra"] = clamped_tra
        clamped_messages.append(
            f"Acelerador ajustado a **{clamped_tra}%** (rango válido a {altitud:,} ft: {tra_min}%–{tra_max}%)."
        )

    with col_mach:
        mach = st.slider(
            "Velocidad (Número Mach)",
            min_value=float(mach_min),
            max_value=float(mach_max),
            step=0.01,
            key="w_mach",
            help=f"Rango aerodinámico válido para {altitud:,} ft: {mach_min:.2f} a {mach_max:.2f}.",
        )

    col_tra, col_sev = st.columns(2)
    with col_tra:
        acelerador = st.slider(
            "Demanda de Potencia (Acelerador %)",
            min_value=int(tra_min),
            max_value=int(tra_max),
            step=5,
            key="w_tra",
            help=f"Empuje requerido dentro del envolvente de vuelo ({tra_min}%–{tra_max}%).",
        )
    with col_sev:
        severidad_termica = st.select_slider(
            "Condición Ambiental / Térmica Externa (ISA)",
            options=sev_options,
            key="w_sev",
            help="Temperatura atmosférica externa respecto a la Atmósfera Estándar Internacional (ISA).",
        )

    if clamped_messages:
        st.info("ℹ️ **Ajuste automático del envolvente de vuelo:** " + " ".join(clamped_messages))

    current_params = {
        "unit_id": selected_unit,
        "altitud": altitud,
        "mach": mach,
        "acelerador_tra": acelerador,
        "severidad_termica": severidad_termica,
    }
    st.session_state["scenario_params"] = current_params

    # Extract raw engine history and build 6-item batch: [Baseline, What-If, 4x Sensitivity]
    test_raw = fd001_data["test_raw"]
    raw_engine_df = test_raw[test_raw["unit_id"] == selected_unit]
    baseline_params = dict(DEFAULT_SCENARIO_PARAMS)
    baseline_params["unit_id"] = selected_unit

    sens_items = _build_sensitivity_scenarios(current_params)
    prep = artifacts["preprocessing"]
    stds = fd001_data["sensor_stds"]

    batch_windows = np.stack(
        [
            apply_scenario_perturbation(raw_engine_df, baseline_params, prep, stds),
            apply_scenario_perturbation(raw_engine_df, current_params, prep, stds),
            *[
                apply_scenario_perturbation(raw_engine_df, sc, prep, stds)
                for _, sc in sens_items
            ],
        ],
        axis=0,
    )

    preds = predict_batch(batch_windows, active_model, artifacts)
    base_res = preds[0]
    whatif_res = preds[1]
    sens_preds = preds[2:]

    rul_delta = whatif_res["rul_pred"] - base_res["rul_pred"]
    health_delta = whatif_res["health_pct"] - base_res["health_pct"]
    prob_delta = (whatif_res["prob_falla_30"] - base_res["prob_falla_30"]) * 100.0

    risk_label = CLASS_LABELS[whatif_res["status_code"]]
    base_risk_label = CLASS_LABELS[base_res["status_code"]]
    status_key = STATUS_KEYS[whatif_res["status_code"]]

    st.markdown("---")
    st.markdown(
        f"### 📊 Comparativo Escenario Base vs. Escenario Simulado (`{get_model_display_name(active_model)}`)"
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card(
            label="Vida Útil Estimada",
            value=f"{whatif_res['rul_pred']} ciclos",
            delta=f"Ciclos reales acumulados: {len(raw_engine_df)}",
            status=status_key,
            baseline_text=f"{base_res['rul_pred']} ciclos",
            delta_badge=f"{rul_delta:+d} ciclos",
        )
    with m2:
        render_metric_card(
            label="Salud Termo-Mecánica",
            value=f"{whatif_res['health_pct']:.1f}%",
            delta="Capacidad operativa restante",
            status=status_key,
            baseline_text=f"{base_res['health_pct']:.1f}%",
            delta_badge=f"{health_delta:+.1f}%",
        )
    with m3:
        render_metric_card(
            label="Probabilidad de Falla (30 Ciclos)",
            value=f"{whatif_res['prob_falla_30']:.1%}",
            delta="Riesgo de entrar en falla en 30 vuelos",
            status=status_key,
            baseline_text=f"{base_res['prob_falla_30']:.1%}",
            delta_badge=f"{prob_delta:+.1f} pp",
        )
    with m4:
        render_metric_card(
            label="Categoría Operacional",
            value=risk_label,
            delta=f"Turbina #{selected_unit:03d}",
            status=status_key,
            baseline_text=base_risk_label,
            delta_badge="Sin cambio" if risk_label == base_risk_label else "Cambió",
        )

    if whatif_res["status_code"] == 0 and whatif_res["prob_falla_30"] >= RISK_ALERT_THRESHOLD:
        st.warning(
            "⚠️ **Aviso Preventivo:** Aunque la vida útil estimada supera los 30 ciclos, "
            "el clasificador detecta señales tempranas de desgaste con riesgo elevado en el horizonte de 30 vuelos."
        )

    render_health_semaphore(risk_label, whatif_res["prob_falla_30"])

    col_gauge, col_sens = st.columns([1, 1.2])
    with col_gauge:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=whatif_res["health_pct"],
                delta={
                    "reference": base_res["health_pct"],
                    "suffix": "%",
                    "increasing": {"color": "#2A9D8F"},
                    "decreasing": {"color": "#E63946"},
                },
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Índice de Salud (%) vs. Base", "font": {"size": 17}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#1D3557"},
                    "steps": [
                        {"range": [0, HEALTH_CRITICAL_PCT], "color": "#FFCCD5"},
                        {
                            "range": [HEALTH_CRITICAL_PCT, HEALTH_ALERT_PCT],
                            "color": "#FFE5D9",
                        },
                        {"range": [HEALTH_ALERT_PCT, 100], "color": "#D8F3DC"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": HEALTH_ALERT_PCT,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=310, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_sens:
        st.markdown("#### 🔍 Sensibilidad por Parámetro (Impacto en Vida Útil)")
        sens_labels = [name for name, _ in sens_items]
        sens_deltas = [p["rul_pred"] - base_res["rul_pred"] for p in sens_preds]
        colors = ["#E63946" if d < 0 else "#2A9D8F" for d in sens_deltas]

        fig_sens = go.Figure(
            go.Bar(
                x=sens_deltas,
                y=sens_labels,
                orientation="h",
                marker_color=colors,
                text=[f"{d:+d} ciclos" for d in sens_deltas],
                textposition="outside",
            )
        )
        fig_sens.update_layout(
            xaxis_title="Cambio en Vida Útil Estimada (ciclos respecto al Base)",
            yaxis=dict(autorange="reversed"),
            height=290,
            margin=dict(l=20, r=40, t=20, b=30),
        )
        st.plotly_chart(fig_sens, use_container_width=True)

    with st.expander("📈 Telemetría de Sensores Clave (Últimos 30 Ciclos)"):
        st.caption(
            "Evolución normalizada (0–100%) en los últimos 30 ciclos de vuelo: comparación entre el escenario Base y el Escenario Simulado."
        )
        feature_cols = prep["feature_cols"]
        telemetry_sensors = ["s_4", "s_11", "s_9"]
        t_cols = st.columns(3)
        ciclos_ventana = list(range(1, batch_windows.shape[1] + 1))
        for col_t, sensor_key in zip(t_cols, telemetry_sensors):
            if sensor_key not in feature_cols:
                continue
            meta = SENSOR_METADATA[sensor_key]
            cat_es = CATEGORY_LABELS_ES.get(meta["category"], meta["category"])
            sensor_title = (
                f"{meta['label_es']} ({meta['symbol']}, {meta['unit']}) — {cat_es}"
            )
            s_idx = feature_cols.index(sensor_key)
            base_series = batch_windows[0, :, s_idx] * 100.0
            sim_series = batch_windows[1, :, s_idx] * 100.0
            fig_tel = go.Figure()
            fig_tel.add_trace(
                go.Scatter(
                    x=ciclos_ventana,
                    y=base_series,
                    mode="lines",
                    name="Base",
                    line=dict(color="#457B9D", width=2, dash="dot"),
                )
            )
            fig_tel.add_trace(
                go.Scatter(
                    x=ciclos_ventana,
                    y=sim_series,
                    mode="lines",
                    name="Simulado",
                    line=dict(color="#E63946", width=2.5),
                )
            )
            fig_tel.update_layout(
                title=sensor_title,
                xaxis_title="Ciclo en Ventana (1–30)",
                yaxis_title="Nivel (%)",
                yaxis_range=[0, 105],
                height=260,
                margin=dict(l=15, r=15, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            with col_t:
                st.plotly_chart(fig_tel, use_container_width=True)

    with st.expander("🔬 Comparativa entre Modelos Predictivos (Mismo Escenario)"):
        st.caption(
            "Compara cómo responde cada arquitectura entrenada en FD001 ante la misma ventana de 30 ciclos y el Escenario Simulado."
        )
        arch_rows = []
        base_whatif_batch = batch_windows[:2]
        for model_key in artifacts["available_models"]:
            res_pair = predict_batch(base_whatif_batch, model_key, artifacts)
            b_r, w_r = res_pair[0], res_pair[1]
            arch_rows.append(
                {
                    "Modelo": get_model_display_name(model_key),
                    "Vida Útil Base": b_r["rul_pred"],
                    "Vida Útil Simulada": w_r["rul_pred"],
                    "Cambio Vida Útil": w_r["rul_pred"] - b_r["rul_pred"],
                    "Riesgo 30 ciclos (Base)": f"{b_r['prob_falla_30']:.1%}",
                    "Riesgo 30 ciclos (Simulado)": f"{w_r['prob_falla_30']:.1%}",
                    "Categoría": CLASS_LABELS[w_r["status_code"]],
                }
            )
        df_arch = pd.DataFrame(arch_rows)
        st.dataframe(df_arch, use_container_width=True, hide_index=True)

        fig_arch = go.Figure()
        fig_arch.add_trace(
            go.Bar(
                name="Escenario Base",
                x=df_arch["Modelo"],
                y=df_arch["Vida Útil Base"],
                marker_color="#457B9D",
            )
        )
        fig_arch.add_trace(
            go.Bar(
                name="Escenario Simulado",
                x=df_arch["Modelo"],
                y=df_arch["Vida Útil Simulada"],
                marker_color="#E63946",
            )
        )
        fig_arch.update_layout(
            barmode="group",
            yaxis_title="Vida Útil Estimada (ciclos)",
            height=300,
            margin=dict(l=20, r=20, t=20, b=30),
        )
        st.plotly_chart(fig_arch, use_container_width=True)
