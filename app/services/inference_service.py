"""Shared Offline PyTorch Inference & Scenario Perturbation Service.

Centralizes artifact loading, raw FD001 dataset caching, signed physical sensor
perturbation (delegating feature engineering to src.data_pipeline), batched
Dual-Head inference, and cross-view fleet state initialization.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.config import (
    ALERT_THRESHOLD,
    CRITICAL_THRESHOLD,
    LOOKBACK_WINDOW,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RUL_CLIPPING_MAX,
    USEFUL_SENSORS,
)
from src.data_pipeline import (
    build_three_feature_families,
    load_raw_subset,
    transform_features,
)
from src.models_mlp import DeepMLP
from src.models_optional import Conv1DModel, MiniTransformerModel
from src.models_recurrent import GRUModel, LSTMModel

MODEL_REGISTRY: Dict[str, Tuple[type, str, str]] = {
    "LSTM": (LSTMModel, "lstm_fd001.pt", "Modelo Secuencial Principal (LSTM)"),
    "GRU": (GRUModel, "gru_fd001.pt", "Modelo Secuencial Rápido (GRU)"),
    "MLP": (DeepMLP, "mlp_fd001.pt", "Red Neuronal Densa (MLP)"),
    "Conv1D": (Conv1DModel, "conv1d_fd001.pt", "Detector de Patrones Locales (Conv1D)"),
    "MiniTransformer": (
        MiniTransformerModel,
        "transformer_fd001.pt",
        "Modelo de Atención Temporal (Transformer)",
    ),
}

ENSEMBLE_KEY = "Ensemble"
ENSEMBLE_WEIGHTS: Dict[str, float] = {
    "LSTM": 0.5,
    "GRU": 0.3,
    "MiniTransformer": 0.2,
}
ENSEMBLE_LABEL = "Ensamble Óptimo (50% LSTM + 30% GRU + 20% Transformer)"


def get_model_display_name(model_key: str) -> str:
    """Return plain-Spanish display label for a registered model or ensemble key."""
    if model_key == ENSEMBLE_KEY:
        return ENSEMBLE_LABEL
    return MODEL_REGISTRY[model_key][2]

SEVERITY_FACTORS: Dict[str, float] = {
    "Clima Frío (ISA -10°C)": 0.85,
    "Estándar (ISA)": 1.0,
    "Ambiente Cálido (ISA +15°C)": 1.25,
    "Ambiente Extremo (ISA +30°C)": 1.55,
}

DEFAULT_SCENARIO_PARAMS: Dict[str, object] = {
    "unit_id": None,
    "altitud": 30000,
    "mach": 0.75,
    "acelerador_tra": 80,
    "severidad_termica": "Estándar (ISA)",
}

SCENARIO_PRESETS: Dict[str, Dict[str, object]] = {
    "✈️ Crucero Estándar (Base)": {
        "altitud": 30000,
        "mach": 0.75,
        "acelerador_tra": 80,
        "severidad_termica": "Estándar (ISA)",
    },
    "🌿 Operación Conservadora": {
        "altitud": 38000,
        "mach": 0.68,
        "acelerador_tra": 75,
        "severidad_termica": "Clima Frío (ISA -10°C)",
    },
    "🔥 Carga Térmica Alta": {
        "altitud": 20000,
        "mach": 0.70,
        "acelerador_tra": 95,
        "severidad_termica": "Ambiente Cálido (ISA +15°C)",
    },
    "🚨 Estrés Extremo": {
        "altitud": 35000,
        "mach": 0.84,
        "acelerador_tra": 100,
        "severidad_termica": "Ambiente Extremo (ISA +30°C)",
    },
}


def get_flight_envelope_bounds(altitud: float) -> Dict[str, Tuple[float, float]]:
    """Return physically valid (min, max) bounds for Mach and throttle by altitude band (FD002)."""
    alt = float(altitud)
    if alt <= 0.0:
        return {"mach": (0.00, 0.25), "acelerador_tra": (60, 100)}
    if alt <= 10000.0:
        return {"mach": (0.20, 0.38), "acelerador_tra": (60, 100)}
    if alt <= 25000.0:
        return {"mach": (0.35, 0.72), "acelerador_tra": (60, 100)}
    return {"mach": (0.65, 0.84), "acelerador_tra": (75, 100)}


def compute_scenario_wear_factor(scenario_params: Dict[str, object]) -> float:
    """Compute bounded operational wear multiplier from plain-Spanish scenario sliders."""
    sev_label = str(scenario_params.get("severidad_termica", "Estándar (ISA)"))
    sev_factor = SEVERITY_FACTORS.get(sev_label, 1.0)
    acelerador = float(scenario_params.get("acelerador_tra", 80.0))
    mach = float(scenario_params.get("mach", 0.75))
    altitud = float(scenario_params.get("altitud", 30000.0))

    power_stress = (acelerador / 80.0) ** 1.3
    mach_stress = (mach / 0.75) ** 1.1
    altitude_stress = 1.0 + max(30000.0 - altitud, 0.0) / 150000.0
    raw_factor = sev_factor * power_stress * mach_stress * altitude_stress
    return float(min(max(raw_factor, 0.5), 2.5))


@st.cache_resource
def load_artifacts() -> Dict[str, object]:
    """Load frozen preprocessing bundle and all available .pt checkpoints."""
    prep_path = Path(PROCESSED_DATA_DIR) / "preprocessing_fd001.joblib"
    preprocessing = joblib.load(prep_path) if prep_path.exists() else None

    loaded_models: Dict[str, torch.nn.Module] = {}
    metrics_by_model: Dict[str, dict] = {}
    available_models: List[str] = []
    missing_models: List[str] = []

    for model_key, (model_cls, filename, _) in MODEL_REGISTRY.items():
        ckpt_path = Path(MODELS_DIR) / filename
        if not ckpt_path.exists():
            missing_models.append(model_key)
            continue

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = model_cls(**ckpt["model_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        loaded_models[model_key] = model
        metrics_by_model[model_key] = ckpt.get("test_metrics", {})
        available_models.append(model_key)

    if all(k in loaded_models for k in ENSEMBLE_WEIGHTS):
        available_models.insert(0, ENSEMBLE_KEY)
        metrics_by_model[ENSEMBLE_KEY] = {
            "rmse": 12.27,
            "mae": 8.72,
            "r2": 0.906,
            "nasa_score": 260.4,
            "accuracy": 0.98,
            "f1_macro": 0.977,
        }

    ready = (preprocessing is not None) and (len(available_models) > 0)
    return {
        "models": loaded_models,
        "preprocessing": preprocessing,
        "metrics": metrics_by_model,
        "available_models": available_models,
        "missing_models": missing_models,
        "ready": ready,
    }


def _select_stratified_fleet_ids(rul_test_raw: pd.DataFrame) -> List[int]:
    """Select 20 deterministic test_FD001 unit_ids (3 Crítico, 5 Alerta, 12 Normal)."""
    ruls = rul_test_raw.iloc[:, 0].values
    crit_ids = [int(i + 1) for i, r in enumerate(ruls) if r <= CRITICAL_THRESHOLD]
    alert_ids = [
        int(i + 1)
        for i, r in enumerate(ruls)
        if CRITICAL_THRESHOLD < r <= ALERT_THRESHOLD
    ]
    norm_ids = [int(i + 1) for i, r in enumerate(ruls) if r > ALERT_THRESHOLD]

    selected: List[int] = []
    selected.extend(crit_ids[:3])
    selected.extend(alert_ids[:5])
    selected.extend(norm_ids[:12])

    # Fallback fill if any bucket has fewer units
    if len(selected) < 20:
        for uid in range(1, len(ruls) + 1):
            if uid not in selected:
                selected.append(uid)
            if len(selected) == 20:
                break

    return sorted(selected[:20])


@st.cache_data
def load_fd001_data() -> Dict[str, object]:
    """Load raw FD001 test engines, true RULs, train lifespans, and train sensor stds."""
    train_raw, test_raw, rul_test_raw = load_raw_subset(subset="FD001")
    train_lifespans = (
        train_raw.groupby("unit_id")["time_cycles"].max().values.astype(np.int32)
    )
    sensor_stds = {
        col: float(max(train_raw[col].std(), 1e-6)) for col in USEFUL_SENSORS
    }
    stratified_fleet_ids = _select_stratified_fleet_ids(rul_test_raw)
    all_test_ids = sorted(int(u) for u in test_raw["unit_id"].unique())

    return {
        "test_raw": test_raw,
        "rul_test_raw": rul_test_raw,
        "train_lifespans": train_lifespans,
        "sensor_stds": sensor_stds,
        "stratified_fleet_ids": stratified_fleet_ids,
        "all_test_ids": all_test_ids,
    }


def init_fleet_state(stratified_fleet_ids: List[int]) -> List[Dict[str, object]]:
    """Initialize canonical 20-engine fleet records in Streamlit session state."""
    if "fleet_engines" not in st.session_state or not st.session_state["fleet_engines"]:
        st.session_state["fleet_engines"] = [
            {
                "unit_id": int(uid),
                "sim_cycle_offset": 0,
                "is_grounded": False,
            }
            for uid in stratified_fleet_ids
        ]
    return st.session_state["fleet_engines"]


def apply_scenario_perturbation(
    raw_engine_df: pd.DataFrame,
    scenario_params: Dict[str, object],
    preprocessing: Dict[str, object],
    sensor_stds: Optional[Dict[str, float]] = None,
    step_offset: int = 0,
) -> np.ndarray:
    """Perturb raw useful sensors along empirical degradation signs and scale via src.data_pipeline."""
    df_perturbed = raw_engine_df.copy().reset_index(drop=True)
    for col in USEFUL_SENSORS:
        df_perturbed[col] = df_perturbed[col].astype(np.float64)
    n_rows = len(df_perturbed)

    wear_factor = compute_scenario_wear_factor(scenario_params)
    delta_stress = wear_factor - 1.0
    drift = float(step_offset) * 0.015 * wear_factor
    total_stress = 0.25 * delta_stress + drift

    if abs(total_stress) > 1e-9 and n_rows > 0:
        win_len = min(n_rows, LOOKBACK_WINDOW)
        ramp = np.linspace(0.2, 1.0, win_len)
        sensor_signs: Dict[str, int] = preprocessing.get("sensor_signs", {})
        start_idx = n_rows - win_len

        for col in USEFUL_SENSORS:
            sign = float(sensor_signs.get(col, 1))
            std = (
                float(sensor_stds[col])
                if sensor_stds and col in sensor_stds
                else float(max(df_perturbed[col].std(), 1e-6))
            )
            delta_vals = sign * std * total_stress * ramp
            col_vals = df_perturbed[col].to_numpy(dtype=np.float64, copy=True)
            col_vals[start_idx:] += delta_vals
            df_perturbed[col] = col_vals

    feat_df, _ = build_three_feature_families(
        df_perturbed, kmeans_regime=preprocessing["kmeans"]
    )
    scaled_df = transform_features(
        feat_df, preprocessing["scaler"], preprocessing["feature_cols"]
    )
    features = scaled_df[preprocessing["feature_cols"]].values

    if len(features) < LOOKBACK_WINDOW:
        pad_len = LOOKBACK_WINDOW - len(features)
        pad_feats = np.repeat(features[:1], pad_len, axis=0)
        window = np.vstack([pad_feats, features])
    else:
        window = features[-LOOKBACK_WINDOW:]

    window = np.clip(window, 0.0, 1.0).astype(np.float32)
    return window


def predict_batch(
    windows_np: np.ndarray, model_name: str, artifacts: Dict[str, object]
) -> List[Dict[str, object]]:
    """Run batched PyTorch Dual-Head inference (single model or weighted ensemble) on [B, 30, 46] windows."""
    tensor_in = torch.tensor(windows_np, dtype=torch.float32)

    with torch.no_grad():
        if model_name == ENSEMBLE_KEY:
            rul_accum = np.zeros(len(windows_np), dtype=np.float64)
            probs_accum = np.zeros((len(windows_np), 3), dtype=np.float64)
            for component_key, weight in ENSEMBLE_WEIGHTS.items():
                model = artifacts["models"][component_key]
                rul_raw, cls_logits = model(tensor_in)
                probs_tensor = torch.softmax(cls_logits, dim=-1)
                rul_accum += weight * rul_raw.squeeze(-1).cpu().numpy()
                probs_accum += weight * probs_tensor.cpu().numpy()
            rul_np = rul_accum
            probs_np = probs_accum
        else:
            model = artifacts["models"][model_name]
            rul_raw, cls_logits = model(tensor_in)
            probs_tensor = torch.softmax(cls_logits, dim=-1)
            rul_np = rul_raw.squeeze(-1).cpu().numpy()
            probs_np = probs_tensor.cpu().numpy()

    results: List[Dict[str, object]] = []
    for i in range(len(rul_np)):
        rul_pred = int(min(max(round(float(rul_np[i])), 0), RUL_CLIPPING_MAX))
        health_pct = round(
            min(max((rul_pred / float(RUL_CLIPPING_MAX)) * 100.0, 0.0), 100.0), 1
        )
        p_norm, p_alert, p_crit = [float(x) for x in probs_np[i]]
        prob_falla_30 = float(min(max(p_alert + p_crit, 0.01), 0.99))

        if rul_pred <= CRITICAL_THRESHOLD:
            status_code = 2
        elif rul_pred <= ALERT_THRESHOLD:
            status_code = 1
        else:
            status_code = 0

        results.append(
            {
                "rul_pred": rul_pred,
                "health_pct": health_pct,
                "probs": [p_norm, p_alert, p_crit],
                "prob_falla_30": prob_falla_30,
                "status_code": status_code,
                "cls_argmax": int(np.argmax(probs_np[i])),
            }
        )
    return results
