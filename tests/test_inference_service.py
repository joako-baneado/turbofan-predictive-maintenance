"""Unit tests for app/services/inference_service.py using synthetic in-memory fixtures."""

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

from app.services.inference_service import (
    DEFAULT_SCENARIO_PARAMS,
    ENSEMBLE_KEY,
    MODEL_REGISTRY,
    SCENARIO_PRESETS,
    apply_scenario_perturbation,
    compute_scenario_wear_factor,
    get_flight_envelope_bounds,
    get_model_display_name,
    predict_batch,
)
from src.config import RAW_COLS, SETTING_COLS, USEFUL_SENSORS
from src.data_pipeline import build_three_feature_families, fit_zero_leakage_scaler


@pytest.fixture()
def synthetic_pipeline_bundle():
    """Create a synthetic raw engine DataFrame and frozen preprocessing bundle."""
    rng = np.random.default_rng(42)
    regimes = [
        (0.0, 0.0, 100.0),
        (10.0, 0.25, 100.0),
        (20.0, 0.70, 100.0),
        (25.0, 0.62, 60.0),
        (35.0, 0.84, 100.0),
        (42.0, 0.84, 100.0),
    ]
    rows = []
    for unit_id in (1, 2):
        for cycle in range(1, 41):
            s1, s2, s3 = regimes[cycle % len(regimes)]
            row = [unit_id, cycle, s1, s2, s3] + list(
                500.0 + cycle * 0.2 + rng.normal(0, 0.5, size=21)
            )
            rows.append(row)
    raw_df = pd.DataFrame(rows, columns=RAW_COLS)

    kmeans = KMeans(n_clusters=6, random_state=42, n_init=10).fit(
        raw_df[SETTING_COLS].to_numpy(dtype=np.float64)
    )
    feat_df, families = build_three_feature_families(raw_df, kmeans_regime=kmeans)
    feature_cols = (
        families["family_a_sensors"]
        + families["family_b_trends"]
        + families["family_c_settings"]
    )
    scaler = fit_zero_leakage_scaler(feat_df, feature_cols)
    sensor_signs = {col: 1 for col in USEFUL_SENSORS}
    sensor_stds = {col: 1.0 for col in USEFUL_SENSORS}

    preprocessing = {
        "scaler": scaler,
        "kmeans": kmeans,
        "feature_cols": feature_cols,
        "sensor_signs": sensor_signs,
    }
    engine_df = raw_df[raw_df["unit_id"] == 1].copy()
    return engine_df, preprocessing, sensor_stds


def test_apply_scenario_perturbation_shape_bounds_and_no_refit(
    synthetic_pipeline_bundle,
):
    engine_df, preprocessing, sensor_stds = synthetic_pipeline_bundle
    # Ensure integer-typed raw sensor columns (like s_17 in FD001) do not raise LossySetitemError
    engine_df["s_17"] = engine_df["s_17"].astype(np.int64)
    scaler_min_before = preprocessing["scaler"].data_min_.copy()
    scaler_max_before = preprocessing["scaler"].data_max_.copy()

    high_stress = {
        "unit_id": 1,
        "altitud": 35000,
        "mach": 0.84,
        "acelerador_tra": 100,
        "severidad_termica": "Ambiente Extremo (ISA +30°C)",
    }
    win = apply_scenario_perturbation(
        engine_df, high_stress, preprocessing, sensor_stds, step_offset=10
    )

    assert win.shape == (30, 46)
    assert win.dtype == np.float32
    assert not np.isnan(win).any()
    assert np.all(win >= 0.0) and np.all(win <= 1.0)
    # Zero data leakage: scaler parameters must remain untouched
    np.testing.assert_array_equal(preprocessing["scaler"].data_min_, scaler_min_before)
    np.testing.assert_array_equal(preprocessing["scaler"].data_max_, scaler_max_before)


def test_apply_scenario_perturbation_short_engine_edge_padding(
    synthetic_pipeline_bundle,
):
    engine_df, preprocessing, sensor_stds = synthetic_pipeline_bundle
    short_df = engine_df.iloc[:12].copy()
    win = apply_scenario_perturbation(
        short_df, DEFAULT_SCENARIO_PARAMS, preprocessing, sensor_stds
    )
    assert win.shape == (30, 46)
    assert not np.isnan(win).any()


def test_compute_scenario_wear_factor_monotonic():
    base = compute_scenario_wear_factor(DEFAULT_SCENARIO_PARAMS)
    severe = compute_scenario_wear_factor(
        {
            "altitud": 35000,
            "mach": 0.84,
            "acelerador_tra": 100,
            "severidad_termica": "Ambiente Extremo (ISA +30°C)",
        }
    )
    mild = compute_scenario_wear_factor(
        {
            "altitud": 38000,
            "mach": 0.68,
            "acelerador_tra": 75,
            "severidad_termica": "Clima Frío (ISA -10°C)",
        }
    )
    assert mild < base < severe


def test_scenario_presets_valid_and_ordered():
    assert len(SCENARIO_PRESETS) == 4
    wear_factors = []
    for preset in SCENARIO_PRESETS.values():
        assert {"altitud", "mach", "acelerador_tra", "severidad_termica"}.issubset(
            preset.keys()
        )
        wear_factors.append(compute_scenario_wear_factor(preset))

    # Conservative < Standard < High Thermal < Extreme Stress
    assert wear_factors[1] < wear_factors[0] < wear_factors[2] < wear_factors[3]


def test_flight_envelope_bounds_and_presets():
    for scenario in [DEFAULT_SCENARIO_PARAMS, *SCENARIO_PRESETS.values()]:
        alt = float(scenario["altitud"])
        assert 0.0 <= alt <= 42000.0
        bounds = get_flight_envelope_bounds(alt)
        mach_min, mach_max = bounds["mach"]
        tra_min, tra_max = bounds["acelerador_tra"]
        assert mach_min <= float(scenario["mach"]) <= mach_max
        assert tra_min <= float(scenario["acelerador_tra"]) <= tra_max

    # Sea-level static point from FD001 (0 ft, Mach 0.00, 100%) must be permitted
    sea_bounds = get_flight_envelope_bounds(0)
    assert sea_bounds["mach"] == (0.00, 0.25)
    assert sea_bounds["acelerador_tra"] == (60, 100)


def test_predict_batch_all_five_architectures(synthetic_pipeline_bundle):
    engine_df, preprocessing, sensor_stds = synthetic_pipeline_bundle
    win = apply_scenario_perturbation(
        engine_df, DEFAULT_SCENARIO_PARAMS, preprocessing, sensor_stds
    )
    batch = np.stack([win, win], axis=0)

    models = {}
    for key, (cls, _, _) in MODEL_REGISTRY.items():
        if key == "MLP":
            m = cls(input_dim=30 * 46)
        else:
            m = cls(input_dim=46)
        m.eval()
        models[key] = m

    artifacts = {"models": models, "preprocessing": preprocessing}

    for key in MODEL_REGISTRY:
        preds = predict_batch(batch, key, artifacts)
        assert len(preds) == 2
        for res in preds:
            assert 0 <= res["rul_pred"] <= 125
            assert 0.0 <= res["health_pct"] <= 100.0
            assert 0.01 <= res["prob_falla_30"] <= 0.99
            assert len(res["probs"]) == 3
            assert pytest.approx(sum(res["probs"]), abs=1e-5) == 1.0
            assert res["status_code"] in (0, 1, 2)
            assert res["cls_argmax"] in (0, 1, 2)


def test_predict_batch_ensemble(synthetic_pipeline_bundle):
    engine_df, preprocessing, sensor_stds = synthetic_pipeline_bundle
    win = apply_scenario_perturbation(
        engine_df, DEFAULT_SCENARIO_PARAMS, preprocessing, sensor_stds
    )
    batch = np.stack([win, win], axis=0)

    models = {}
    for key, (cls, _, _) in MODEL_REGISTRY.items():
        m = cls(input_dim=30 * 46) if key == "MLP" else cls(input_dim=46)
        m.eval()
        models[key] = m

    artifacts = {"models": models, "preprocessing": preprocessing}
    preds = predict_batch(batch, ENSEMBLE_KEY, artifacts)
    assert len(preds) == 2
    assert "Ensamble" in get_model_display_name(ENSEMBLE_KEY)
    for res in preds:
        assert 0 <= res["rul_pred"] <= 125
        assert 0.0 <= res["health_pct"] <= 100.0
        assert 0.01 <= res["prob_falla_30"] <= 0.99
        assert len(res["probs"]) == 3
        assert pytest.approx(sum(res["probs"]), abs=1e-5) == 1.0
        assert res["status_code"] in (0, 1, 2)
        assert res["cls_argmax"] in (0, 1, 2)
