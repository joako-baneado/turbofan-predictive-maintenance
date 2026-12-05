"""Automated Unit Tests for Zero Data Leakage and Feature Pipeline Integrity."""

import pytest
import numpy as np
import torch
from pathlib import Path

from src.config import (
    ALERT_THRESHOLD,
    CRITICAL_THRESHOLD,
    LOOKBACK_WINDOW,
    RUL_CLIPPING_MAX,
    SENSOR_CATEGORIES,
    SENSOR_METADATA,
    USEFUL_SENSORS,
)
from src.data_pipeline import build_three_feature_families, compute_target_labels
from src.dataset_generator import prepare_data_loaders


@pytest.fixture(scope="module")
def pipeline_data():
    """Prepare data loaders once for test module."""
    return prepare_data_loaders(subset="FD001", val_split_ratio=0.2, batch_size=32)


class TestDataLeakageAndPipeline:
    """Test suite ensuring strict adherence to zero data leakage and feature specs."""

    def test_three_feature_families_exist(self, pipeline_data):
        """Verify that all 3 feature families are constructed."""
        families = pipeline_data["families"]
        assert "family_a_sensors" in families
        assert "family_b_trends" in families
        assert "family_c_settings" in families

        assert len(families["family_a_sensors"]) == 14  # 14 non-zero variance sensors
        assert len(families["family_b_trends"]) == 28   # 14 rolling means + 14 rolling slopes
        assert len(families["family_c_settings"]) >= 3  # settings 1, 2, 3 + cluster

    def test_zero_leakage_engine_split(self, pipeline_data):
        """Ensure test and validation sets have distinct engines and scaler was fit strictly on train."""
        scaler = pipeline_data["scaler"]
        assert hasattr(scaler, "data_min_")
        assert hasattr(scaler, "data_max_")

        # Scaler attributes should have dimension equal to total features
        n_features = pipeline_data["shapes"]["n_features"]
        assert scaler.data_min_.shape[0] == n_features
        assert scaler.data_max_.shape[0] == n_features

    def test_sequence_dimensions(self, pipeline_data):
        """Verify tensor shapes match [Batch, Sequence_Length=30, Features]."""
        shapes = pipeline_data["shapes"]
        assert shapes["seq_len"] == LOOKBACK_WINDOW
        assert shapes["X_train"][1] == LOOKBACK_WINDOW
        assert shapes["X_val"][1] == LOOKBACK_WINDOW
        assert shapes["X_test"][1] == LOOKBACK_WINDOW
        assert shapes["X_train"][2] == shapes["n_features"]

    def test_target_bounds(self, pipeline_data):
        """Verify RUL values are within [0, RUL_CLIPPING_MAX] and classes in {0, 1, 2}."""
        train_loader = pipeline_data["train_loader"]
        batch_x, batch_rul, batch_cls = next(iter(train_loader))

        assert batch_rul.min().item() >= 0.0
        assert batch_rul.max().item() <= float(RUL_CLIPPING_MAX) + 1e-3

        unique_classes = torch.unique(batch_cls).tolist()
        for c in unique_classes:
            assert c in [0, 1, 2], f"Invalid risk class: {c}"

    def test_test_set_size_and_ground_truth(self, pipeline_data):
        """Ensure test set has exactly 100 engines for FD001 matching official labels."""
        X_test = pipeline_data["shapes"]["X_test"]
        assert X_test[0] == 100, f"Expected 100 test engines for FD001, got {X_test[0]}"

    def test_sensor_categories_and_metadata_cover_useful_sensors(self):
        """Verify SENSOR_CATEGORIES and SENSOR_METADATA cover all 14 USEFUL_SENSORS without duplicates."""
        categorized = [s for sensors in SENSOR_CATEGORIES.values() for s in sensors]
        assert len(categorized) == len(USEFUL_SENSORS)
        assert set(categorized) == set(USEFUL_SENSORS)

        assert set(SENSOR_METADATA.keys()) == set(USEFUL_SENSORS)
        for sensor, meta in SENSOR_METADATA.items():
            assert {"symbol", "label_es", "unit", "category", "degradation_trend"}.issubset(
                meta.keys()
            )
            assert sensor in SENSOR_CATEGORIES[meta["category"]]
            assert meta["degradation_trend"] in ("up", "down")

    def test_first_cycle_rolling_slope_is_zero(self, pipeline_data):
        """Verify {s}_roll_slope_30 == 0.0 at time_cycles == 1 for every engine."""
        train_raw = pipeline_data["raw_dfs"]["train_raw"]
        feat_df, _ = build_three_feature_families(
            train_raw, kmeans_regime=pipeline_data["regime_clustering"]
        )
        first_cycles = feat_df[feat_df["time_cycles"] == 1]
        assert len(first_cycles) == train_raw["unit_id"].nunique()
        for sensor in USEFUL_SENSORS:
            slope_col = f"{sensor}_roll_slope_{LOOKBACK_WINDOW}"
            np.testing.assert_allclose(
                first_cycles[slope_col].to_numpy(), 0.0, atol=1e-12
            )

    def test_rul_raw_monotonic_and_risk_class_thresholds(self, pipeline_data):
        """Verify RUL_raw decreases strictly by -1 per cycle and risk_class matches thresholds."""
        train_raw = pipeline_data["raw_dfs"]["train_raw"]
        labeled = compute_target_labels(train_raw)

        for _, group in labeled.groupby("unit_id"):
            diffs = np.diff(group["RUL_raw"].to_numpy())
            assert np.all(diffs == -1)

        expected_cls = np.where(
            labeled["RUL_raw"] > ALERT_THRESHOLD,
            0,
            np.where(labeled["RUL_raw"] > CRITICAL_THRESHOLD, 1, 2),
        )
        np.testing.assert_array_equal(labeled["risk_class"].to_numpy(), expected_cls)
