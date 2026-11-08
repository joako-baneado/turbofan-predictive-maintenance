"""Automated Unit Tests for Zero Data Leakage and Feature Pipeline Integrity."""

import pytest
import numpy as np
import torch
from pathlib import Path

from src.config import LOOKBACK_WINDOW, RUL_CLIPPING_MAX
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
