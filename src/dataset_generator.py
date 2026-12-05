"""Temporal Sequence Generator and PyTorch Dataset Pipeline.

Constructs 30-cycle temporal window tensors [N, 30, Features] for recurrent,
convolucional, and attention architectures, and 2D tabular projections for MLP.
Strictly ensures zero data leakage across engine-level splits.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import (
    ALERT_THRESHOLD,
    CRITICAL_THRESHOLD,
    DEFAULT_TRAIN_PARAMS,
    LOOKBACK_WINDOW,
    RANDOM_SEED,
    RUL_CLIPPING_MAX,
)
from src.data_pipeline import (
    build_three_feature_families,
    compute_target_labels,
    fit_zero_leakage_scaler,
    load_raw_subset,
    train_operational_clustering,
    transform_features,
)


class TurbofanSequenceDataset(Dataset):
    """PyTorch Dataset yielding 3D temporal windows and dual-head targets."""

    def __init__(
        self,
        sequences: np.ndarray,
        rul_targets: np.ndarray,
        cls_targets: np.ndarray,
        unit_ids: Optional[np.ndarray] = None,
    ):
        """Args:
            sequences: Array of shape [N, sequence_length, num_features].
            rul_targets: Array of continuous RUL values [N, 1].
            cls_targets: Array of integer risk classes [N].
            unit_ids: Array of corresponding engine unit IDs [N].
        """
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.rul_targets = torch.tensor(rul_targets, dtype=torch.float32)
        self.cls_targets = torch.tensor(cls_targets, dtype=torch.long)
        self.unit_ids = unit_ids

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.rul_targets[idx], self.cls_targets[idx]


def generate_train_val_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    window_size: int = LOOKBACK_WINDOW,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract rolling temporal sequences [N, window_size, features] for run-to-failure engines.

    Args:
        df: Enriched and scaled DataFrame containing labels.
        feature_cols: Features to include in the sequence.
        window_size: Sequence lookback length (30).

    Returns:
        Tuple of (X_sequences, y_rul, y_cls, unit_ids).
    """
    seq_list = []
    rul_list = []
    cls_list = []
    unit_list = []

    for unit_id, group in df.groupby("unit_id"):
        features = group[feature_cols].values
        ruls = group["RUL"].values
        classes = group["risk_class"].values
        n_cycles = len(group)

        if n_cycles < window_size:
            # Zero/first-value left-pad if engine lifetime is shorter than window
            pad_len = window_size - n_cycles
            pad_feats = np.repeat(features[:1], pad_len, axis=0)
            full_feats = np.vstack([pad_feats, features])
            seq_list.append(full_feats)
            rul_list.append(ruls[-1])
            cls_list.append(classes[-1])
            unit_list.append(unit_id)
            continue

        for i in range(window_size, n_cycles + 1):
            seq = features[i - window_size : i]
            seq_list.append(seq)
            rul_list.append(ruls[i - 1])
            cls_list.append(classes[i - 1])
            unit_list.append(unit_id)

    X = np.array(seq_list, dtype=np.float32)
    y_rul = np.array(rul_list, dtype=np.float32).reshape(-1, 1)
    y_cls = np.array(cls_list, dtype=np.int64)
    units = np.array(unit_list, dtype=np.int32)

    return X, y_rul, y_cls, units


def generate_test_sequences(
    df_test: pd.DataFrame,
    rul_test_df: pd.DataFrame,
    feature_cols: List[str],
    window_size: int = LOOKBACK_WINDOW,
    clip_max: int = RUL_CLIPPING_MAX,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract the final temporal window for each test engine paired with true RUL.

    Args:
        df_test: Scaled test DataFrame.
        rul_test_df: Ground truth RUL values for each test engine.
        feature_cols: List of feature column names.
        window_size: Temporal lookback window.
        clip_max: Clipping limit for ground truth RUL.

    Returns:
        Tuple of (X_test, y_rul_test, y_cls_test, unit_ids).
    """
    seq_list = []
    rul_list = []
    cls_list = []
    unit_list = []

    test_units = sorted(df_test["unit_id"].unique())

    for idx, unit_id in enumerate(test_units):
        group = df_test[df_test["unit_id"] == unit_id]
        features = group[feature_cols].values
        n_cycles = len(group)

        # Ground truth RUL from official NASA test label file
        true_rul_val = float(rul_test_df.iloc[idx, 0])
        clipped_rul = min(true_rul_val, clip_max)

        # Assign risk class based on true RUL
        if true_rul_val > ALERT_THRESHOLD:
            risk_class = 0
        elif true_rul_val > CRITICAL_THRESHOLD:
            risk_class = 1
        else:
            risk_class = 2

        if n_cycles < window_size:
            pad_len = window_size - n_cycles
            pad_feats = np.repeat(features[:1], pad_len, axis=0)
            seq = np.vstack([pad_feats, features])
        else:
            seq = features[-window_size:]

        seq_list.append(seq)
        rul_list.append(clipped_rul)
        cls_list.append(risk_class)
        unit_list.append(unit_id)

    X_test = np.array(seq_list, dtype=np.float32)
    y_rul_test = np.array(rul_list, dtype=np.float32).reshape(-1, 1)
    y_cls_test = np.array(cls_list, dtype=np.int64)
    units = np.array(unit_list, dtype=np.int32)

    return X_test, y_rul_test, y_cls_test, units


def prepare_data_loaders(
    subset: str = "FD001",
    val_split_ratio: float = 0.2,
    batch_size: int = DEFAULT_TRAIN_PARAMS["batch_size"],
    random_seed: int = RANDOM_SEED,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
) -> Dict[str, object]:
    """Execute end-to-end data pipeline with zero-leakage guarantee.

    Loads FD001 (and FD002 for regime clustering), extracts 3 feature families,
    splits engines chronologically/by unit, fits scaler on train only, and produces
    PyTorch DataLoaders.

    Returns:
        Dictionary with data loaders, shapes, feature lists, and fitted scaler.
    """
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    # 1. Load primary subset (FD001) and secondary subset (FD002) for regime clustering
    train_raw, test_raw, rul_test_raw = load_raw_subset(subset=subset)
    train_fd002, _, _ = load_raw_subset(subset="FD002")

    # 2. Fit clustering on secondary dataset (Requirement: 2 datasets)
    regime_clustering = train_operational_clustering(train_fd002, n_clusters=6)

    # 3. Compute continuous RUL and risk classes on train
    train_labeled = compute_target_labels(train_raw)

    # 4. Extract 3 feature families on train and test
    train_features_df, families = build_three_feature_families(
        train_labeled, kmeans_regime=regime_clustering
    )
    test_features_df, _ = build_three_feature_families(
        test_raw, kmeans_regime=regime_clustering
    )

    all_features = (
        families["family_a_sensors"]
        + families["family_b_trends"]
        + families["family_c_settings"]
    )

    # 5. Engine-level split (80% train engines, 20% validation engines)
    all_units = train_features_df["unit_id"].unique()
    np.random.shuffle(all_units)
    split_idx = int(len(all_units) * (1.0 - val_split_ratio))
    train_units = all_units[:split_idx]
    val_units = all_units[split_idx:]

    train_df = train_features_df[train_features_df["unit_id"].isin(train_units)].copy()
    val_df = train_features_df[train_features_df["unit_id"].isin(val_units)].copy()

    # 6. Fit scaler STRICTLY on train engines (Zero Data Leakage)
    scaler = fit_zero_leakage_scaler(train_df, all_features)

    train_scaled = transform_features(train_df, scaler, all_features)
    val_scaled = transform_features(val_df, scaler, all_features)
    test_scaled = transform_features(test_features_df, scaler, all_features)

    # 7. Generate sequences
    X_train, y_rul_train, y_cls_train, _ = generate_train_val_sequences(
        train_scaled, all_features
    )
    X_val, y_rul_val, y_cls_val, _ = generate_train_val_sequences(
        val_scaled, all_features
    )
    X_test, y_rul_test, y_cls_test, test_engine_ids = generate_test_sequences(
        test_scaled, rul_test_raw, all_features
    )

    # 8. Create PyTorch datasets and loaders
    train_dataset = TurbofanSequenceDataset(X_train, y_rul_train, y_cls_train)
    val_dataset = TurbofanSequenceDataset(X_val, y_rul_val, y_cls_val)
    test_dataset = TurbofanSequenceDataset(X_test, y_rul_test, y_cls_test, unit_ids=test_engine_ids)

    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    loader_kwargs = {"num_workers": num_workers, "pin_memory": use_pin_memory}
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, **loader_kwargs
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, **loader_kwargs
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "scaler": scaler,
        "feature_cols": all_features,
        "families": families,
        "regime_clustering": regime_clustering,
        "raw_dfs": {
            "train_raw": train_raw,
            "test_raw": test_raw,
            "rul_test_raw": rul_test_raw,
            "train_fd002": train_fd002,
        },
        "shapes": {
            "X_train": X_train.shape,
            "X_val": X_val.shape,
            "X_test": X_test.shape,
            "n_features": len(all_features),
            "seq_len": LOOKBACK_WINDOW,
        },
    }
