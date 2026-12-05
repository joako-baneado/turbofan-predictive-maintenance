"""Data Pipeline and Feature Engineering for NASA C-MAPSS.

Extracts three feature families (normalized sensors, temporal trends, and operational settings)
with strict zero-leakage guarantees, and computes multi-task targets (RUL and 3-class risk).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    ALERT_THRESHOLD,
    CRITICAL_THRESHOLD,
    INDEX_COLS,
    LOOKBACK_WINDOW,
    RAW_COLS,
    RAW_DATA_DIR,
    RUL_CLIPPING_MAX,
    SETTING_COLS,
    USEFUL_SENSORS,
)


def load_raw_subset(
    subset: str = "FD001", data_dir: Path = RAW_DATA_DIR
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and ground-truth RUL files for a given C-MAPSS subset.

    Args:
        subset: Name of subset ('FD001', 'FD002', etc.).
        data_dir: Path to directory containing the raw text files.

    Returns:
        Tuple of (train_df, test_df, rul_test_df).
    """
    train_path = data_dir / f"train_{subset}.txt"
    test_path = data_dir / f"test_{subset}.txt"
    rul_path = data_dir / f"RUL_{subset}.txt"

    if not train_path.exists() or not test_path.exists() or not rul_path.exists():
        raise FileNotFoundError(
            f"Missing files for {subset} in {data_dir}. Run download_cmapss.py first."
        )

    # C-MAPSS files are space-delimited with trailing whitespaces
    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=RAW_COLS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=RAW_COLS)
    rul_test_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL_true"])

    return train_df, test_df, rul_test_df


def compute_target_labels(
    df: pd.DataFrame, clip_max: int = RUL_CLIPPING_MAX
) -> pd.DataFrame:
    """Compute run-to-failure continuous RUL and 3-class failure risk labels.

    Args:
        df: DataFrame with unit_id and time_cycles columns.
        clip_max: Upper clipping threshold for piecewise linear RUL model.

    Returns:
        DataFrame with added 'RUL_raw', 'RUL', and 'risk_class' columns.
    """
    df_out = df.copy()
    max_cycles = df_out.groupby("unit_id")["time_cycles"].transform("max")
    df_out["RUL_raw"] = max_cycles - df_out["time_cycles"]
    df_out["RUL"] = df_out["RUL_raw"].clip(upper=clip_max)

    # Classification labels:
    # 0 = Normal  (RUL > 30)
    # 1 = Alerta  (10 < RUL <= 30)
    # 2 = Crítico (RUL <= 10)
    conditions = [
        df_out["RUL_raw"] > ALERT_THRESHOLD,
        (df_out["RUL_raw"] <= ALERT_THRESHOLD) & (df_out["RUL_raw"] > CRITICAL_THRESHOLD),
        df_out["RUL_raw"] <= CRITICAL_THRESHOLD,
    ]
    choices = [0, 1, 2]
    df_out["risk_class"] = np.select(conditions, choices, default=0).astype(int)

    return df_out


def train_operational_clustering(
    df_fd002: pd.DataFrame, n_clusters: int = 6
) -> KMeans:
    """Fit a KMeans clustering model on FD002 flight regimes (Requirement: 2 datasets).

    Args:
        df_fd002: Secondary dataset with multi-condition operational settings.
        n_clusters: Number of operating flight condition clusters.

    Returns:
        Fitted KMeans model.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(df_fd002[SETTING_COLS].to_numpy(dtype=np.float64))
    return kmeans


def build_three_feature_families(
    df: pd.DataFrame,
    kmeans_regime: Optional[KMeans] = None,
    sensors: List[str] = USEFUL_SENSORS,
    window_size: int = LOOKBACK_WINDOW,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Construct the 3 feature families required by the UPC rubric:
      - Family A: Useful normalized physical sensors (temperatures, pressures, speeds).
      - Family B: Temporal dynamics (rolling mean and rolling slope over backward window).
      - Family C: Operational flight settings and operating regime cluster.

    Args:
        df: Input DataFrame.
        kmeans_regime: Pre-trained KMeans model from secondary dataset (FD002).
        sensors: List of active sensors with non-zero variance.
        window_size: Backward window size (30 cycles).

    Returns:
        Tuple of (enriched_df, feature_families_dict).
    """
    df_out = df.copy()
    family_a = list(sensors)
    family_b = []
    family_c = list(SETTING_COLS)

    # Family B: Temporal Dynamics (Rolling statistics computed strictly per engine)
    for s in sensors:
        mean_col = f"{s}_roll_mean_{window_size}"
        slope_col = f"{s}_roll_slope_{window_size}"

        # Rolling mean backwards (min_periods=1 ensures no NaNs at beginning of engine life)
        df_out[mean_col] = df_out.groupby("unit_id")[s].transform(
            lambda x: x.rolling(window_size, min_periods=1).mean()
        )
        # Relative rate of change / slope trend over window
        df_out[slope_col] = df_out[s] - df_out[mean_col]

        family_b.extend([mean_col, slope_col])

    # Family C: Operating Regime Cluster
    if kmeans_regime is not None:
        cluster_col = "operating_regime_cluster"
        df_out[cluster_col] = kmeans_regime.predict(
            df_out[SETTING_COLS].to_numpy(dtype=np.float64)
        )
        family_c.append(cluster_col)

    feature_families = {
        "family_a_sensors": family_a,
        "family_b_trends": family_b,
        "family_c_settings": family_c,
    }

    return df_out, feature_families


def fit_zero_leakage_scaler(
    train_df: pd.DataFrame, feature_cols: List[str]
) -> MinMaxScaler:
    """Fit a MinMaxScaler strictly on training data to prevent data leakage.

    Args:
        train_df: Training DataFrame only.
        feature_cols: List of numerical features to scale.

    Returns:
        Fitted MinMaxScaler.
    """
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(train_df[feature_cols])
    return scaler


def transform_features(
    df: pd.DataFrame, scaler: MinMaxScaler, feature_cols: List[str]
) -> pd.DataFrame:
    """Transform features using a pre-fitted scaler.

    Args:
        df: Input DataFrame to transform.
        scaler: Pre-fitted scaler on training data.
        feature_cols: Features to scale.

    Returns:
        DataFrame with scaled numerical features.
    """
    df_out = df.copy()
    df_out[feature_cols] = scaler.transform(df_out[feature_cols])
    return df_out
