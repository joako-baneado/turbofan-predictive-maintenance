"""Global Configuration and Constants for NASA C-MAPSS Predictive Maintenance.

Defines dataset schemas, feature families, temporal window hyper-parameters,
target classification thresholds, and reproducible random seeds.
"""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Column names according to NASA C-MAPSS specification (26 raw columns)
INDEX_COLS = ["unit_id", "time_cycles"]
SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
RAW_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Sensors with non-zero variance in FD001 (14 informative sensors)
# Constant sensors dropped: s_1, s_5, s_6, s_10, s_16, s_18, s_19
USEFUL_SENSORS = [
    "s_2", "s_3", "s_4", "s_7", "s_8", "s_9",
    "s_11", "s_12", "s_13", "s_14", "s_15", "s_17",
    "s_20", "s_21"
]

# Physical categorization of useful sensors for reporting & UI
SENSOR_CATEGORIES = {
    "temperature": ["s_2", "s_3", "s_4", "s_11", "s_15", "s_17"],
    "pressure": ["s_7", "s_8", "s_12", "s_13"],
    "speed_rpm": ["s_9", "s_14"],
    "flow_bleed": ["s_20", "s_21"]
}

# Temporal window lookback (strictly 30 cycles per rubric)
LOOKBACK_WINDOW = 30

# Maximum piecewise linear RUL threshold (standard PHM benchmark clipping)
RUL_CLIPPING_MAX = 125

# Classification thresholds (cycles to failure)
# Class 0: Normal  (RUL > 30)
# Class 1: Alerta  (10 < RUL <= 30)
# Class 2: Crítico (RUL <= 10)
ALERT_THRESHOLD = 30
CRITICAL_THRESHOLD = 10

CLASS_NAMES = ["Normal", "Alerta", "Crítico"]

# Random seeds for absolute reproducibility
RANDOM_SEED = 42

# Training hyper-parameters default
DEFAULT_TRAIN_PARAMS = {
    "batch_size": 64,
    "epochs": 40,
    "lr_adam": 1e-3,
    "lr_sgd": 1e-2,
    "momentum_sgd": 0.9,
    "weight_decay": 1e-4,  # L2 regularization
    "dropout": 0.2,
    "val_split_ratio": 0.2,
    "loss_reg_weight": 1.0,
    "loss_cls_weight": 0.5
}
