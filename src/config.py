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
    "temperature": ["s_2", "s_3", "s_4", "s_17"],
    "pressure": ["s_7", "s_11", "s_12"],
    "speed_rpm": ["s_8", "s_9", "s_13", "s_14"],
    "flow_bleed": ["s_15", "s_20", "s_21"],
}

# Canonical metadata for all 14 useful sensors (shared by notebook, reports, and UI)
SENSOR_METADATA = {
    "s_2": {
        "symbol": "T24",
        "label_es": "Temperatura salida LPC",
        "unit": "°R",
        "category": "temperature",
        "degradation_trend": "up",
    },
    "s_3": {
        "symbol": "T30",
        "label_es": "Temperatura salida HPC",
        "unit": "°R",
        "category": "temperature",
        "degradation_trend": "up",
    },
    "s_4": {
        "symbol": "T50",
        "label_es": "Temperatura salida LPT",
        "unit": "°R",
        "category": "temperature",
        "degradation_trend": "up",
    },
    "s_7": {
        "symbol": "P30",
        "label_es": "Presión total salida HPC",
        "unit": "psia",
        "category": "pressure",
        "degradation_trend": "down",
    },
    "s_8": {
        "symbol": "Nf",
        "label_es": "Velocidad física del fan",
        "unit": "rpm",
        "category": "speed_rpm",
        "degradation_trend": "up",
    },
    "s_9": {
        "symbol": "Nc",
        "label_es": "Velocidad física del núcleo",
        "unit": "rpm",
        "category": "speed_rpm",
        "degradation_trend": "up",
    },
    "s_11": {
        "symbol": "Ps30",
        "label_es": "Presión estática salida HPC",
        "unit": "psia",
        "category": "pressure",
        "degradation_trend": "up",
    },
    "s_12": {
        "symbol": "phi",
        "label_es": "Relación flujo combustible / Ps30",
        "unit": "pps/psi",
        "category": "pressure",
        "degradation_trend": "down",
    },
    "s_13": {
        "symbol": "NRf",
        "label_es": "Velocidad corregida del fan",
        "unit": "rpm",
        "category": "speed_rpm",
        "degradation_trend": "up",
    },
    "s_14": {
        "symbol": "NRc",
        "label_es": "Velocidad corregida del núcleo",
        "unit": "rpm",
        "category": "speed_rpm",
        "degradation_trend": "up",
    },
    "s_15": {
        "symbol": "BPR",
        "label_es": "Relación de derivación (Bypass)",
        "unit": "adim.",
        "category": "flow_bleed",
        "degradation_trend": "up",
    },
    "s_17": {
        "symbol": "htBleed",
        "label_es": "Entalpía de purga",
        "unit": "adim.",
        "category": "temperature",
        "degradation_trend": "up",
    },
    "s_20": {
        "symbol": "W31",
        "label_es": "Flujo aire enfriamiento HPT",
        "unit": "lbm/s",
        "category": "flow_bleed",
        "degradation_trend": "down",
    },
    "s_21": {
        "symbol": "W32",
        "label_es": "Flujo aire enfriamiento LPT",
        "unit": "lbm/s",
        "category": "flow_bleed",
        "degradation_trend": "down",
    },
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

# Shared visual health & risk thresholds aligned with model thresholds
HEALTH_CRITICAL_PCT = round((CRITICAL_THRESHOLD / RUL_CLIPPING_MAX) * 100.0, 1)
HEALTH_ALERT_PCT = round((ALERT_THRESHOLD / RUL_CLIPPING_MAX) * 100.0, 1)
RISK_CRITICAL_THRESHOLD = 0.70
RISK_ALERT_THRESHOLD = 0.50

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
    "loss_cls_weight": 30.0,
    "class_weights": [1.0, 2.0, 3.0],
    "grad_clip_norm": 1.0,
}
