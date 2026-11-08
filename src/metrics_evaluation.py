"""Evaluation Metrics and Comparative Benchmarking for Turbofan Prognostics.

Computes RMSE, MAE, R2, NASA PHM Asymmetric Score, Accuracy, Macro F1-score,
and Confusion Matrix for both continuous RUL and 3-class risk classification.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
import torch
import torch.nn as nn

from src.config import CLASS_NAMES


def compute_nasa_phm_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the official NASA PHM Challenge asymmetric penalty score.

    Penalizes late predictions (where y_pred > y_true, causing unexpected in-flight failure)
    more heavily than early predictions (safe maintenance inspection).

    Score = sum( exp(-d/13) - 1 ) for d < 0, and sum( exp(d/10) - 1 ) for d >= 0,
    where d = y_pred - y_true.
    """
    d = (y_pred - y_true).flatten()
    scores = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(scores))


def evaluate_model_performance(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, object]:
    """Evaluate a trained PyTorch model across all mandatory UPC metrics.

    Args:
        model: Trained model (MLP, LSTM, GRU, Conv1D, Transformer).
        data_loader: Evaluation DataLoader (validation or test).
        device: Device torch.device('cuda' or 'cpu').

    Returns:
        Dict with numerical metrics, predictions, and confusion matrix.
    """
    model.eval()
    model.to(device)

    all_rul_true = []
    all_rul_pred = []
    all_cls_true = []
    all_cls_pred = []
    all_cls_probs = []

    with torch.no_grad():
        for x_b, y_rul_b, y_cls_b in data_loader:
            x_b = x_b.to(device)
            rul_pred, cls_logits = model(x_b)

            probs = torch.softmax(cls_logits, dim=-1)
            preds_cls = torch.argmax(probs, dim=-1)

            all_rul_true.append(y_rul_b.cpu().numpy().flatten())
            all_rul_pred.append(rul_pred.cpu().numpy().flatten())
            all_cls_true.append(y_cls_b.cpu().numpy().flatten())
            all_cls_pred.append(preds_cls.cpu().numpy().flatten())
            all_cls_probs.append(probs.cpu().numpy())

    y_rul_true = np.concatenate(all_rul_true)
    y_rul_pred = np.concatenate(all_rul_pred)
    y_cls_true = np.concatenate(all_cls_true)
    y_cls_pred = np.concatenate(all_cls_pred)
    y_cls_probs = np.vstack(all_cls_probs)

    # Continuous RUL Metrics
    rmse = float(np.sqrt(mean_squared_error(y_rul_true, y_rul_pred)))
    mae = float(mean_absolute_error(y_rul_true, y_rul_pred))
    r2 = float(r2_score(y_rul_true, y_rul_pred))
    nasa_score = compute_nasa_phm_score(y_rul_true, y_rul_pred)

    # 3-Class Risk Classification Metrics
    accuracy = float(accuracy_score(y_cls_true, y_cls_pred))
    f1_macro = float(f1_score(y_cls_true, y_cls_pred, average="macro", zero_division=0))
    conf_matrix = confusion_matrix(y_cls_true, y_cls_pred, labels=[0, 1, 2])

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "nasa_score": nasa_score,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "confusion_matrix": conf_matrix,
        "predictions": {
            "y_rul_true": y_rul_true,
            "y_rul_pred": y_rul_pred,
            "y_cls_true": y_cls_true,
            "y_cls_pred": y_cls_pred,
            "y_cls_probs": y_cls_probs,
        },
    }


def build_comparison_dataframe(
    benchmark_results: Dict[str, Dict[str, object]]
) -> pd.DataFrame:
    """Consolidate multiple model evaluations into an executive comparison DataFrame.

    Args:
        benchmark_results: Dict mapping model names to their evaluation dicts.

    Returns:
        Formatted summary DataFrame.
    """
    rows = []
    for name, res in benchmark_results.items():
        rows.append(
            {
                "Modelo": name,
                "RMSE (Ciclos)": round(res["rmse"], 2),
                "MAE (Ciclos)": round(res["mae"], 2),
                "R2 Score": round(res["r2"], 3),
                "F1-Score Macro": round(res["f1_macro"], 4),
                "Exactitud (Accuracy)": round(res["accuracy"], 4),
                "NASA PHM Score": round(res["nasa_score"], 1),
                "Tiempo Entrenamiento (s)": round(res.get("training_time", 0.0), 1),
            }
        )
    return pd.DataFrame(rows).sort_values("RMSE (Ciclos)")
