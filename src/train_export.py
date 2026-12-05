"""Offline Training and Artifact Export CLI for FD001 Turbofan Models.

Trains Dual-Head architectures (DeepMLP, LSTM, GRU, Conv1D, MiniTransformer)
strictly without data leakage and exports .pt checkpoints plus the frozen
preprocessing bundle (MinMaxScaler, KMeans, feature_cols, sensor_signs).
"""

import argparse
import copy
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn

from src.config import (
    ALERT_THRESHOLD,
    DEFAULT_TRAIN_PARAMS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    USEFUL_SENSORS,
)
from src.data_pipeline import compute_target_labels
from src.dataset_generator import prepare_data_loaders
from src.metrics_evaluation import evaluate_model_performance
from src.models_mlp import DeepMLP
from src.models_optional import Conv1DModel, MiniTransformerModel
from src.models_recurrent import GRUModel, LSTMAttentionModel, LSTMModel


def compute_sensor_degradation_signs(train_raw_df) -> Dict[str, int]:
    """Compute empirical degradation direction (+1 increases, -1 decreases with wear) per sensor."""
    labeled = compute_target_labels(train_raw_df)
    signs: Dict[str, int] = {}
    for sensor in USEFUL_SENSORS:
        corr = float(labeled[sensor].corr(labeled["RUL"]))
        # Negative correlation with RUL means sensor rises as engine degrades (+1)
        signs[sensor] = 1 if (np.isnan(corr) or corr <= 0.0) else -1
    return signs


def build_model_specs(n_features: int, seq_len: int) -> Dict[str, Tuple[type, dict, str]]:
    """Return registry of model classes, constructor kwargs, and checkpoint filenames."""
    return {
        "MLP": (
            DeepMLP,
            {
                "input_dim": seq_len * n_features,
                "hidden_dims": (256, 128, 64, 32),
                "dropout": 0.2,
                "use_dropout": True,
                "num_classes": 3,
            },
            "mlp_fd001.pt",
        ),
        "LSTM": (
            LSTMModel,
            {
                "input_dim": n_features,
                "hidden_dim": 64,
                "num_layers": 2,
                "dropout": 0.2,
                "num_classes": 3,
            },
            "lstm_fd001.pt",
        ),
        "LSTMAttention": (
            LSTMAttentionModel,
            {
                "input_dim": n_features,
                "hidden_dim": 128,
                "num_layers": 2,
                "dropout": 0.25,
                "num_classes": 3,
            },
            "lstm_attention_fd001.pt",
        ),
        "GRU": (
            GRUModel,
            {
                "input_dim": n_features,
                "hidden_dim": 64,
                "num_layers": 2,
                "dropout": 0.2,
                "num_classes": 3,
            },
            "gru_fd001.pt",
        ),
        "Conv1D": (
            Conv1DModel,
            {
                "input_dim": n_features,
                "num_filters": 64,
                "kernel_size": 3,
                "dropout": 0.2,
                "num_classes": 3,
            },
            "conv1d_fd001.pt",
        ),
        "MiniTransformer": (
            MiniTransformerModel,
            {
                "input_dim": n_features,
                "d_model": 64,
                "nhead": 4,
                "num_layers": 2,
                "dim_feedforward": 128,
                "dropout": 0.2,
                "num_classes": 3,
            },
            "transformer_fd001.pt",
        ),
    }


def _compute_dual_head_loss(
    model: nn.Module,
    rul_pred: torch.Tensor,
    cls_logits: torch.Tensor,
    y_rul_batch: torch.Tensor,
    y_cls_batch: torch.Tensor,
    mse_loss_fn: nn.Module,
    ce_loss_fn: nn.Module,
    cls_weight: float,
    asymmetric_phm_weight: float = 0.0,
) -> torch.Tensor:
    """Compute Dual-Head regression + classification loss with optional late-prediction penalty."""
    loss = mse_loss_fn(rul_pred, y_rul_batch) + cls_weight * ce_loss_fn(
        cls_logits, y_cls_batch
    )
    if asymmetric_phm_weight > 0.0:
        late_mask = (y_rul_batch <= float(ALERT_THRESHOLD)) & (rul_pred > y_rul_batch)
        late_err = torch.where(
            late_mask, rul_pred - y_rul_batch, torch.zeros_like(rul_pred)
        )
        loss = loss + asymmetric_phm_weight * torch.mean(late_err**2)
    if hasattr(model, "compute_l2_loss"):
        loss = loss + model.compute_l2_loss()
    return loss


def train_single_model(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int,
    lr: float,
    device: torch.device,
    cls_weight: float = DEFAULT_TRAIN_PARAMS["loss_cls_weight"],
    weight_decay: float = DEFAULT_TRAIN_PARAMS["weight_decay"],
    grad_clip_norm: float = DEFAULT_TRAIN_PARAMS["grad_clip_norm"],
    patience: int = 12,
    scheduler_type: str = "plateau",
    asymmetric_phm_weight: float = 0.0,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train a Dual-Head model with AdamW, optional Plateau LR scheduler, and early stopping."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )
        if scheduler_type == "plateau"
        else None
    )
    mse_loss_fn = nn.MSELoss()
    class_weights = torch.tensor(
        DEFAULT_TRAIN_PARAMS["class_weights"], dtype=torch.float32, device=device
    )
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_batch, y_rul_batch, y_cls_batch in train_loader:
            x_batch = x_batch.to(device)
            y_rul_batch = y_rul_batch.to(device)
            y_cls_batch = y_cls_batch.to(device)

            optimizer.zero_grad()
            rul_pred, cls_logits = model(x_batch)
            loss = _compute_dual_head_loss(
                model,
                rul_pred,
                cls_logits,
                y_rul_batch,
                y_cls_batch,
                mse_loss_fn,
                ce_loss_fn,
                cls_weight,
                asymmetric_phm_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
            train_loss += float(loss.item()) * len(x_batch)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_rul_batch, y_cls_batch in val_loader:
                x_batch = x_batch.to(device)
                y_rul_batch = y_rul_batch.to(device)
                y_cls_batch = y_cls_batch.to(device)
                rul_pred, cls_logits = model(x_batch)
                loss = mse_loss_fn(rul_pred, y_rul_batch) + cls_weight * ce_loss_fn(
                    cls_logits, y_cls_batch
                )
                val_loss += float(loss.item()) * len(x_batch)

        val_loss /= max(len(val_loader.dataset), 1)
        if scheduler is not None:
            scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            train_loss /= max(len(train_loader.dataset), 1)
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
            )

        if patience > 0 and epochs_no_improve >= patience:
            print(f"  Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    model.load_state_dict(best_state)
    return model, {"best_val_loss": float(best_val_loss)}


def main():
    parser = argparse.ArgumentParser(
        description="Train and export FD001 Dual-Head PyTorch checkpoints."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_TRAIN_PARAMS["epochs"],
        help="Training epochs per architecture.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_TRAIN_PARAMS["lr_adam"],
        help="AdamW learning rate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_TRAIN_PARAMS["batch_size"],
        help="Mini-batch size for DataLoader.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="PyTorch DataLoader worker processes.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=12,
        help="Early stopping patience in epochs (0 disables early stopping).",
    )
    parser.add_argument(
        "--scheduler",
        choices=["none", "plateau"],
        default="plateau",
        help="Learning rate scheduler strategy.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_TRAIN_PARAMS["weight_decay"],
        help="AdamW L2 weight decay.",
    )
    parser.add_argument(
        "--asymmetric-phm-weight",
        type=float,
        default=0.0,
        help="Optional extra penalty weight for late RUL predictions (RUL <= 30).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(MODELS_DIR),
        help="Output directory for model .pt checkpoints.",
    )
    parser.add_argument(
        "--seed", type=int, default=RANDOM_SEED, help="Global random seed."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of model architectures to train (e.g., LSTM MLP).",
    )
    parser.add_argument(
        "--cls-weight",
        type=float,
        default=DEFAULT_TRAIN_PARAMS["loss_cls_weight"],
        help="Classification loss multiplier to balance Dual-Head gradients against MSE.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Using device: {device} | epochs={args.epochs} | lr={args.lr} | cls_weight={args.cls_weight} | batch_size={args.batch_size}"
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    data_bundle = prepare_data_loaders(
        subset="FD001",
        batch_size=args.batch_size,
        random_seed=args.seed,
        num_workers=args.num_workers,
    )
    train_loader = data_bundle["train_loader"]
    val_loader = data_bundle["val_loader"]
    test_loader = data_bundle["test_loader"]
    n_features = data_bundle["shapes"]["n_features"]
    seq_len = data_bundle["shapes"]["seq_len"]

    sensor_signs = compute_sensor_degradation_signs(data_bundle["raw_dfs"]["train_raw"])
    preprocessing_path = Path(PROCESSED_DATA_DIR) / "preprocessing_fd001.joblib"
    joblib.dump(
        {
            "scaler": data_bundle["scaler"],
            "kmeans": data_bundle["regime_clustering"],
            "feature_cols": data_bundle["feature_cols"],
            "sensor_signs": sensor_signs,
        },
        preprocessing_path,
    )
    print(f"Saved preprocessing bundle -> {preprocessing_path}")

    model_specs = build_model_specs(n_features=n_features, seq_len=seq_len)
    if args.models:
        invalid = [m for m in args.models if m not in model_specs]
        if invalid:
            raise ValueError(
                f"Unknown model(s): {invalid}. Valid options: {list(model_specs.keys())}"
            )
        selected_specs = {k: model_specs[k] for k in args.models}
    else:
        selected_specs = {k: v for k, v in model_specs.items() if k != "LSTMAttention"}

    for arch_name, (model_cls, model_kwargs, filename) in selected_specs.items():
        print(f"\nTraining {arch_name}...")
        torch.manual_seed(args.seed)
        model = model_cls(**model_kwargs)
        model, val_metrics = train_single_model(
            model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            cls_weight=args.cls_weight,
            weight_decay=args.weight_decay,
            grad_clip_norm=DEFAULT_TRAIN_PARAMS["grad_clip_norm"],
            patience=args.patience,
            scheduler_type=args.scheduler,
            asymmetric_phm_weight=args.asymmetric_phm_weight,
        )
        test_metrics = evaluate_model_performance(
            model, test_loader, device=device
        )
        # Keep only JSON-serializable summary metrics in checkpoint
        clean_test_metrics = {
            k: v
            for k, v in test_metrics.items()
            if k not in ("confusion_matrix", "predictions")
        }
        ckpt_path = save_dir / filename
        torch.save(
            {
                "arch": arch_name,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "model_kwargs": model_kwargs,
                "val_metrics": val_metrics,
                "test_metrics": clean_test_metrics,
            },
            ckpt_path,
        )
        print(
            f"Saved {arch_name} -> {ckpt_path} | RMSE={clean_test_metrics['rmse']:.2f} | NASA={clean_test_metrics['nasa_score']:.1f} | Acc={clean_test_metrics['accuracy']:.1%} | F1={clean_test_metrics['f1_macro']:.3f}"
        )


if __name__ == "__main__":
    main()
