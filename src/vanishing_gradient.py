"""Empirical Vanishing Gradient Tracking via Backpropagation Through Time (BPTT).

Computes the L2 norm of the loss gradient with respect to hidden states at each
time step t in [1, 30], empirically proving how SimpleRNN suffers from exponential
gradient decay while LSTM and GRU maintain stable gradient propagation.
"""

from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models_recurrent import GRUModel, LSTMModel, SimpleRNNModel


def extract_gradient_norms_bptt(
    model: nn.Module,
    x_batch: torch.Tensor,
    y_rul_batch: torch.Tensor,
    y_cls_batch: torch.Tensor,
    reg_weight: float = 1.0,
    cls_weight: float = 0.5,
) -> np.ndarray:
    """Compute the gradient norm ||dL/dh_t|| for each temporal step t in [1..T].

    Args:
        model: Recurrent model (SimpleRNNModel, LSTMModel, or GRUModel).
        x_batch: Input batch of shape [Batch, 30, Features].
        y_rul_batch: Target RUL batch [Batch, 1].
        y_cls_batch: Target risk class batch [Batch].

    Returns:
        1D numpy array of length 30 with average gradient norm per time step.
    """
    model.eval()
    model.zero_grad()

    # Enable gradients for inputs and hidden states
    x = x_batch.clone().detach().requires_grad_(True)

    # Forward pass returning full sequence of hidden states [Batch, 30, Hidden]
    rul_pred, cls_logits, hidden_states = model(x, return_all_hidden=True)
    hidden_states.retain_grad()

    # Multi-task loss computation
    criterion_reg = nn.MSELoss()
    criterion_cls = nn.CrossEntropyLoss()

    loss = (
        reg_weight * criterion_reg(rul_pred, y_rul_batch)
        + cls_weight * criterion_cls(cls_logits, y_cls_batch)
    )

    loss.backward()

    # Extract gradient on hidden states: [Batch, 30, Hidden]
    h_grad = hidden_states.grad.detach()

    # Compute L2 norm across hidden dimension, then average across batch
    # norm shape: [30]
    grad_norms = torch.norm(h_grad, p=2, dim=2).mean(dim=0).cpu().numpy()

    return grad_norms


def benchmark_vanishing_gradient(
    input_dim: int,
    x_batch: torch.Tensor,
    y_rul_batch: torch.Tensor,
    y_cls_batch: torch.Tensor,
    hidden_dim: int = 64,
) -> pd.DataFrame:
    """Run comparative vanishing gradient tracking for SimpleRNN, LSTM, and GRU.

    Returns:
        DataFrame with gradient norms indexed by temporal step (1 to 30).
    """
    torch.manual_seed(42)

    # Initialize models
    rnn = SimpleRNNModel(input_dim=input_dim, hidden_dim=hidden_dim)
    lstm = LSTMModel(input_dim=input_dim, hidden_dim=hidden_dim)
    gru = GRUModel(input_dim=input_dim, hidden_dim=hidden_dim)

    # Extract norms
    norms_rnn = extract_gradient_norms_bptt(rnn, x_batch, y_rul_batch, y_cls_batch)
    norms_lstm = extract_gradient_norms_bptt(lstm, x_batch, y_rul_batch, y_cls_batch)
    norms_gru = extract_gradient_norms_bptt(gru, x_batch, y_rul_batch, y_cls_batch)

    seq_len = x_batch.size(1)
    df_results = pd.DataFrame(
        {
            "Paso_Temporal_t": np.arange(1, seq_len + 1),
            "Ciclo_Relativo": [f"t-{seq_len - i}" for i in range(1, seq_len + 1)],
            "Norma_Gradiente_SimpleRNN": norms_rnn,
            "Norma_Gradiente_LSTM": norms_lstm,
            "Norma_Gradiente_GRU": norms_gru,
        }
    )

    return df_results


def plot_vanishing_gradient(
    df_results: pd.DataFrame, save_path: str = None
) -> plt.Figure:
    """Generate high-contrast comparative plot of BPTT gradient dissipation in Spanish."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)

    t = df_results["Paso_Temporal_t"]
    ax.plot(
        t,
        df_results["Norma_Gradiente_SimpleRNN"],
        marker="o",
        color="#E63946",
        label="SimpleRNN (Vanilla) - Decaimiento Exponencial",
        linewidth=2,
    )
    ax.plot(
        t,
        df_results["Norma_Gradiente_LSTM"],
        marker="s",
        color="#2A9D8F",
        label="LSTM - Carrusel de Error Aditivo",
        linewidth=2,
    )
    ax.plot(
        t,
        df_results["Norma_Gradiente_GRU"],
        marker="^",
        color="#457B9D",
        label="GRU - Puertas de Actualización",
        linewidth=2,
    )

    ax.set_yscale("log")
    ax.set_title(
        "Evidencia Empírica de Gradiente Desvaneciente en 30 Pasos Temporales (BPTT)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Paso Temporal en la Ventana de 30 Ciclos (t)", fontsize=10)
    ax.set_ylabel(r"Norma del Gradiente $\| \partial \mathcal{L} / \partial h_t \|_2$ (Escala Log)", fontsize=10)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
