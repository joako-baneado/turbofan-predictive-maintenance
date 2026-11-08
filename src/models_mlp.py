"""Deep Multi-Layer Perceptron (MLP) for Turbofan Prognostics.

Implements a deep network with >= 4 hidden layers, ReLU activations,
L2 weight regularization, Dropout, and a multi-task Dual-Head output
(continuous RUL regression + 3-class risk classification).
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn


class DeepMLP(nn.Module):
    """Deep Multi-Layer Perceptron with 4 hidden layers, Dropout, and Dual-Head outputs."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, int, int, int] = (256, 128, 64, 32),
        dropout: float = 0.2,
        use_dropout: bool = True,
        num_classes: int = 3,
    ):
        """Args:
            input_dim: Number of input features (or flattened sequence length * features).
            hidden_dims: Tuple of neuron counts for the 4 hidden layers.
            dropout: Dropout probability.
            use_dropout: Whether to activate dropout (used for ablation / overfitting study).
            num_classes: Number of classification categories (Normal, Alerta, Crítico).
        """
        super().__init__()
        self.input_dim = input_dim
        p_drop = dropout if use_dropout else 0.0

        # Layer 1
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p_drop)

        # Layer 2 (L2 regularized)
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(p_drop)

        # Layer 3 (L2 regularized)
        self.fc3 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.relu3 = nn.ReLU()
        self.drop3 = nn.Dropout(p_drop)

        # Layer 4
        self.fc4 = nn.Linear(hidden_dims[2], hidden_dims[3])
        self.relu4 = nn.ReLU()

        # Dual-Head Outputs
        self.head_rul = nn.Linear(hidden_dims[3], 1)
        self.head_cls = nn.Linear(hidden_dims[3], num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Tensor of shape [Batch, Sequence_Length, Features] or [Batch, Flattened_Dim].

        Returns:
            Tuple of (rul_pred [Batch, 1], cls_logits [Batch, num_classes]).
        """
        if x.dim() == 3:
            # Flatten temporal window if 3D tensor is passed
            batch_size = x.size(0)
            x = x.contiguous().view(batch_size, -1)

        h1 = self.drop1(self.relu1(self.fc1(x)))
        h2 = self.drop2(self.relu2(self.fc2(h1)))
        h3 = self.drop3(self.relu3(self.fc3(h2)))
        h4 = self.relu4(self.fc4(h3))

        rul_pred = self.head_rul(h4)
        cls_logits = self.head_cls(h4)

        return rul_pred, cls_logits

    def compute_l2_loss(self, weight_decay: float = 1e-4) -> torch.Tensor:
        """Compute explicit L2 regularization penalty on fc2 and fc3 layers."""
        l2_reg = torch.tensor(0.0, device=self.fc1.weight.device)
        l2_reg += torch.norm(self.fc2.weight, p=2) ** 2
        l2_reg += torch.norm(self.fc3.weight, p=2) ** 2
        return weight_decay * l2_reg
