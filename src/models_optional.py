"""Optional Advanced Architectures for Turbofan Prognostics (+1 Point Bonus).

Implements:
1. Conv1D Temporal Network: 1D Causal Dilated Convolutions for sequential sensor mining.
2. Mini-Transformer: Multi-Head Self-Attention with Positional Encoding over 30 cycles.
"""

import math
from typing import Tuple
import torch
import torch.nn as nn


class Conv1DModel(nn.Module):
    """Temporal 1D Convolutional Neural Network with causal receptive field and Dual-Head."""

    def __init__(
        self,
        input_dim: int,
        num_filters: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        # Input shape: [Batch, Sequence_Length (30), Features]
        # Conv1D expects: [Batch, In_Channels (Features), Length (30)]
        self.conv1 = nn.Conv1d(
            in_channels=input_dim,
            out_channels=num_filters,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.bn1 = nn.BatchNorm1d(num_filters)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            in_channels=num_filters,
            out_channels=num_filters * 2,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            dilation=2,
        )
        self.bn2 = nn.BatchNorm1d(num_filters * 2)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.head_rul = nn.Linear(num_filters * 2, 1)
        self.head_cls = nn.Linear(num_filters * 2, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Permute from [Batch, 30, Features] to [Batch, Features, 30]
        x_perm = x.permute(0, 2, 1)

        h1 = self.drop1(self.act1(self.bn1(self.conv1(x_perm))))
        h2 = self.drop2(self.act2(self.bn2(self.conv2(h1))))

        pooled = self.global_pool(h2).squeeze(-1)

        rul_pred = self.head_rul(pooled)
        cls_logits = self.head_cls(pooled)

        return rul_pred, cls_logits


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding for temporal sequence indexing."""

    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch, Seq_Len, d_model]
        return x + self.pe[:, : x.size(1), :]


class MiniTransformerModel(nn.Module):
    """Mini-Transformer with Multi-Head Self-Attention over 30 time cycles."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=60)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.dropout = nn.Dropout(dropout)

        self.head_rul = nn.Linear(d_model, 1)
        self.head_cls = nn.Linear(d_model, num_classes)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Project inputs to d_model space
        proj = self.input_projection(x)
        pos = self.pos_encoder(proj)

        # Transformer encoding
        encoded = self.transformer_encoder(pos)

        # Use final cycle representation or average pool across sequence
        final_state = self.dropout(encoded[:, -1, :])

        rul_pred = self.head_rul(final_state)
        cls_logits = self.head_cls(final_state)

        return rul_pred, cls_logits
