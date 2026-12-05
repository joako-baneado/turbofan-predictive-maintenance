"""Recurrent Neural Network Architectures for Turbofan Prognostics.

Implements 2-layer stacked LSTM, GRU, and SimpleRNN architectures with Dropout
and multi-task Dual-Head output (RUL continuous regression + 3-class classification).
"""

from typing import Tuple
import torch
import torch.nn as nn


class SimpleRNNModel(nn.Module):
    """Vanilla SimpleRNN architecture used as empirical baseline for vanishing gradient."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # nn.RNN with tanh activation (notorious for vanishing gradient over 30 cycles)
        self.rnn = nn.RNN(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.head_rul = nn.Linear(hidden_dim, 1)
        self.head_cls = nn.Linear(hidden_dim, num_classes)

    def forward(
        self, x: torch.Tensor, return_all_hidden: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input tensor of shape [Batch, 30, Features].
            return_all_hidden: If True, returns full hidden sequence [Batch, 30, Hidden].
        """
        # out: [Batch, Sequence_Length, Hidden_Dim]
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]

        rul_pred = self.head_rul(last_hidden)
        cls_logits = self.head_cls(last_hidden)

        if return_all_hidden:
            return rul_pred, cls_logits, out
        return rul_pred, cls_logits


class LSTMModel(nn.Module):
    """Two-layer stacked LSTM network with Dropout and Dual-Head output."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)

        self.head_rul = nn.Linear(hidden_dim, 1)
        self.head_cls = nn.Linear(hidden_dim, num_classes)

    def forward(
        self, x: torch.Tensor, return_all_hidden: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input tensor of shape [Batch, 30, Features].
            return_all_hidden: If True, returns full hidden sequence [Batch, 30, Hidden].
        """
        out, _ = self.lstm(x)
        last_hidden = self.dropout(out[:, -1, :])

        rul_pred = self.head_rul(last_hidden)
        cls_logits = self.head_cls(last_hidden)

        if return_all_hidden:
            return rul_pred, cls_logits, out
        return rul_pred, cls_logits


class GRUModel(nn.Module):
    """Two-layer stacked GRU network with Dropout and Dual-Head output."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)

        self.head_rul = nn.Linear(hidden_dim, 1)
        self.head_cls = nn.Linear(hidden_dim, num_classes)

    def forward(
        self, x: torch.Tensor, return_all_hidden: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input tensor of shape [Batch, 30, Features].
            return_all_hidden: If True, returns full hidden sequence [Batch, 30, Hidden].
        """
        out, _ = self.gru(x)
        last_hidden = self.dropout(out[:, -1, :])

        rul_pred = self.head_rul(last_hidden)
        cls_logits = self.head_cls(last_hidden)

        if return_all_hidden:
            return rul_pred, cls_logits, out
        return rul_pred, cls_logits


class LSTMAttentionModel(nn.Module):
    """Stacked LSTM network with additive temporal attention over all sequence steps."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
        num_classes: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

        self.head_rul = nn.Linear(hidden_dim, 1)
        self.head_cls = nn.Linear(hidden_dim, num_classes)

    def forward(
        self, x: torch.Tensor, return_all_hidden: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass aggregating all temporal hidden states via additive attention."""
        out, _ = self.lstm(x)
        attn_weights = torch.softmax(
            self.attn_score(torch.tanh(self.attn_proj(out))), dim=1
        )
        context = torch.sum(attn_weights * out, dim=1)
        context = self.dropout(context)

        rul_pred = self.head_rul(context)
        cls_logits = self.head_cls(context)

        if return_all_hidden:
            return rul_pred, cls_logits, out
        return rul_pred, cls_logits
