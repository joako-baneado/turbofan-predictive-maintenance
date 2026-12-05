"""Unit Tests for Deep Learning Architectures and Forward Passes."""

import pytest
import torch
import numpy as np

from src.models_mlp import DeepMLP
from src.models_recurrent import SimpleRNNModel, LSTMModel, LSTMAttentionModel, GRUModel
from src.models_optional import Conv1DModel, MiniTransformerModel
from src.vanishing_gradient import extract_gradient_norms_bptt
from src.metrics_evaluation import compute_nasa_phm_score


class TestArchitectures:
    """Verifies that all 5 required model architectures instantiate, execute forward passes,
    and output matching tensor shapes for multi-task prognostics.
    """

    @pytest.fixture
    def dummy_batch(self):
        batch_size = 8
        seq_len = 30
        n_features = 46
        x = torch.randn(batch_size, seq_len, n_features)
        y_rul = torch.randint(1, 125, (batch_size, 1)).float()
        y_cls = torch.randint(0, 3, (batch_size,)).long()
        return x, y_rul, y_cls

    def test_mlp_forward_and_regularization(self, dummy_batch):
        x, _, _ = dummy_batch
        input_dim = 30 * 46
        model = DeepMLP(input_dim=input_dim, dropout=0.2, use_dropout=True)
        rul, logits = model(x)

        assert rul.shape == (8, 1)
        assert logits.shape == (8, 3)

        l2_loss = model.compute_l2_loss(weight_decay=1e-4)
        assert l2_loss.item() > 0.0

    def test_lstm_forward(self, dummy_batch):
        x, _, _ = dummy_batch
        model = LSTMModel(input_dim=46, hidden_dim=32, num_layers=2)
        rul, logits = model(x)

        assert rul.shape == (8, 1)
        assert logits.shape == (8, 3)

    def test_lstm_attention_forward(self, dummy_batch):
        x, _, _ = dummy_batch
        model = LSTMAttentionModel(input_dim=46, hidden_dim=32, num_layers=2)
        rul, logits = model(x)

        assert rul.shape == (8, 1)
        assert logits.shape == (8, 3)

    def test_gru_forward(self, dummy_batch):
        x, _, _ = dummy_batch
        model = GRUModel(input_dim=46, hidden_dim=32, num_layers=2)
        rul, logits = model(x)

        assert rul.shape == (8, 1)
        assert logits.shape == (8, 3)

    def test_conv1d_forward(self, dummy_batch):
        x, _, _ = dummy_batch
        model = Conv1DModel(input_dim=46, num_filters=32)
        rul, logits = model(x)

        assert rul.shape == (8, 1)
        assert logits.shape == (8, 3)

    def test_transformer_forward(self, dummy_batch):
        x, _, _ = dummy_batch
        model = MiniTransformerModel(input_dim=46, d_model=32, nhead=2, num_layers=1)
        rul, logits = model(x)

        assert rul.shape == (8, 1)
        assert logits.shape == (8, 3)

    def test_bptt_gradient_extraction(self, dummy_batch):
        x, y_rul, y_cls = dummy_batch
        model = SimpleRNNModel(input_dim=46, hidden_dim=16)
        norms = extract_gradient_norms_bptt(model, x, y_rul, y_cls)

        assert len(norms) == 30
        assert np.all(norms >= 0.0)

    def test_nasa_score_calculation(self):
        y_true = np.array([50.0, 30.0, 10.0])
        y_pred = np.array([45.0, 30.0, 15.0])
        score = compute_nasa_phm_score(y_true, y_pred)
        assert isinstance(score, float)
        assert score > 0.0
