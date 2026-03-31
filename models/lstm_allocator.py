"""
models/lstm_allocator.py -- LSTM-based portfolio allocation model.

Phase 5: Model Build. This module implements a recurrent portfolio allocator
using Long Short-Term Memory (LSTM) units as an architectural alternative to
the TCN. The LSTM model serves as a comparison baseline for the primary TCN
architecture, allowing an evaluation of whether the convolutional approach
adds value over a standard recurrent architecture.

Both models share the same output head design (sigmoid-normalise, learnable
gain, auxiliary prediction heads, maximum weight constraint) so that any
difference in performance can be attributed to the backbone architecture
rather than to differences in the output layer.

Architecture:
    Input: (batch, lookback, input_dim)
    Backbone: 2-layer LSTM with configurable hidden size and dropout
    Output: final hidden state of the last LSTM layer
    Portfolio head: Dense(hidden->head_hidden) -> GELU -> Dropout ->
                    Dense(head_hidden->num_assets) -> Sigmoid-normalise ->
                    Max-weight clamp -> Renormalise
    Output: (batch, num_assets) weight vector

The key difference from the TCN is that the LSTM processes the sequence
recurrently, maintaining a hidden state across timesteps, whereas the TCN
processes all timesteps in parallel through dilated convolutions. The LSTM
naturally handles variable-length dependencies but is slower to train on
long sequences and more susceptible to gradient issues in very long lookbacks.

Runnable standalone: python models/lstm_allocator.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from typing import Any, Dict

import math

import torch
import torch.nn as nn
from utils import load_config, set_seeds


class LSTMAllocator(nn.Module):
    """LSTM-based portfolio allocator for comparison with the TCN architecture.

    The model processes the full lookback sequence through a multi-layer LSTM
    and extracts the final hidden state of the last layer as a fixed-size
    representation, which is then passed to the portfolio head.

    The output layer is identical to TCNAttentionModel: sigmoid activation per
    asset, normalised to sum to 1, with a learnable gain parameter and a maximum
    weight constraint. This design enables direct architectural comparison without
    confounding differences in the output mechanism.

    Attributes:
        num_assets: Number of assets in the portfolio universe.
        max_weight: Maximum permitted weight for any single asset.
        _log_gain: Learnable log-scale gain for logit amplification.
        lstm: Multi-layer LSTM module.
        head: Portfolio allocation head.
        return_head: Auxiliary return prediction head.
        vol_head: Auxiliary volatility prediction head.
    """

    def __init__(self, config: Dict[str, Any], num_assets: int, input_dim: int):
        """Initialise the LSTM allocator.

        Args:
            config: Full configuration dictionary. Used to read LSTM architecture
                    parameters, portfolio head settings, and gain initialisation.
            num_assets: Number of assets in the portfolio universe.
            input_dim: Total feature dimensionality per timestep
                       (num_assets * num_features_per_asset).
        """
        super().__init__()
        self.num_assets = num_assets

        lstm_cfg = config["model"]["lstm"]
        self.max_weight = config["model"]["max_weight"]

        # Initialise the learnable logit gain from the softmax temperature,
        # using the same parameterisation as TCNAttentionModel for comparability.
        init_temp = config["model"]["softmax_temperature"]
        self._log_gain = nn.Parameter(torch.tensor(math.log(max(1.0 / init_temp, 1.0))))

        hidden_size  = lstm_cfg["hidden_size"]
        head_hidden  = lstm_cfg["head_hidden"]
        head_dropout = lstm_cfg["head_dropout"]

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=lstm_cfg["num_layers"],
            dropout=lstm_cfg["dropout"],
            batch_first=True,   # Input shape: (batch, seq, features)
        )

        # Portfolio head maps the final LSTM hidden state to raw asset logits.
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, num_assets),
        )

        # Auxiliary heads for multi-task learning (return and volatility prediction).
        self.return_head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, num_assets),
        )
        self.vol_head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, num_assets),
        )

    @property
    def logit_gain(self) -> torch.Tensor:
        """Learnable logit scaling factor, constrained to be at least 1.0.

        Returns:
            Scalar tensor representing the current gain value.
        """
        return torch.exp(self._log_gain).clamp(min=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute the LSTM forward pass and return portfolio weights.

        Processes the input sequence through the LSTM, extracts the final
        hidden state, and maps it to a constrained weight vector via the
        portfolio head and the sigmoid-normalise procedure.

        Args:
            x: Input feature tensor of shape (batch, lookback, input_dim).

        Returns:
            Portfolio weight tensor of shape (batch, num_assets), satisfying
            w_i >= 0, sum(w) = 1, and max(w_i) <= max_weight for all samples.
        """
        # Run the LSTM; h_n has shape (num_layers, batch, hidden_size).
        lstm_out, (h_n, _) = self.lstm(x)

        # Extract the final hidden state of the last LSTM layer.
        final_hidden = h_n[-1]   # (batch, hidden_size)

        # Portfolio head: maps hidden state to per-asset logits.
        logits = self.head(final_hidden)   # (batch, num_assets)

        # Auxiliary predictions stored as attributes for access by MultiTaskLoss.
        self.pred_returns = self.return_head(final_hidden)
        self.pred_vol     = self.vol_head(final_hidden)

        # Sigmoid-normalise: same as TCNAttentionModel for comparability.
        gain = self.logit_gain
        raw_weights = torch.sigmoid(gain * logits)
        weights = raw_weights / raw_weights.sum(dim=-1, keepdim=True)
        weights = self._enforce_max_weight(weights)

        return weights

    def _enforce_max_weight(self, weights: torch.Tensor) -> torch.Tensor:
        """Clamp weights exceeding the maximum and renormalise.

        Args:
            weights: Weight tensor of shape (batch, num_assets).

        Returns:
            Constrained weight tensor satisfying max(w_i) <= max_weight.
        """
        clamped = torch.clamp(weights, max=self.max_weight)
        return clamped / clamped.sum(dim=-1, keepdim=True)

    def count_parameters(self) -> int:
        """Count the total number of trainable parameters.

        Returns:
            Integer count of all parameters with requires_grad=True.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_lstm_model(
    config: Dict[str, Any],
    num_assets: int,
    input_dim: int,
) -> LSTMAllocator:
    """Factory function that constructs an LSTMAllocator from the config.

    Args:
        config: Full configuration dictionary.
        num_assets: Number of assets in the portfolio universe.
        input_dim: Total feature dimensionality per timestep.

    Returns:
        A fully initialised LSTMAllocator instance.
    """
    return LSTMAllocator(config, num_assets, input_dim)


if __name__ == "__main__":
    config = load_config()
    set_seeds(config)

    num_assets   = 30
    num_features = 24
    input_dim    = num_assets * num_features
    lookback     = config["features"]["lookback_window"]

    model = build_lstm_model(config, num_assets, input_dim)
    print(f"LSTM Allocator constructed.")
    print(f"  Trainable parameters : {model.count_parameters():,}")

    x = torch.randn(4, lookback, input_dim)
    weights = model(x)
    print(f"  Test output shape    : {weights.shape}")
    print(f"  Weights sum (all 1?) : {weights.sum(dim=-1)}")
    print(f"  Min weight: {weights.min().item():.4f}, Max weight: {weights.max().item():.4f}")

    assert (weights >= 0).all() and torch.allclose(weights.sum(dim=-1), torch.ones(4)), \
        "Portfolio constraints violated."
    print("  All portfolio constraints satisfied.")
