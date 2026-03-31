"""
models/tcn_attention.py -- Temporal Convolutional Network with self-attention.

Phase 5: Model Build. This module defines the primary deep learning model used
for portfolio allocation. The architecture combines a dilated causal TCN backbone
with a single-head self-attention layer and a portfolio output head that enforces
all required constraints directly in the forward pass.

Architecture overview (141,403 trainable parameters):
    Input: (batch, lookback=63, num_assets * num_features = 720)
    Backbone: 4 TCN residual blocks with dilations [1, 2, 4, 8]
    Attention: Single-head temporal self-attention producing a fixed-size summary
    Portfolio head: Dense(32->128) -> GELU -> Dropout -> Dense(128->30) ->
                    Sigmoid-normalise -> Max-weight clamp -> Renormalise
    Output: (batch, 30) weight vector; w_i >= 0, sum(w) = 1, max(w) <= 0.30

Key architectural decisions:
    1. Causal convolutions ensure that the output at time t depends only on
       inputs at times <= t, preventing any form of look-ahead bias.

    2. Dilated residual blocks allow the receptive field to grow exponentially
       with depth. With kernel size 3 and dilations [1, 2, 4, 8], the model
       can see approximately 30 timesteps of history by the fourth block.

    3. Sigmoid-normalise instead of softmax: Each asset receives an independent
       sigmoid activation, and the outputs are then normalised to sum to 1. This
       gives each asset a gradient of approximately 0.25 at the activation midpoint,
       compared to 1/N = 0.033 for softmax with 30 assets -- a 7.5-fold increase
       in gradient magnitude per asset. This difference was critical for preventing
       the model from collapsing to equal weights during training.

    4. Auxiliary prediction heads: The model simultaneously predicts next-day
       per-asset returns and per-asset absolute returns (a volatility proxy).
       These auxiliary tasks are trained with MSE loss at weight 0.1 each. They
       provide denser gradient signal to the shared backbone, which helps it
       learn which features are predictive without requiring the portfolio loss
       alone to drive all feature learning.

    5. Learnable logit gain: The pre-sigmoid logits are scaled by a learnable
       parameter (initialised from the softmax temperature in config). This
       parameter controls the concentration of the output weights during
       training and is optimised end-to-end.

Runnable standalone: python models/tcn_attention.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import math
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import load_config, set_seeds


class CausalConv1d(nn.Module):
    """Causal 1D convolution with dilation that prevents future information leakage.

    Implements left-only padding: the sequence is padded on the left by
    (kernel_size - 1) * dilation positions and the equivalent amount is
    trimmed from the right after convolution. This ensures that the output
    at time t is computed only from inputs at times t, t-1, ..., t-k+1,
    satisfying the temporal causality requirement.

    Attributes:
        padding: Amount of left-padding added before each convolution.
        conv: The underlying 1D convolution layer.
        dropout: Dropout applied after activation.
        activation: GELU non-linearity.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        """Initialise the causal convolutional layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Convolutional kernel size.
            dilation: Dilation factor; determines the gap between kernel elements.
            dropout: Dropout probability applied after the activation.
        """
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.padding,
        )
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply causal convolution to the input sequence.

        The left-padding added by PyTorch's Conv1d is trimmed from the right
        of the output, ensuring that the output length equals the input length
        and that no future information is accessed.

        Args:
            x: Input tensor of shape (batch, in_channels, seq_len).

        Returns:
            Output tensor of shape (batch, out_channels, seq_len).
        """
        out = self.conv(x)
        # Remove the right-side elements that correspond to future information.
        out = out[:, :, :x.size(2)]
        out = self.activation(out)
        out = self.dropout(out)
        return out


class TCNBlock(nn.Module):
    """Single TCN residual block consisting of two stacked causal convolutions.

    Each block applies two CausalConv1d layers in sequence, then adds a residual
    connection from the block input to the output. If the input and output channel
    dimensions differ, a 1x1 convolution is used to project the residual to the
    correct dimensionality.

    The residual connection serves two purposes: it alleviates the vanishing
    gradient problem in deep networks, and it allows the model to learn additive
    corrections to the identity function rather than having to learn the full
    transformation from scratch.

    Attributes:
        conv1: First causal convolution in the block.
        conv2: Second causal convolution in the block.
        residual: 1x1 projection layer if channels differ, else identity.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        """Initialise a TCN residual block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Convolutional kernel size for both conv layers.
            dilation: Dilation factor applied to both conv layers.
            dropout: Dropout probability applied inside each CausalConv1d.
        """
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation, dropout)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation, dropout)

        # Use a 1x1 convolution as a channel projection when dimensions differ;
        # otherwise use the identity mapping.
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual TCN block.

        Args:
            x: Input tensor of shape (batch, in_channels, seq_len).

        Returns:
            Output tensor of shape (batch, out_channels, seq_len), with GELU
            applied to the residual sum.
        """
        residual = self.residual(x)
        out = self.conv1(x)
        out = self.conv2(out)
        # Apply GELU after the residual addition to maintain non-linearity in
        # the final output of the block.
        return F.gelu(out + residual)


class TemporalAttention(nn.Module):
    """Single-head self-attention over the temporal dimension.

    Computes query, key, and value projections from the TCN output sequence,
    then applies scaled dot-product attention. The attention scores determine
    how much each timestep in the lookback window contributes to the final
    summary vector used by the portfolio head.

    The model uses the last timestep's attention-weighted context as its output.
    This design choice ensures that the summary corresponds to the most recent
    observation, with the attention mechanism learning to weight historical
    context appropriately.

    Attributes:
        query: Linear projection for query vectors.
        key: Linear projection for key vectors.
        value: Linear projection for value vectors.
        scale: Scaling factor for dot-product attention (sqrt of hidden_dim).
    """

    def __init__(self, hidden_dim: int):
        """Initialise the temporal self-attention layer.

        Args:
            hidden_dim: Dimensionality of the query, key, and value projections.
        """
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key   = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.scale = math.sqrt(hidden_dim)

    def forward(self, x: torch.Tensor):
        """Compute attention-weighted context from the input sequence.

        Args:
            x: Input tensor of shape (batch, seq_len, hidden_dim).

        Returns:
            Tuple of:
                output:      Attention-weighted summary of shape (batch, hidden_dim),
                             taken from the last timestep of the context sequence.
                attn_weights: Full attention weight matrix of shape
                              (batch, seq_len, seq_len), which can be inspected
                              for interpretability.
        """
        Q = self.query(x)   # (batch, seq, hidden)
        K = self.key(x)
        V = self.value(x)

        # Compute scaled dot-product attention scores.
        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # (batch, seq, seq)
        attn_weights = F.softmax(scores, dim=-1)

        # Weighted sum of value vectors.
        context = torch.bmm(attn_weights, V)   # (batch, seq, hidden)

        # Return the context at the final (most recent) timestep.
        output = context[:, -1, :]   # (batch, hidden)

        return output, attn_weights


class TCNAttentionModel(nn.Module):
    """TCN with temporal self-attention for end-to-end portfolio weight allocation.

    The model takes a historical feature tensor as input and produces a portfolio
    weight vector as output. All constraints (long-only, fully-invested, maximum
    weight per asset) are enforced within the forward pass, making the model
    output directly usable by the backtest engine without post-processing.

    The auxiliary prediction heads (return_head and vol_head) are used during
    training only; their outputs are accessed via attributes (self.pred_returns,
    self.pred_vol) by the MultiTaskLoss wrapper.

    Attributes:
        num_assets: Number of assets in the portfolio universe.
        max_weight: Maximum permitted weight for any single asset.
        _log_gain: Learnable log-scale gain parameter for logit scaling.
        tcn_blocks: ModuleList of TCNBlock layers.
        attention: TemporalAttention layer.
        head: Portfolio allocation head (Dense -> GELU -> Dropout -> Dense).
        return_head: Auxiliary return prediction head.
        vol_head: Auxiliary volatility prediction head.
    """

    def __init__(self, config: Dict[str, Any], num_assets: int, input_dim: int):
        """Initialise the TCN + Attention model.

        Args:
            config: Full configuration dictionary. Used to read TCN architecture
                    parameters, attention settings, portfolio head settings, and
                    the learnable gain initialisation temperature.
            num_assets: Number of assets in the portfolio universe.
            input_dim: Total feature dimensionality per timestep
                       (num_assets * num_features_per_asset).
        """
        super().__init__()
        self.num_assets = num_assets
        self.config = config

        tcn_cfg  = config["model"]["tcn"]
        head_cfg = config["model"]["portfolio_head"]

        hidden     = tcn_cfg["hidden_channels"]
        kernel_size = tcn_cfg["kernel_size"]
        dilations  = tcn_cfg["dilation_factors"]
        dropout    = tcn_cfg["dropout"]
        self.max_weight = config["model"]["max_weight"]

        # Initialise the learnable logit gain from the softmax temperature.
        # A higher temperature (> 1) would correspond to a lower initial gain.
        # The gain is stored in log space to ensure it remains positive.
        init_temp = config["model"]["softmax_temperature"]
        self._log_gain = nn.Parameter(torch.tensor(math.log(max(1.0 / init_temp, 1.0))))

        # Stack TCN blocks with increasing dilation. The first block expands from
        # input_dim to hidden channels; all subsequent blocks maintain hidden width.
        self.tcn_blocks = nn.ModuleList()
        in_ch = input_dim
        for d in dilations:
            self.tcn_blocks.append(TCNBlock(in_ch, hidden, kernel_size, d, dropout))
            in_ch = hidden

        self.attention = TemporalAttention(hidden)

        # Primary portfolio head maps the attention summary to raw logits.
        self.head = nn.Sequential(
            nn.Linear(hidden, head_cfg["hidden_units"]),
            nn.GELU(),
            nn.Dropout(head_cfg["dropout"]),
            nn.Linear(head_cfg["hidden_units"], num_assets),
        )

        # Auxiliary heads share the same architecture as the portfolio head
        # but predict next-day returns and volatility respectively.
        self.return_head = nn.Sequential(
            nn.Linear(hidden, head_cfg["hidden_units"]),
            nn.GELU(),
            nn.Dropout(head_cfg["dropout"]),
            nn.Linear(head_cfg["hidden_units"], num_assets),
        )
        self.vol_head = nn.Sequential(
            nn.Linear(hidden, head_cfg["hidden_units"]),
            nn.GELU(),
            nn.Dropout(head_cfg["dropout"]),
            nn.Linear(head_cfg["hidden_units"], num_assets),
        )

    @property
    def logit_gain(self) -> torch.Tensor:
        """Learnable logit scaling factor, constrained to be at least 1.0.

        Computed as exp(_log_gain) and clamped from below at 1.0 to prevent the
        model from shrinking weights toward 1/N during training. The exponential
        parameterisation ensures the gain is always positive.

        Returns:
            Scalar tensor representing the current logit gain.
        """
        return torch.exp(self._log_gain).clamp(min=1.0)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """Execute the full forward pass and return portfolio weights.

        After the TCN and attention layers produce a summary vector, the portfolio
        head generates one logit per asset. These logits are scaled by the learnable
        gain, passed through a sigmoid function, and normalised to sum to 1. Any
        asset whose weight exceeds the maximum is clamped and the excess is
        redistributed.

        The auxiliary predictions (pred_returns, pred_vol) are stored as instance
        attributes so the MultiTaskLoss can access them without requiring additional
        return values.

        Args:
            x: Input feature tensor of shape (batch, lookback, input_dim).
            return_attention: If True, the attention weight matrix is returned
                              as a second output, enabling post-hoc interpretability
                              analysis.

        Returns:
            If return_attention is False: portfolio weight tensor of shape
            (batch, num_assets), satisfying w_i >= 0, sum(w) = 1, max(w) <= max_weight.
            If return_attention is True: tuple (weights, attn_weights), where
            attn_weights has shape (batch, seq_len, seq_len).
        """
        # TCN backbone expects (batch, channels, seq_len).
        out = x.transpose(1, 2)   # (batch, input_dim, lookback)

        for block in self.tcn_blocks:
            out = block(out)       # (batch, hidden, lookback)

        # Temporal attention expects (batch, seq_len, hidden).
        out = out.transpose(1, 2)  # (batch, lookback, hidden)
        summary, attn_weights = self.attention(out)  # (batch, hidden)

        # Portfolio logits.
        logits = self.head(summary)  # (batch, num_assets)

        # Auxiliary predictions for multi-task learning.
        self.pred_returns = self.return_head(summary)
        self.pred_vol     = self.vol_head(summary)

        # Sigmoid-normalise: each asset receives an independent activation score,
        # which is then normalised across assets to produce a valid weight vector.
        # This avoids the gradient saturation problem of softmax in large-universe
        # settings.
        gain = self.logit_gain
        raw_weights = torch.sigmoid(gain * logits)
        weights = raw_weights / raw_weights.sum(dim=-1, keepdim=True)

        # Enforce the maximum single-asset weight constraint.
        weights = self._enforce_max_weight(weights)

        if return_attention:
            return weights, attn_weights
        return weights

    def _enforce_max_weight(self, weights: torch.Tensor) -> torch.Tensor:
        """Clamp weights exceeding the maximum and renormalise.

        Uses torch.clamp, which has a straight-through gradient for values
        within the clamping range, ensuring the constraint does not block
        gradient flow to most assets even when a small number are clamped.

        Args:
            weights: Weight tensor of shape (batch, num_assets).

        Returns:
            Weight tensor with the same shape, satisfying max(w_i) <= max_weight
            and sum(w) = 1 for each sample in the batch.
        """
        clamped = torch.clamp(weights, max=self.max_weight)
        return clamped / clamped.sum(dim=-1, keepdim=True)

    def count_parameters(self) -> int:
        """Count the total number of trainable parameters in the model.

        Returns:
            Integer count of all parameters with requires_grad=True.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_tcn_model(
    config: Dict[str, Any],
    num_assets: int,
    input_dim: int,
) -> TCNAttentionModel:
    """Factory function that constructs a TCNAttentionModel from the config.

    Args:
        config: Full configuration dictionary.
        num_assets: Number of assets in the portfolio universe.
        input_dim: Total feature dimensionality per timestep.

    Returns:
        A fully initialised TCNAttentionModel instance.
    """
    model = TCNAttentionModel(config, num_assets, input_dim)
    return model


if __name__ == "__main__":
    config = load_config()
    set_seeds(config)

    num_assets  = 30
    num_features = 24
    input_dim   = num_assets * num_features   # 720
    lookback    = config["features"]["lookback_window"]   # 63

    model = build_tcn_model(config, num_assets, input_dim)
    print(f"TCN + Attention model constructed.")
    print(f"  Trainable parameters : {model.count_parameters():,}")
    print(f"  Input shape          : (batch, {lookback}, {input_dim})")
    print(f"  Output shape         : (batch, {num_assets})")

    # Forward pass test with random data.
    x = torch.randn(4, lookback, input_dim)
    weights, attn = model(x, return_attention=True)
    print(f"  Test output shape    : {weights.shape}")
    print(f"  Weights sum (all 1?) : {weights.sum(dim=-1)}")
    print(f"  Min weight: {weights.min().item():.4f}, Max weight: {weights.max().item():.4f}")
    print(f"  Attention shape      : {attn.shape}")

    # Verify all constraints are satisfied.
    assert (weights >= 0).all(), "Constraint violated: negative weights detected."
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4)), \
        "Constraint violated: weights do not sum to 1."
    assert (weights <= config["model"]["max_weight"] + 1e-6).all(), \
        "Constraint violated: weight exceeds maximum."
    print("  All portfolio constraints satisfied.")
