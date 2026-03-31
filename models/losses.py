"""
models/losses.py -- Differentiable loss functions for portfolio optimisation.

Phase 5: Model Build. This module defines the three portfolio-level loss functions
used during training, together with a multi-task wrapper that adds auxiliary return
and volatility prediction objectives.

All three loss functions operate on a batch of (weights, returns) pairs and
include transaction costs by subtracting 10 basis points per unit of turnover
from portfolio returns before computing the objective. The loss is designed to
guide the model toward allocations that perform well in back-simulation, not
just in one-step prediction tasks.

Available loss functions:

SharpeRatioLoss:
    Minimises the negative Sharpe ratio of the batch portfolio returns after
    costs, with optional penalties for turnover and concentration. This is the
    most theoretically grounded objective but can be numerically unstable when
    the standard deviation of returns across the batch is near zero.

MeanVarianceUtilityLoss:
    Minimises negative mean-variance utility: -(E[r] - gamma * Var[r]).
    This has a simpler gradient landscape than the Sharpe loss because there
    is no division. The risk aversion coefficient gamma controls the return-
    variance tradeoff.

ReturnMaxLoss (selected by hyperparameter search):
    Minimises negative mean portfolio return. This is the simplest objective,
    giving the clearest gradient signal ("put more weight on assets with
    higher returns"). Risk management is achieved indirectly through the
    turnover and concentration penalties. This loss was selected as the best
    by the Phase 6 random search.

MultiTaskLoss:
    Wraps any primary loss with auxiliary MSE losses for the per-asset
    return and volatility prediction heads. The total loss is:
        L_total = L_primary + alpha_return * MSE(pred_returns, actual_returns)
                              + alpha_vol * MSE(pred_vol, |actual_returns|)
    The auxiliary losses provide denser gradient signal to the shared backbone,
    preventing it from collapsing to a degenerate representation.

Runnable standalone: python models/losses.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import numpy as np

from utils import load_config, set_seeds


class SharpeRatioLoss(nn.Module):
    """Differentiable negative Sharpe ratio loss with penalty regularisation.

    The full objective is:
        L = -Sharpe + lambda_turnover * mean_turnover
                    + lambda_concentration * mean_max_weight
                    - lambda_entropy * mean_entropy_ratio

    where Sharpe = mean(r_net) / (std(r_net) + epsilon), and r_net are the
    portfolio returns after deducting transaction costs.

    The epsilon term in the denominator prevents division by zero when the batch
    standard deviation of returns is near zero, which can occur early in training
    before the model has learned to produce varied allocations.

    Attributes:
        epsilon: Small constant added to the standard deviation denominator.
        lambda_turnover: Weight of the mean-turnover penalty.
        lambda_concentration: Weight of the mean-maximum-weight penalty.
        lambda_entropy: Weight of the entropy diversification bonus.
        tc_rate: Transaction cost as a decimal fraction of turnover.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialise the Sharpe ratio loss from the configuration.

        Args:
            config: Full configuration dictionary containing loss and portfolio
                    hyperparameters.
        """
        super().__init__()
        loss_cfg = config["loss"]
        port_cfg = config["portfolio"]

        self.epsilon              = loss_cfg["epsilon"]
        self.lambda_turnover      = loss_cfg["lambda_turnover"]
        self.lambda_concentration = loss_cfg["lambda_concentration"]
        self.lambda_entropy       = loss_cfg["lambda_entropy"]
        self.tc_rate              = port_cfg["transaction_cost_bps"] / 10000.0

    def forward(
        self,
        weights: torch.Tensor,
        returns: torch.Tensor,
        prev_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the augmented Sharpe ratio loss.

        Args:
            weights: Portfolio weights of shape (batch, num_assets).
            returns: Asset returns for the corresponding period of shape
                     (batch, num_assets). These should be cumulative returns over
                     the configured forward_days window.
            prev_weights: Previous period weights of shape (batch, num_assets),
                          used to compute turnover. If None, equal weights are
                          assumed as the starting point.

        Returns:
            Dictionary containing:
                "loss"                 -- scalar tensor, the primary optimisation target.
                "sharpe"               -- detached Sharpe ratio for logging.
                "neg_sharpe"           -- detached negative Sharpe for logging.
                "turnover_penalty"     -- detached mean turnover for logging.
                "concentration_penalty"-- detached mean maximum weight for logging.
                "entropy"              -- detached portfolio entropy for logging.
                "entropy_ratio"        -- detached entropy normalised by ln(N).
                "mean_return"          -- detached mean net portfolio return.
                "portfolio_return"     -- detached per-sample net returns.
        """
        batch_size, num_assets = weights.shape

        # Compute per-sample portfolio return as the weighted sum of asset returns.
        portfolio_returns = (weights * returns).sum(dim=-1)   # (batch,)

        if prev_weights is None:
            prev_weights = torch.ones_like(weights) / num_assets

        # Turnover: sum of absolute weight changes per sample.
        turnover = torch.abs(weights - prev_weights).sum(dim=-1)   # (batch,)

        # Deduct transaction costs proportional to turnover from portfolio returns.
        tc = turnover * self.tc_rate
        portfolio_returns_after_cost = portfolio_returns - tc

        # Compute Sharpe ratio over the batch dimension as a differentiable proxy
        # for the time-series Sharpe. This works because each batch sample
        # corresponds to a different trading day.
        mean_ret = portfolio_returns_after_cost.mean()
        std_ret  = portfolio_returns_after_cost.std() + self.epsilon
        sharpe   = mean_ret / std_ret

        # Penalty terms.
        turnover_penalty      = turnover.mean()
        concentration_penalty = weights.max(dim=-1).values.mean()

        # Entropy bonus: higher entropy means more diversified weights.
        # Normalised by the maximum entropy ln(N) to obtain a [0, 1] ratio.
        log_weights  = torch.log(weights + 1e-10)
        entropy      = -(weights * log_weights).sum(dim=-1).mean()
        max_entropy  = np.log(num_assets)
        entropy_ratio = entropy / max_entropy

        loss = (
            -sharpe
            + self.lambda_turnover      * turnover_penalty
            + self.lambda_concentration * concentration_penalty
            - self.lambda_entropy       * entropy_ratio
        )

        return {
            "loss":                  loss,
            "sharpe":                sharpe.detach(),
            "neg_sharpe":            (-sharpe).detach(),
            "turnover_penalty":      turnover_penalty.detach(),
            "concentration_penalty": concentration_penalty.detach(),
            "entropy":               entropy.detach(),
            "entropy_ratio":         entropy_ratio.detach(),
            "mean_return":           mean_ret.detach(),
            "portfolio_return":      portfolio_returns_after_cost.detach(),
        }


class MeanVarianceUtilityLoss(nn.Module):
    """Mean-variance utility loss: L = -(E[r] - gamma * Var(r)) + penalties.

    This objective maximises a standard mean-variance utility function, trading
    off expected return against variance through the risk aversion coefficient
    gamma. Unlike the Sharpe loss, this formulation has no division and therefore
    no degenerate gradient regions.

    Attributes:
        gamma: Risk aversion coefficient controlling the return-variance tradeoff.
        lambda_turnover: Weight of the mean-turnover penalty.
        lambda_concentration: Weight of the mean-maximum-weight penalty.
        tc_rate: Transaction cost as a decimal fraction of turnover.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialise the mean-variance utility loss from the configuration.

        Args:
            config: Full configuration dictionary.
        """
        super().__init__()
        loss_cfg = config["loss"]
        port_cfg = config["portfolio"]

        self.gamma                = loss_cfg.get("gamma_risk_aversion", 2.0)
        self.lambda_turnover      = loss_cfg["lambda_turnover"]
        self.lambda_concentration = loss_cfg["lambda_concentration"]
        self.tc_rate              = port_cfg["transaction_cost_bps"] / 10000.0

    def forward(
        self,
        weights: torch.Tensor,
        returns: torch.Tensor,
        prev_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the mean-variance utility loss.

        Args:
            weights: Portfolio weights of shape (batch, num_assets).
            returns: Asset returns of shape (batch, num_assets).
            prev_weights: Previous period weights, used to compute turnover.
                          If None, equal weights are assumed.

        Returns:
            Dictionary with the same keys as SharpeRatioLoss.forward, with
            "loss" representing the negative mean-variance utility.
        """
        batch_size, num_assets = weights.shape

        portfolio_returns = (weights * returns).sum(dim=-1)

        if prev_weights is None:
            prev_weights = torch.ones_like(weights) / num_assets

        turnover = torch.abs(weights - prev_weights).sum(dim=-1)
        tc = turnover * self.tc_rate
        portfolio_returns_after_cost = portfolio_returns - tc

        # Mean-variance utility: E[r] - gamma * Var[r].
        mean_ret = portfolio_returns_after_cost.mean()
        var_ret  = portfolio_returns_after_cost.var()
        utility  = mean_ret - self.gamma * var_ret

        # Sharpe is computed for logging purposes only and does not enter the loss.
        std_ret = portfolio_returns_after_cost.std() + 1e-8
        sharpe  = mean_ret / std_ret

        turnover_penalty      = turnover.mean()
        concentration_penalty = weights.max(dim=-1).values.mean()

        log_weights   = torch.log(weights + 1e-10)
        entropy       = -(weights * log_weights).sum(dim=-1).mean()
        max_entropy   = np.log(num_assets)
        entropy_ratio = entropy / max_entropy

        loss = (
            -utility
            + self.lambda_turnover      * turnover_penalty
            + self.lambda_concentration * concentration_penalty
        )

        return {
            "loss":                  loss,
            "sharpe":                sharpe.detach(),
            "neg_sharpe":            (-sharpe).detach(),
            "turnover_penalty":      turnover_penalty.detach(),
            "concentration_penalty": concentration_penalty.detach(),
            "entropy":               entropy.detach(),
            "entropy_ratio":         entropy_ratio.detach(),
            "mean_return":           mean_ret.detach(),
            "portfolio_return":      portfolio_returns_after_cost.detach(),
        }


class ReturnMaxLoss(nn.Module):
    """Return maximisation loss: L = -E[r_portfolio] + penalties.

    This is the simplest available portfolio loss, inspired by deep reinforcement
    learning approaches that use portfolio value as a reward signal. It provides
    the clearest gradient direction: "allocate more weight to assets that produced
    higher returns in this training batch." The absence of risk adjustment means
    that risk management must be achieved entirely through the penalty terms.

    This loss was selected as the best configuration by the Phase 6 hyperparameter
    search, with the following hyperparameters: lambda_turnover = 0.01,
    lambda_concentration = 0.01.

    Attributes:
        lambda_turnover: Weight of the mean-turnover penalty.
        lambda_concentration: Weight of the mean-maximum-weight penalty.
        tc_rate: Transaction cost as a decimal fraction of turnover.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialise the return maximisation loss from the configuration.

        Args:
            config: Full configuration dictionary.
        """
        super().__init__()
        loss_cfg = config["loss"]
        port_cfg = config["portfolio"]

        self.lambda_turnover      = loss_cfg["lambda_turnover"]
        self.lambda_concentration = loss_cfg["lambda_concentration"]
        self.tc_rate              = port_cfg["transaction_cost_bps"] / 10000.0

    def forward(
        self,
        weights: torch.Tensor,
        returns: torch.Tensor,
        prev_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the return maximisation loss.

        Args:
            weights: Portfolio weights of shape (batch, num_assets).
            returns: Asset returns of shape (batch, num_assets).
            prev_weights: Previous period weights, used to compute turnover.
                          If None, equal weights are assumed.

        Returns:
            Dictionary with the same keys as SharpeRatioLoss.forward, with
            "loss" representing the negative mean net portfolio return.
        """
        batch_size, num_assets = weights.shape

        portfolio_returns = (weights * returns).sum(dim=-1)

        if prev_weights is None:
            prev_weights = torch.ones_like(weights) / num_assets

        turnover = torch.abs(weights - prev_weights).sum(dim=-1)
        tc = turnover * self.tc_rate
        portfolio_returns_after_cost = portfolio_returns - tc

        mean_ret = portfolio_returns_after_cost.mean()

        # Sharpe is computed for logging purposes only.
        std_ret = portfolio_returns_after_cost.std() + 1e-8
        sharpe  = mean_ret / std_ret

        turnover_penalty      = turnover.mean()
        concentration_penalty = weights.max(dim=-1).values.mean()

        log_weights   = torch.log(weights + 1e-10)
        entropy       = -(weights * log_weights).sum(dim=-1).mean()
        max_entropy   = np.log(num_assets)
        entropy_ratio = entropy / max_entropy

        # Primary objective is simple return maximisation.
        loss = (
            -mean_ret
            + self.lambda_turnover      * turnover_penalty
            + self.lambda_concentration * concentration_penalty
        )

        return {
            "loss":                  loss,
            "sharpe":                sharpe.detach(),
            "neg_sharpe":            (-sharpe).detach(),
            "turnover_penalty":      turnover_penalty.detach(),
            "concentration_penalty": concentration_penalty.detach(),
            "entropy":               entropy.detach(),
            "entropy_ratio":         entropy_ratio.detach(),
            "mean_return":           mean_ret.detach(),
            "portfolio_return":      portfolio_returns_after_cost.detach(),
        }


class MultiTaskLoss(nn.Module):
    """Multi-task loss wrapper combining portfolio and auxiliary prediction losses.

    The total loss is:
        L = L_primary(weights, returns)
            + alpha_return * MSE(pred_returns, actual_returns)
            + alpha_vol    * MSE(pred_vol, |actual_returns|)

    The auxiliary MSE terms train the model's prediction heads to forecast
    per-asset returns and absolute returns (a volatility proxy). Even when
    these predictions are individually imprecise, the gradient signal they
    provide to the shared backbone helps it learn informative feature
    representations that generalise better than optimising the portfolio
    objective alone.

    Attributes:
        base_loss: The primary portfolio loss instance.
        alpha_return: Weight of the return prediction auxiliary loss.
        alpha_vol: Weight of the volatility prediction auxiliary loss.
    """

    def __init__(self, base_loss: nn.Module, config: Dict[str, Any]):
        """Initialise the multi-task loss wrapper.

        Args:
            base_loss: An instantiated primary loss (SharpeRatioLoss,
                       MeanVarianceUtilityLoss, or ReturnMaxLoss).
            config: Full configuration dictionary.
        """
        super().__init__()
        self.base_loss    = base_loss
        loss_cfg          = config["loss"]
        self.alpha_return = loss_cfg.get("alpha_return_pred", 0.5)
        self.alpha_vol    = loss_cfg.get("alpha_vol_pred", 0.5)

    def forward(
        self,
        weights: torch.Tensor,
        returns: torch.Tensor,
        prev_weights: Optional[torch.Tensor] = None,
        pred_returns: Optional[torch.Tensor] = None,
        pred_vol: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the combined multi-task loss.

        Args:
            weights: Portfolio weights of shape (batch, num_assets).
            returns: Asset returns of shape (batch, num_assets).
            prev_weights: Previous period weights for turnover computation.
                          If None, equal weights are assumed.
            pred_returns: Model's predicted per-asset returns of shape
                          (batch, num_assets). If None, the return auxiliary
                          loss is not computed.
            pred_vol: Model's predicted per-asset volatility proxy of shape
                      (batch, num_assets). If None, the volatility auxiliary
                      loss is not computed.

        Returns:
            Dictionary from the base_loss.forward call, augmented with
            "return_pred_loss" and "vol_pred_loss" keys when the corresponding
            auxiliary heads are provided. The "loss" key contains the summed
            total loss.
        """
        # Compute the primary portfolio loss.
        result = self.base_loss(weights, returns, prev_weights)

        # Add return prediction auxiliary loss if predictions are available.
        if pred_returns is not None:
            return_loss = nn.functional.mse_loss(pred_returns, returns)
            result["return_pred_loss"] = return_loss.detach()
            result["loss"] = result["loss"] + self.alpha_return * return_loss

        # Add volatility prediction auxiliary loss (target = |actual returns|).
        if pred_vol is not None:
            vol_target = returns.abs()
            vol_loss   = nn.functional.mse_loss(pred_vol, vol_target)
            result["vol_pred_loss"] = vol_loss.detach()
            result["loss"] = result["loss"] + self.alpha_vol * vol_loss

        return result


if __name__ == "__main__":
    config = load_config()
    set_seeds(config)

    num_assets = 30
    batch_size = 64

    loss_fn = SharpeRatioLoss(config)

    # Test with random portfolio weights and returns.
    weights      = torch.softmax(torch.randn(batch_size, num_assets), dim=-1)
    returns      = torch.randn(batch_size, num_assets) * 0.02
    prev_weights = torch.ones(batch_size, num_assets) / num_assets

    result = loss_fn(weights, returns, prev_weights)

    print("SharpeRatioLoss self-test:")
    for k, v in result.items():
        if v.dim() == 0:
            print(f"  {k:25s}: {v.item():.6f}")
        else:
            print(f"  {k:25s}: shape {tuple(v.shape)}, mean {v.mean().item():.6f}")

    # Verify gradient flows back through the loss.
    weights.requires_grad_(True)
    result2 = loss_fn(weights, returns, prev_weights)
    result2["loss"].backward()
    print(f"\n  Gradient propagation: {weights.grad is not None}")
    print(f"  Gradient norm: {weights.grad.norm().item():.6f}")
