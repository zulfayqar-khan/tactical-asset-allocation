"""
baselines/mean_variance.py -- Markowitz mean-variance optimisation baseline.

Phase 4: Baselines. This module implements the maximum Sharpe ratio portfolio
using classical mean-variance optimisation (Markowitz, 1952). At each monthly
rebalancing point, expected returns are estimated as the sample mean of the
preceding 252 trading days, and the covariance matrix is estimated from the
same window. The optimiser solves for the portfolio with the highest ex-ante
Sharpe ratio subject to long-only and maximum-weight constraints.

This strategy represents the state-of-the-art classical alternative to the
deep learning approach. If the TCN cannot beat mean-variance optimisation, it
has not demonstrated that neural network-based allocation adds value beyond
what is achievable with standard quantitative methods.

Implementation notes:
    - Covariance estimation over 252 days is standard in academic practice but
      is known to produce noisy estimates, particularly for large asset universes.
      A small ridge regularisation term (1e-6 on the diagonal) is added to
      ensure the matrix is positive-definite and the optimisation does not fail.
    - The SLSQP solver is used because it handles equality and bound constraints
      efficiently for problems of this size (~30 assets).
    - If the solver fails to converge, the fallback is equal weighting, which
      prevents the strategy from holding degenerate positions.

Runnable standalone: python baselines/mean_variance.py
"""

import numpy as np
import pandas as pd
from typing import Any, Dict
from scipy.optimize import minimize


def solve_max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    max_weight: float,
    n_assets: int,
) -> np.ndarray:
    """Solve for the maximum Sharpe ratio portfolio with long-only and weight constraints.

    The optimisation problem is:
        maximise   mu' w / sqrt(w' Sigma w)
        subject to sum(w) = 1,
                   0 <= w_i <= max_weight  for all i.

    This is equivalent to minimising the negative Sharpe ratio, which is the
    objective passed to scipy's SLSQP solver.

    Args:
        mu: Expected return vector of shape (n_assets,), annualised.
        cov: Covariance matrix of shape (n_assets, n_assets), annualised.
        max_weight: Maximum permitted weight for any single asset.
        n_assets: Number of assets.

    Returns:
        Optimal weight vector. If the optimiser fails to converge, returns an
        equal-weight vector as a fallback.
    """
    def neg_sharpe(w):
        """Negative Sharpe ratio objective for minimisation."""
        port_ret = w @ mu
        port_vol = np.sqrt(w @ cov @ w)
        if port_vol < 1e-10:
            return 0.0
        return -(port_ret / port_vol)

    bounds = [(0.0, max_weight)] * n_assets
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    # Initialise from equal weights, which is always feasible.
    x0 = np.ones(n_assets) / n_assets

    result = minimize(
        neg_sharpe, x0, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )

    if result.success:
        return result.x
    else:
        # The optimiser did not converge, which can occur when the covariance
        # matrix is near-singular or when the expected return vector is very
        # noisy. Equal weighting is the safest available fallback.
        return np.ones(n_assets) / n_assets


def mean_variance_func(
    date: pd.Timestamp,
    returns_history: pd.DataFrame,
    current_weights: np.ndarray,
    config: Dict[str, Any],
) -> np.ndarray:
    """Generate target weights using mean-variance optimisation.

    Rebalances monthly (on the first five calendar days of each month).
    Requires at least lookback_days of return history. On non-rebalancing
    days or when insufficient history is available, returns the current weights
    without modification.

    Args:
        date: Current trading date.
        returns_history: DataFrame of daily simple returns up to and including
                         date, with tickers as columns.
        current_weights: Current portfolio weights before this rebalance signal.
        config: Full configuration dictionary.

    Returns:
        Target weight vector. Returns current_weights if it is not a rebalancing
        date or if there is insufficient history. Returns equal weights if the
        optimiser fails.
    """
    n_assets = len(current_weights)
    lookback = config["baselines"]["mean_variance"]["lookback_days"]
    max_weight = config["portfolio"]["max_single_weight"]

    # Only rebalance at the start of each month (day <= 5 as a heuristic for
    # the first trading day).
    if date.day > 5:
        return current_weights

    # Require a full lookback window before committing to optimised weights.
    if len(returns_history) < lookback:
        return np.ones(n_assets) / n_assets

    recent = returns_history.iloc[-lookback:]

    # Annualise sample mean and covariance by scaling from daily to annual units.
    mu = recent.mean().values * 252
    cov = recent.cov().values * 252

    # Add a small ridge term to ensure positive-definiteness.
    cov += np.eye(n_assets) * 1e-6

    return solve_max_sharpe(mu, cov, max_weight, n_assets)
