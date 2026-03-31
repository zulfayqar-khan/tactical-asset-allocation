"""
baselines/risk_parity.py -- Risk parity (inverse volatility) portfolio strategy.

Phase 4: Baselines. This module implements a simple risk parity strategy that
weights each asset inversely proportional to its rolling volatility. The
intuition is that all assets should contribute equally to total portfolio risk,
which is achieved (under the assumption of uncorrelated returns) when each
asset's weight is proportional to 1 / sigma_i.

More sophisticated risk parity implementations account for pairwise
correlations, producing true equal-risk-contribution portfolios. The simpler
inverse-volatility version is used here because it is robust, transparent,
and widely used in practice as a first-order risk-budgeting approach.

Risk parity has historically produced strong risk-adjusted returns by
overweighting low-volatility assets (typically bonds and defensive equities)
relative to market-cap or equal weighting. Within a pure equity universe such
as this project, the benefit is more modest because all assets are exposed to
the same systematic equity risk factor.

Runnable standalone: python baselines/risk_parity.py
"""

import numpy as np
import pandas as pd
from typing import Any, Dict


def risk_parity_func(
    date: pd.Timestamp,
    returns_history: pd.DataFrame,
    current_weights: np.ndarray,
    config: Dict[str, Any],
) -> np.ndarray:
    """Generate inverse-volatility weights with monthly rebalancing.

    At each monthly rebalancing date, estimates each asset's volatility using
    the rolling standard deviation of daily returns over the configured lookback
    window. Weights are set proportionally to 1 / sigma_i and normalised to
    sum to 1.

    On non-rebalancing days or when insufficient history is available, returns
    the current (drifted) weights without modification.

    Args:
        date: Current trading date.
        returns_history: DataFrame of daily simple returns up to and including
                         date, with tickers as columns.
        current_weights: Current portfolio weights before this rebalance signal.
        config: Full configuration dictionary.

    Returns:
        Inverse-volatility weight vector on rebalancing dates. Returns equal
        weights when history is insufficient, and current_weights on
        non-rebalancing days.
    """
    n_assets = len(current_weights)
    vol_lookback = config["baselines"]["risk_parity"]["vol_lookback"]

    # Only rebalance at the start of each month.
    if date.day > 5:
        return current_weights

    # Require a minimum of vol_lookback days before attempting to estimate
    # volatility; otherwise the estimates are unreliable.
    if len(returns_history) < vol_lookback:
        return np.ones(n_assets) / n_assets

    recent = returns_history.iloc[-vol_lookback:]

    # Estimate per-asset volatility as the standard deviation of daily returns
    # over the lookback window (not annualised, since relative magnitudes matter).
    vols = recent.std().values

    # Compute inverse volatility, treating near-zero volatility as zero weight
    # to avoid numerical instability from assets that have not traded.
    inv_vol = np.where(vols > 1e-10, 1.0 / vols, 0.0)
    total = inv_vol.sum()

    if total < 1e-10:
        # All assets have negligible volatility: fall back to equal weighting.
        return np.ones(n_assets) / n_assets

    weights = inv_vol / total
    return weights
