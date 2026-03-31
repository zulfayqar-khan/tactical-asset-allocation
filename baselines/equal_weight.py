"""
baselines/equal_weight.py -- Equal-weight (1/N) portfolio strategy.

Phase 4: Baselines. The equal-weight strategy allocates capital uniformly
across all available assets and rebalances back to equal weights on the first
trading day of each month. Transaction costs are applied by the backtest engine
whenever the rebalancing turnover exceeds the minimum threshold.

This strategy is the most important benchmark in this project. Academic
literature has repeatedly shown that equal weighting is remarkably difficult
to beat on a risk-adjusted basis, particularly over short to medium time
horizons (see DeMiguel, Garlappi, and Uppal, 2009). Outperforming it by a
statistically meaningful margin is the primary evidence that the deep learning
model has learned genuine signal rather than noise.

Runnable standalone: python baselines/equal_weight.py
"""

import numpy as np
import pandas as pd
from typing import Any, Dict


def equal_weight_func(
    date: pd.Timestamp,
    returns_history: pd.DataFrame,
    current_weights: np.ndarray,
    config: Dict[str, Any],
) -> np.ndarray:
    """Return a uniform weight vector regardless of date or market conditions.

    This function always returns 1/N for each of the N assets. The monthly
    rebalancing schedule is enforced by the caller (equal_weight_with_monthly_rebal)
    rather than inside this function. When used directly, the backtest engine's
    minimum-turnover threshold effectively controls rebalancing frequency.

    Args:
        date: Current trading date (not used in this strategy).
        returns_history: DataFrame of asset returns up to and including date
                         (not used in this strategy).
        current_weights: Current portfolio weights before this rebalance signal
                         (not used in this strategy).
        config: Full configuration dictionary (not used in this strategy).

    Returns:
        Equal-weight vector of shape (n_assets,), with each element equal to
        1 / n_assets.
    """
    n = len(current_weights)
    return np.ones(n) / n


def get_rebalance_dates(dates: pd.DatetimeIndex) -> set:
    """Identify the first trading day of each calendar month.

    Uses monthly start (MS) resampling to find the first calendar date of each
    month, then takes the closest available trading day via .first(). The result
    is used by equal_weight_with_monthly_rebal to determine when to rebalance.

    Args:
        dates: Index of trading dates for the backtest period.

    Returns:
        Set of Timestamps representing the first trading day of each month.
    """
    monthly = pd.Series(dates, index=dates).resample("MS").first()
    return set(monthly.values)


def equal_weight_with_monthly_rebal(
    date: pd.Timestamp,
    returns_history: pd.DataFrame,
    current_weights: np.ndarray,
    config: Dict[str, Any],
    _rebal_dates: set = None,
) -> np.ndarray:
    """Equal-weight strategy with explicit monthly rebalancing control.

    On rebalancing dates, returns a uniform weight vector. On all other dates,
    returns the current (drifted) weights without modification, allowing the
    portfolio to drift freely between rebalancing events.

    This function is provided as a more explicit alternative to equal_weight_func
    for contexts where caller-side rebalancing control is preferred.

    Args:
        date: Current trading date.
        returns_history: DataFrame of asset returns up to and including date.
        current_weights: Current portfolio weights before this rebalance signal.
        config: Full configuration dictionary.
        _rebal_dates: Pre-computed set of rebalancing dates from get_rebalance_dates.
                      If None, a simple day-of-month heuristic is used as a fallback.

    Returns:
        Equal-weight vector on rebalancing dates, or current_weights on all
        other dates.
    """
    n = len(current_weights)

    if _rebal_dates is not None:
        # Use the exact pre-computed rebalancing schedule.
        if date not in _rebal_dates:
            return current_weights
    else:
        # Fallback: treat the first 5 calendar days of each month as potential
        # rebalancing days. This heuristic is used when no schedule is provided.
        if date.day > 5 and not np.allclose(current_weights, np.ones(n) / n, atol=0.001):
            return current_weights

    return np.ones(n) / n
