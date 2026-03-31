"""
baselines/momentum.py -- Cross-sectional momentum portfolio strategy.

Phase 4: Baselines. This module implements a simple cross-sectional momentum
strategy based on 12-month trailing returns with a one-month skip. At each
monthly rebalancing point, assets are ranked by their cumulative return over
the prior 12 months (excluding the most recent month) and assigned weights
proportional to their rank quartile.

The one-month skip (also known as the reversal adjustment) is standard in
the academic momentum literature (Jegadeesh and Titman, 1993) and is intended
to avoid the short-term reversal effect, where the most recent month's returns
tend to partially reverse over the next month.

Weight assignment:
    - Top quartile assets:    2 / N weight each (overweight)
    - Bottom quartile assets: 0.5 / N weight each (underweight)
    - Middle two quartiles:   1 / N weight each (neutral)

The resulting weight vector is renormalised to sum to 1. This creates a
tilted portfolio that is long recent winners and short (in relative terms)
recent losers, while remaining fully invested and long-only.

Runnable standalone: python baselines/momentum.py
"""

import numpy as np
import pandas as pd
from typing import Any, Dict


def momentum_func(
    date: pd.Timestamp,
    returns_history: pd.DataFrame,
    current_weights: np.ndarray,
    config: Dict[str, Any],
) -> np.ndarray:
    """Generate target weights using a cross-sectional momentum ranking.

    Rebalances monthly on the first five calendar days of each month. Requires
    (lookback_months + skip_months) of return history. Returns equal weights
    when insufficient history is available, and holds current weights on
    non-rebalancing days.

    Args:
        date: Current trading date.
        returns_history: DataFrame of daily simple returns up to and including
                         date, with tickers as columns.
        current_weights: Current portfolio weights before this rebalance signal.
        config: Full configuration dictionary.

    Returns:
        Target weight vector based on trailing return ranks. Returns equal
        weights on the first rebalance when history is too short, and
        current_weights on non-rebalancing days.
    """
    n_assets = len(current_weights)
    mom_cfg = config["baselines"]["momentum"]
    lookback_months = mom_cfg["lookback_months"]
    skip_months = mom_cfg["skip_months"]
    top_mult = mom_cfg["top_quartile_multiplier"]
    bottom_mult = mom_cfg["bottom_quartile_multiplier"]

    # Only rebalance at the start of each month.
    if date.day > 5:
        return current_weights

    # Minimum required history: lookback + skip window in trading days.
    min_days = lookback_months * 21
    if len(returns_history) < min_days:
        return np.ones(n_assets) / n_assets

    # Convert months to approximate trading days (21 days per month).
    skip_days = skip_months * 21
    lookback_days = lookback_months * 21

    if len(returns_history) < lookback_days + skip_days:
        return np.ones(n_assets) / n_assets

    # Extract the relevant return window: [t - 12mo, t - 1mo].
    # Excluding the most recent month is the reversal adjustment.
    period_returns = returns_history.iloc[-(lookback_days + skip_days):-skip_days]

    # Compute cumulative compounded return for each asset over the window.
    cumulative = (1 + period_returns).prod() - 1

    # Rank assets from worst (1) to best (N).
    ranks = cumulative.rank(ascending=True)
    n = len(ranks)
    q1 = n * 0.25   # Bottom quartile threshold rank.
    q3 = n * 0.75   # Top quartile threshold rank.

    # Start from equal weight and apply quartile tilts.
    weights = np.ones(n_assets) / n_assets

    for i, rank in enumerate(ranks.values):
        if rank <= q1:
            # Bottom quartile: reduce allocation to reflect negative momentum.
            weights[i] = bottom_mult / n_assets
        elif rank > q3:
            # Top quartile: increase allocation to reflect positive momentum.
            weights[i] = top_mult / n_assets
        # Middle two quartiles retain the default equal weight (1 / n_assets).

    # Renormalise to ensure the portfolio remains fully invested.
    weights = weights / weights.sum()
    return weights
