"""
baselines/buy_and_hold.py -- Buy-and-hold portfolio strategy.

Phase 4: Baselines. This strategy invests equal weight across all assets at
inception and never rebalances. Portfolio weights drift passively with asset
price movements, so over time the portfolio becomes increasingly concentrated
in whichever assets have appreciated the most.

Buy-and-hold is included as a baseline for two reasons:
    1. It represents the minimum-effort strategy available to any investor.
    2. Because it incurs zero transaction costs after initial investment, it
       provides a useful ceiling on the potential benefit of rebalancing. If
       an active strategy cannot beat buy-and-hold after costs, its rebalancing
       activity is destroying rather than creating value.

The strategy generates zero turnover after inception. The backtest engine
handles weight drift automatically by updating current_weights at each step
based on daily asset returns; by always returning current_weights from this
function, no rebalancing signal is ever issued.

Runnable standalone: python baselines/buy_and_hold.py
"""

import numpy as np
import pandas as pd
from typing import Any, Dict


def buy_and_hold_func(
    date: pd.Timestamp,
    returns_history: pd.DataFrame,
    current_weights: np.ndarray,
    config: Dict[str, Any],
) -> np.ndarray:
    """Return the current (drifted) weights unchanged, signalling no rebalance.

    The backtest engine computes weight drift automatically after each day's
    returns are applied. By returning current_weights here, this function
    instructs the engine not to rebalance: the portfolio continues to hold
    the same units of each asset that were purchased at inception, with their
    values drifting freely with price movements.

    Args:
        date: Current trading date (not used in this strategy).
        returns_history: DataFrame of asset returns up to and including date
                         (not used in this strategy).
        current_weights: Current (post-drift) portfolio weights.
        config: Full configuration dictionary (not used in this strategy).

    Returns:
        current_weights unchanged. This signals to the backtest engine that
        the target allocation equals the current allocation, resulting in zero
        turnover and no transaction costs.
    """
    return current_weights
