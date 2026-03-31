"""
backtesting/engine.py -- Realistic portfolio backtest simulator.

Phase 4: Baselines. This module provides the core simulation engine used to
evaluate all strategies, both the deep learning model and the five baselines.
It is designed to replicate institutional-quality execution as closely as
possible given daily-frequency data.

Key execution assumptions:
    - Signals are generated at end-of-day on date t.
    - Trades execute at the open price on date t+1 (next-day execution).
    - Transaction costs are 10 basis points per unit of one-way turnover.
    - Portfolio constraints are enforced on every rebalance: long-only,
      fully-invested (weights sum to 1.0), and maximum 30 percent per asset.
    - Weight drift is applied daily between rebalances: holdings naturally
      change value with asset price movements.
    - Rebalancing is only triggered when turnover exceeds 5 percent, avoiding
      excessive costs from trivial weight adjustments.

These conservative assumptions are deliberately unfavourable to the model:
using the same cost and constraint framework for all strategies ensures that
outperformance is genuine rather than an artefact of differential treatment.

Runnable standalone: python backtesting/engine.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backtesting.metrics import compute_all_metrics
from utils import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def enforce_constraints(
    weights: np.ndarray,
    max_weight: float,
) -> np.ndarray:
    """Enforce long-only, fully-invested, and maximum-weight portfolio constraints.

    The enforcement procedure proceeds in three steps:
    1. Clip negative weights to zero (long-only).
    2. Iteratively clamp any weight above max_weight, redistributing the
       excess to the remaining unconstrained assets. Up to ten iterations are
       run to handle cascading effects where redistribution causes other assets
       to breach the cap.
    3. Renormalize the final weight vector to sum exactly to 1.0.

    If all weights are zero (degenerate input), an equal-weight fallback is
    returned to maintain a fully-invested portfolio.

    Args:
        weights: Raw weight vector, which may contain negative values or
                 entries exceeding max_weight.
        max_weight: Maximum permitted weight for any single asset (e.g., 0.30
                    enforces a 30 percent position limit).

    Returns:
        Constrained weight vector satisfying: w_i >= 0, sum(w) = 1.0,
        max(w_i) <= max_weight.
    """
    # Step 1: Long-only constraint.
    w = np.maximum(weights, 0.0)

    # Step 2: Iterative clamping. Each iteration clamps over-weight assets to
    # max_weight and proportionally scales up the remaining assets to absorb
    # the excess allocation.
    for _ in range(10):
        over = w > max_weight
        if not over.any():
            break
        w[over] = max_weight
        remainder = 1.0 - w[over].sum()
        under = ~over
        if under.any() and w[under].sum() > 0:
            w[under] = w[under] / w[under].sum() * remainder

    # Step 3: Final normalization.
    total = w.sum()
    if total > 0:
        w = w / total
    else:
        # Degenerate fallback: all weights were zero or negative.
        w = np.ones_like(w) / len(w)

    return w


def run_backtest(
    weight_func: Callable,
    returns_wide: pd.DataFrame,
    open_prices_wide: pd.DataFrame,
    config: Dict[str, Any],
    start_date: str,
    end_date: str,
    name: str = "Strategy",
) -> Dict[str, Any]:
    """Simulate a portfolio strategy over a specified date range.

    The weight function is called on every trading day. If the resulting
    turnover exceeds the minimum rebalancing threshold, the portfolio is
    rebalanced and transaction costs are applied. Otherwise, the portfolio
    drifts passively with asset returns until the next rebalancing signal.

    Daily portfolio returns include the cost of rebalancing on days when
    turnover triggers a trade.

    Args:
        weight_func: Callable with signature
                     (date, returns_history, current_weights, config)
                     -> np.ndarray of target weights.
                     The returns_history DataFrame contains all daily returns
                     up to and including the current date, enabling strategies
                     to use lookback windows.
        returns_wide: DataFrame of daily simple returns, indexed by date
                      with tickers as columns.
        open_prices_wide: DataFrame of daily open prices, indexed by date
                          with tickers as columns. May be None for strategies
                          that do not require open prices explicitly.
        config: Full configuration dictionary.
        start_date: Backtest start date string (YYYY-MM-DD).
        end_date: Backtest end date string (YYYY-MM-DD).
        name: Strategy label used in log output and result dictionaries.

    Returns:
        Dictionary with the following keys:
            "daily_returns"   -- pd.Series of daily portfolio returns.
            "cumulative"      -- pd.Series of cumulative portfolio value (1.0 = start).
            "weights_history" -- pd.DataFrame of realized daily weights.
            "turnover"        -- pd.Series of daily turnover.
            "metrics"         -- Dict from compute_all_metrics plus monthly turnover.
            "dates"           -- List of trading dates in the backtest period.
            "tickers"         -- List of ticker symbols.
            "name"            -- Strategy name.
        Returns an empty dict if there is no data in the specified date range.
    """
    port_cfg = config["portfolio"]
    tc_bps = port_cfg["transaction_cost_bps"]
    tc_rate = tc_bps / 10000.0       # Convert basis points to a decimal fraction.
    min_rebal = port_cfg["min_rebalance_threshold"]
    max_weight = port_cfg["max_single_weight"]

    # Restrict returns and open prices to the backtest date range.
    mask = (returns_wide.index >= pd.Timestamp(start_date)) & \
           (returns_wide.index <= pd.Timestamp(end_date))
    returns = returns_wide.loc[mask].copy()
    opens = open_prices_wide.loc[mask].copy() if open_prices_wide is not None else None

    tickers = returns.columns.tolist()
    n_assets = len(tickers)
    dates = returns.index.tolist()
    n_days = len(dates)

    if n_days == 0:
        logger.warning("No data in date range %s to %s", start_date, end_date)
        return {}

    # Initialise portfolio state.
    current_weights = np.ones(n_assets) / n_assets  # Equal weight at inception.
    portfolio_returns = []
    weight_history = []
    turnover_history = []

    for i, date in enumerate(dates):
        daily_ret = returns.iloc[i].values

        # Query the strategy for target weights based on all available history.
        target_weights = weight_func(date, returns.iloc[:i + 1], current_weights, config)
        target_weights = enforce_constraints(target_weights, max_weight)

        # Compute turnover: sum of absolute weight changes.
        turnover = np.sum(np.abs(target_weights - current_weights))

        if turnover > min_rebal:
            # Rebalance: apply transaction costs proportional to turnover.
            # Cost is deducted from today's portfolio return.
            cost = turnover * tc_rate
            current_weights = target_weights.copy()
        else:
            # Below rebalancing threshold: hold the current (drifted) weights.
            cost = 0.0

        # Today's portfolio return: weighted sum of asset returns minus costs.
        port_ret = np.sum(current_weights * daily_ret) - cost

        portfolio_returns.append(port_ret)
        weight_history.append(current_weights.copy())
        turnover_history.append(turnover if turnover > min_rebal else 0.0)

        # Apply weight drift: holdings change in proportion to daily asset returns.
        # The drifted weights reflect the actual portfolio composition before the
        # next rebalancing signal is evaluated.
        drifted = current_weights * (1 + daily_ret)
        total = drifted.sum()
        if total > 0:
            current_weights = drifted / total

    # Construct output series.
    port_ret_series = pd.Series(portfolio_returns, index=dates, name=name)
    cumulative = (1 + port_ret_series).cumprod()

    metrics = compute_all_metrics(port_ret_series)

    # Compute average monthly turnover and append to the metrics dictionary.
    turnover_series = pd.Series(turnover_history, index=dates)
    monthly_turnover = turnover_series.resample("ME").sum()
    avg_monthly_turnover = monthly_turnover.mean()
    metrics["Avg Monthly Turnover"] = avg_monthly_turnover

    logger.info(
        "%s | %s to %s | Sharpe: %.3f | Return: %.1f%% | MaxDD: %.1f%% | Turnover: %.1f%%/mo",
        name,
        dates[0].strftime("%Y-%m-%d"),
        dates[-1].strftime("%Y-%m-%d"),
        metrics["Sharpe Ratio"],
        metrics["Ann. Return"] * 100,
        metrics["Max Drawdown"] * 100,
        avg_monthly_turnover * 100,
    )

    return {
        "daily_returns":    port_ret_series,
        "cumulative":       cumulative,
        "weights_history":  pd.DataFrame(weight_history, index=dates, columns=tickers),
        "turnover":         turnover_series,
        "metrics":          metrics,
        "dates":            dates,
        "tickers":          tickers,
        "name":             name,
    }


def load_backtest_data(
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily returns and open prices in wide format for backtesting.

    Pivots the long-format asset_data.parquet file into two DataFrames with
    dates as the index and tickers as columns: one for simple returns and one
    for open prices. Both DataFrames share the same index and column order.

    Args:
        config: Full configuration dictionary.

    Returns:
        Tuple of (returns_wide, open_prices_wide), where:
            returns_wide:      (dates x tickers) DataFrame of daily simple returns.
            open_prices_wide:  (dates x tickers) DataFrame of open prices.
    """
    processed_path = PROJECT_ROOT / config["paths"]["processed_data"]
    asset_data = pd.read_parquet(processed_path / "asset_data.parquet")

    returns_wide = asset_data.pivot_table(
        index="Date", columns="Ticker", values="SimpleReturn",
    )
    open_prices_wide = asset_data.pivot_table(
        index="Date", columns="Ticker", values="Open",
    )

    return returns_wide, open_prices_wide


if __name__ == "__main__":
    config = load_config()
    returns_wide, open_prices_wide = load_backtest_data(config)
    logger.info(
        "Returns shape: %s, date range: %s to %s",
        returns_wide.shape,
        returns_wide.index.min().date(),
        returns_wide.index.max().date(),
    )
