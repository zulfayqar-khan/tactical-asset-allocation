"""
backtesting/metrics.py -- Performance metric computations for portfolio evaluation.

Phase 4: Baselines. This module implements the nine metrics defined in Sections
4.2 and 4.3 of the system design. The metrics are computed from a daily return
series and cover risk-adjusted return, downside risk, drawdown, and trading
activity. They are applied consistently to both the deep learning model and all
five baseline strategies, enabling direct comparison.

All metrics assume a 252-trading-day year. The risk-free rate is implicitly
assumed to be zero throughout, which is consistent with common practice in
academic portfolio research for the purposes of Sharpe ratio computation.

Runnable standalone: python backtesting/metrics.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict

import numpy as np
import pandas as pd


def annualized_return(daily_returns: pd.Series) -> float:
    """Compute the compound annualized return from a daily return series.

    Uses the geometric compounding formula: (1 + mean_daily)^252 - 1.
    This is preferred over the arithmetic mean of annual returns because
    it correctly accounts for the effect of compounding over multiple years.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Annualized return as a decimal (e.g., 0.15 represents 15 percent).
    """
    mean_daily = daily_returns.mean()
    return (1 + mean_daily) ** 252 - 1


def annualized_volatility(daily_returns: pd.Series) -> float:
    """Compute annualized return volatility from a daily return series.

    Scales daily standard deviation to annual units using the square root
    of time rule, which assumes returns are independently and identically
    distributed -- a standard assumption in performance attribution.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Annualized volatility as a decimal.
    """
    return daily_returns.std() * np.sqrt(252)


def sharpe_ratio(daily_returns: pd.Series) -> float:
    """Compute the annualized Sharpe ratio, assuming a zero risk-free rate.

    The Sharpe ratio measures risk-adjusted return: the return earned per
    unit of total volatility. It is the primary ranking metric in this
    project because it penalises both low returns and high risk simultaneously.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Annualized Sharpe ratio. Returns 0.0 if volatility is negligible
        (below 1e-10), which prevents division by zero on degenerate series.
    """
    vol = annualized_volatility(daily_returns)
    if vol < 1e-10:
        return 0.0
    return annualized_return(daily_returns) / vol


def max_drawdown(daily_returns: pd.Series) -> float:
    """Compute the maximum peak-to-trough drawdown of the portfolio.

    The maximum drawdown is the largest percentage decline from any previous
    portfolio peak to a subsequent trough, measured on the cumulative return
    series. It is reported as a positive fraction (e.g., 0.35 represents a
    35 percent loss from peak).

    This metric is important for assessing tail risk and practical deployability:
    institutional mandates typically impose explicit drawdown limits.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Maximum drawdown as a positive decimal.
    """
    cumulative = (1 + daily_returns).cumprod()
    rolling_peak = cumulative.cummax()
    drawdown = (cumulative - rolling_peak) / rolling_peak
    return abs(drawdown.min())


def calmar_ratio(daily_returns: pd.Series) -> float:
    """Compute the Calmar ratio: annualized return divided by maximum drawdown.

    The Calmar ratio adjusts return by the worst observed loss rather than
    by volatility. It is particularly relevant for strategies that exhibit
    low daily volatility but occasional large drawdowns, where the Sharpe
    ratio would appear misleadingly high.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Calmar ratio. Returns 0.0 if maximum drawdown is negligible.
    """
    mdd = max_drawdown(daily_returns)
    if mdd < 1e-10:
        return 0.0
    return annualized_return(daily_returns) / mdd


def sortino_ratio(daily_returns: pd.Series) -> float:
    """Compute the Sortino ratio: annualized return divided by downside deviation.

    Unlike the Sharpe ratio, the Sortino ratio penalises only negative return
    deviations, not positive ones. This distinction matters for strategies that
    have asymmetric return distributions (e.g., momentum strategies that benefit
    from occasional large positive months).

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Sortino ratio. Returns 0.0 if there are no negative returns or if
        downside deviation is negligible.
    """
    downside = daily_returns[daily_returns < 0]
    if len(downside) == 0:
        return 0.0
    downside_std = downside.std() * np.sqrt(252)
    if downside_std < 1e-10:
        return 0.0
    return annualized_return(daily_returns) / downside_std


def hit_rate(daily_returns: pd.Series) -> float:
    """Compute the monthly hit rate: the fraction of months with positive returns.

    Returns are aggregated to monthly frequency before evaluation. A hit rate
    above 0.5 indicates that the strategy produces positive returns in more than
    half of all calendar months, which is a useful indicator of consistency.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Hit rate as a decimal in [0, 1]. Returns 0.0 if there are no monthly
        observations.
    """
    monthly = daily_returns.resample("ME").sum()
    if len(monthly) == 0:
        return 0.0
    return (monthly > 0).mean()


def profit_factor(daily_returns: pd.Series) -> float:
    """Compute the profit factor: gross monthly profit divided by gross monthly loss.

    The profit factor measures the total gains relative to the total losses
    at monthly resolution. A value above 1.0 indicates that the strategy
    earns more in profitable months than it loses in unprofitable ones.
    Values above 1.5 are generally considered strong for equity strategies.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Profit factor. Returns positive infinity if there are no losing months,
        and 0.0 if gross losses are negligible.
    """
    monthly = daily_returns.resample("ME").sum()
    gross_profit = monthly[monthly > 0].sum()
    gross_loss = abs(monthly[monthly < 0].sum())
    if gross_loss < 1e-10:
        return float("inf")
    return gross_profit / gross_loss


def cvar_95(daily_returns: pd.Series) -> float:
    """Compute the 95 percent Conditional Value at Risk (CVaR) on monthly returns.

    CVaR, also known as Expected Shortfall, is the expected return conditional
    on the return being in the worst 5 percent of observed monthly outcomes.
    It provides a more complete picture of tail risk than Value at Risk (VaR)
    alone, because it describes the average severity of bad outcomes rather than
    just the threshold.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        CVaR as a decimal (typically negative, representing a loss). Returns
        0.0 if there are fewer than 5 monthly observations, as the estimate
        would be unreliable with so few tail samples.
    """
    monthly = daily_returns.resample("ME").sum()
    if len(monthly) < 5:
        return 0.0
    cutoff = monthly.quantile(0.05)
    tail = monthly[monthly <= cutoff]
    if len(tail) == 0:
        return 0.0
    return tail.mean()


def compute_all_metrics(daily_returns: pd.Series) -> Dict[str, float]:
    """Compute all primary and secondary performance metrics in one call.

    This is the standard entry point used by both the backtest engine and the
    walk-forward evaluation module. It returns a flat dictionary suitable for
    insertion into a comparison DataFrame.

    Args:
        daily_returns: Series of daily simple portfolio returns, indexed by date.

    Returns:
        Dictionary mapping metric names to their computed values:
            "Ann. Return"       -- compound annualized return (decimal)
            "Ann. Volatility"   -- annualized return volatility (decimal)
            "Sharpe Ratio"      -- annualized Sharpe ratio (zero risk-free rate)
            "Max Drawdown"      -- maximum peak-to-trough drawdown (positive decimal)
            "Calmar Ratio"      -- annualized return / max drawdown
            "Sortino Ratio"     -- annualized return / downside deviation
            "Hit Rate"          -- fraction of months with positive return
            "Profit Factor"     -- gross monthly profit / gross monthly loss
            "95% CVaR"          -- expected return in worst 5 percent of months
    """
    return {
        "Ann. Return":     annualized_return(daily_returns),
        "Ann. Volatility": annualized_volatility(daily_returns),
        "Sharpe Ratio":    sharpe_ratio(daily_returns),
        "Max Drawdown":    max_drawdown(daily_returns),
        "Calmar Ratio":    calmar_ratio(daily_returns),
        "Sortino Ratio":   sortino_ratio(daily_returns),
        "Hit Rate":        hit_rate(daily_returns),
        "Profit Factor":   profit_factor(daily_returns),
        "95% CVaR":        cvar_95(daily_returns),
    }


if __name__ == "__main__":
    # Self-test: compute metrics on a synthetic return series and print results.
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=500)
    fake_returns = pd.Series(np.random.randn(500) * 0.01 + 0.0003, index=dates)

    metrics = compute_all_metrics(fake_returns)
    print("Self-test metrics on a synthetic return series:")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v:+.4f}")
