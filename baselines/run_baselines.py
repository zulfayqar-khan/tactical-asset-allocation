"""
baselines/run_baselines.py -- Run all five baseline strategies and produce metrics.

Phase 4: Baselines. This script executes all five baseline portfolio strategies
(equal weight, mean-variance, momentum, buy-and-hold, and risk parity) over
each of the three test folds and the concatenated 2018-2024 test period.

For each period, the script:
    1. Calls the backtest engine for each strategy.
    2. Assembles a comparison table of all nine performance metrics.
    3. Saves the table as a CSV file in the results/tables/ directory.
    4. Applies Gate 3 sanity checks to verify the baseline implementations.

Gate 3 checks:
    - Equal-weight Sharpe ratio is within a plausible range (0.1 to 1.2).
    - All five strategies produce valid (non-NaN) metric values.
    - Buy-and-hold has near-zero turnover (confirms the no-rebalancing logic).
    - No baseline achieves a Sharpe ratio above 3.0 (which would indicate a bug).

The equal-weight Sharpe on the full test period establishes the primary benchmark
that the deep learning model must exceed by at least 0.15 Sharpe points (Gate 6
criterion). The mean-variance Sharpe is the secondary benchmark.

Runnable standalone: python baselines/run_baselines.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from utils import load_config, set_seeds, ensure_directories
from backtesting.engine import run_backtest, load_backtest_data
from baselines.equal_weight import equal_weight_func
from baselines.mean_variance import mean_variance_func
from baselines.momentum import momentum_func
from baselines.buy_and_hold import buy_and_hold_func
from baselines.risk_parity import risk_parity_func

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# Registry of all baseline strategies, mapping display names to weight functions.
# The order determines the column order in comparison tables.
STRATEGIES = {
    "Equal Weight": equal_weight_func,
    "Mean-Variance": mean_variance_func,
    "Momentum": momentum_func,
    "Buy & Hold": buy_and_hold_func,
    "Risk Parity": risk_parity_func,
}


def run_all_baselines(
    config: Dict[str, Any],
    returns_wide: pd.DataFrame,
    open_prices_wide: pd.DataFrame,
    start_date: str,
    end_date: str,
    period_name: str,
) -> Dict[str, Dict[str, Any]]:
    """Run all five baseline strategies over a specified evaluation period.

    Calls the backtest engine for each strategy in sequence and collects the
    results in a dictionary. Each strategy receives the same data, date range,
    and configuration, ensuring a fair comparison.

    Args:
        config: Full configuration dictionary.
        returns_wide: DataFrame of daily simple returns (dates x tickers).
        open_prices_wide: DataFrame of open prices (dates x tickers).
        start_date: Evaluation period start date (YYYY-MM-DD).
        end_date: Evaluation period end date (YYYY-MM-DD).
        period_name: Human-readable label for log output.

    Returns:
        Dictionary mapping strategy display name to its backtest result
        dictionary (as returned by backtesting.engine.run_backtest).
    """
    logger.info("--- %s: %s to %s ---", period_name, start_date, end_date)
    results = {}

    for name, func in STRATEGIES.items():
        result = run_backtest(
            weight_func=func,
            returns_wide=returns_wide,
            open_prices_wide=open_prices_wide,
            config=config,
            start_date=start_date,
            end_date=end_date,
            name=name,
        )
        results[name] = result

    return results


def build_comparison_table(
    all_results: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    """Assemble a metrics comparison table from a collection of backtest results.

    Extracts the metrics dictionary from each backtest result and arranges
    strategies as columns and metrics as rows. Strategies with missing or
    failed backtests are silently excluded.

    Args:
        all_results: Dictionary mapping strategy name to backtest result dict.
                     Each result dict must contain a "metrics" key.

    Returns:
        DataFrame with metric names as the index and strategy names as columns.
    """
    metrics_dict = {}
    for name, result in all_results.items():
        if result and "metrics" in result:
            metrics_dict[name] = result["metrics"]

    return pd.DataFrame(metrics_dict)


def run_phase4() -> None:
    """Execute the full Phase 4 baselines pipeline.

    Runs all five baseline strategies on each of the three test folds and on
    the concatenated 2018-2024 period. Saves metric tables and applies Gate 3
    checks.
    """
    config = load_config()
    set_seeds(config)
    ensure_directories(config)

    tables_path = PROJECT_ROOT / config["paths"]["tables"]
    splits = config["splits"]

    logger.info("=" * 70)
    logger.info("PHASE 4 -- BASELINE STRATEGIES")
    logger.info("=" * 70)

    # Load price and return data in wide format.
    returns_wide, open_prices_wide = load_backtest_data(config)
    logger.info("Loaded returns: %s", returns_wide.shape)

    # Define all evaluation periods: three individual folds plus the full span.
    periods = {
        "Test Fold 1 (2018-2019)": (
            splits["test_fold_1"]["start"], splits["test_fold_1"]["end"],
        ),
        "Test Fold 2 (2020-2021)": (
            splits["test_fold_2"]["start"], splits["test_fold_2"]["end"],
        ),
        "Test Fold 3 (2022-2024)": (
            splits["test_fold_3"]["start"], splits["test_fold_3"]["end"],
        ),
        "Full Test (2018-2024)": (
            splits["test_fold_1"]["start"], splits["test_fold_3"]["end"],
        ),
    }

    all_tables = {}

    for period_name, (start, end) in periods.items():
        results = run_all_baselines(
            config, returns_wide, open_prices_wide, start, end, period_name,
        )

        table = build_comparison_table(results)
        all_tables[period_name] = table

        # Save table with a filesystem-safe filename.
        safe_name = (period_name
                     .replace(" ", "_")
                     .replace("(", "")
                     .replace(")", "")
                     .replace("-", "_"))
        csv_path = tables_path / f"baselines_{safe_name}.csv"
        table.to_csv(csv_path, float_format="%.6f")
        logger.info("Saved %s to %s", period_name, csv_path)
        logger.info("\n%s\n%s", period_name, table.round(4).to_string())

    # --- GATE 3 VERDICT ---
    logger.info("=" * 70)
    logger.info("GATE 3 -- BASELINE SANITY CHECK")
    logger.info("=" * 70)

    full_test_table = all_tables["Full Test (2018-2024)"]
    ew_sharpe = full_test_table.loc["Sharpe Ratio", "Equal Weight"]

    logger.info("  Equal-weight Sharpe (full test): %.3f", ew_sharpe)

    checks = []

    # Check 1: The equal-weight Sharpe should fall in a plausible range for
    # DJIA equities over this period. Values outside [0.1, 1.2] suggest a
    # data error or configuration problem.
    ew_plausible = 0.1 <= ew_sharpe <= 1.2
    checks.append(("Equal-weight Sharpe in plausible range [0.1, 1.2]", ew_plausible))

    # Check 2: All five strategies must produce valid (finite) metric values.
    all_valid = not full_test_table.loc["Sharpe Ratio"].isna().any()
    checks.append(("All baselines produce valid metrics", all_valid))

    # Check 3: Buy-and-hold should have near-zero turnover after inception.
    bh_turnover = full_test_table.loc["Avg Monthly Turnover", "Buy & Hold"]
    bh_ok = bh_turnover < 0.01
    checks.append(("Buy and Hold has near-zero turnover", bh_ok))

    # Check 4: No baseline should have a Sharpe ratio above 3.0.
    # A value that high on a 6-year sample would indicate a look-ahead bug.
    max_sharpe = full_test_table.loc["Sharpe Ratio"].max()
    no_bug = max_sharpe < 3.0
    checks.append(("No baseline Sharpe above 3.0", no_bug))

    all_passed = all(result for _, result in checks)

    for name, result in checks:
        status = "PASS" if result else "FAIL"
        logger.info("  [%s] %s", status, name)

    logger.info("=" * 70)
    if all_passed:
        logger.info(
            "GATE 3: PASS -- Baseline implementations are producing sensible results.",
        )
        logger.info(
            "  Equal-weight Sharpe: %.3f  (target for deep learning model: >= %.3f)",
            ew_sharpe, ew_sharpe + 0.15,
        )
    else:
        failed = [name for name, result in checks if not result]
        logger.error("GATE 3: FAIL -- %s", "; ".join(failed))
    logger.info("=" * 70)

    # Print the full comparison table for the test period.
    logger.info("\nFULL TEST PERIOD COMPARISON TABLE:")
    print("\n" + full_test_table.round(4).to_string() + "\n")


if __name__ == "__main__":
    run_phase4()
