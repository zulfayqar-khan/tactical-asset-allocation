"""
run_all.py -- Orchestrator for the full Tactical Asset Allocation pipeline.

This script runs every phase of the TTA system in the correct order, from raw data
download through to final walk-forward evaluation and diagnostic visualisations.
Each phase is timed and its output is logged to the console.

Usage:
    python run_all.py            # Full pipeline (~90-150 minutes on CPU)
    python run_all.py --quick    # Smoke-test on 5 assets (~5 minutes)

The --quick flag overrides the config to use a reduced asset universe and a shorter
date range, writing all outputs to data/processed_quick/ and results_quick/. This
is useful for verifying that the pipeline runs end-to-end on a new machine before
committing to a full run.

All random seeds are fixed via utils.set_seeds() at the start of each phase.
Results are reproducible on the same OS and Python environment to within +-0.01
Sharpe ratio. See README.md for cross-platform reproducibility caveats.
"""

import argparse
import copy
import logging
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path regardless of working directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils import load_config, set_seeds, ensure_directories

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Quick-mode configuration patch
# ---------------------------------------------------------------------------

# These five DJIA tickers span different sectors and provide enough cross-
# sectional variation to exercise all feature groups and the model forward pass
# without requiring the full 30-asset computation.
QUICK_TICKERS = ["AAPL", "JPM", "JNJ", "XOM", "WMT"]

QUICK_OVERRIDES = {
    # Shorter history: 6 years (2018-2024) is enough for one train/test cycle.
    "data": {
        "start_date": "2018-01-01",
        "end_date": "2023-12-31",
        "tickers": QUICK_TICKERS,
    },
    # Compressed walk-forward splits to match the shorter date range.
    "splits": {
        "initial_train": {"start": "2018-01-01", "end": "2020-12-31"},
        "validation":    {"start": "2021-01-01", "end": "2021-12-31"},
        "test_fold_1":   {"start": "2022-01-01", "end": "2022-12-31"},
        "test_fold_2":   {"start": "2022-01-01", "end": "2022-12-31"},
        "test_fold_3":   {"start": "2023-01-01", "end": "2023-12-31"},
        "embargo_days": 21,
    },
    # Redirect all outputs to quick-mode directories.
    "paths": {
        "raw_data":        "data/raw_quick",
        "processed_data":  "data/processed_quick",
        "results":         "results_quick",
        "figures":         "results_quick/figures",
        "tables":          "results_quick/tables",
        "checkpoints":     "results_quick/checkpoints",
    },
    # Reduce training budget for speed.
    "training": {
        "max_epochs": 30,
        "early_stopping_patience": 10,
        "max_seconds_per_run": 300,
        "forward_days": 5,
    },
    # Reduce hyperparameter search budget.
    "hyperparameter_search": {
        "max_configurations": 3,
    },
}


def build_quick_config(base_config: dict) -> dict:
    """Apply quick-mode overrides to the base configuration.

    Performs a shallow update of each top-level section, preserving all keys
    that are not explicitly overridden (e.g., feature hyperparameters, model
    architecture, loss function settings).

    Args:
        base_config: Configuration dictionary loaded from config.yaml.

    Returns:
        A deep-copied configuration dictionary with quick-mode values applied.
    """
    config = copy.deepcopy(base_config)

    for section, overrides in QUICK_OVERRIDES.items():
        if section not in config:
            config[section] = {}
        if isinstance(overrides, dict):
            config[section].update(overrides)
        else:
            config[section] = overrides

    return config


# ---------------------------------------------------------------------------
# Phase runner helper
# ---------------------------------------------------------------------------

def run_phase(name: str, func, *args, **kwargs):
    """Execute a pipeline phase function, measure its duration, and log the result.

    Args:
        name: Human-readable phase name used in log messages.
        func: Callable to execute. Must accept positional and keyword arguments
              as provided in *args and **kwargs.
        *args: Positional arguments forwarded to func.
        **kwargs: Keyword arguments forwarded to func.

    Returns:
        Whatever func returns (ignored by the orchestrator but available to the
        caller if needed).

    Raises:
        Propagates any exception raised by func after logging it.
    """
    logger.info("")
    logger.info("=" * 70)
    logger.info("STARTING: %s", name)
    logger.info("=" * 70)
    t0 = time.time()
    try:
        result = func(*args, **kwargs)
        elapsed = time.time() - t0
        logger.info("COMPLETED: %s in %.1f seconds (%.1f minutes)", name, elapsed, elapsed / 60)
        return result
    except Exception as exc:
        elapsed = time.time() - t0
        logger.error("FAILED: %s after %.1f seconds — %s", name, elapsed, exc)
        raise


# ---------------------------------------------------------------------------
# Main orchestration entry point
# ---------------------------------------------------------------------------

def main():
    """Parse arguments, load configuration, and run the full pipeline.

    Exit codes:
        0   All phases completed successfully.
        1   One or more phases raised an unhandled exception.
    """
    parser = argparse.ArgumentParser(
        description="Tactical Asset Allocation pipeline orchestrator."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Run the pipeline in quick mode using 5 assets and a compressed "
            "date range (~5 minutes). Outputs go to results_quick/."
        ),
    )
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # Load and (optionally) patch configuration
    # -----------------------------------------------------------------------
    base_config = load_config()

    if args.quick:
        config = build_quick_config(base_config)
        logger.info("Quick mode enabled: %d assets, date range %s to %s",
                    len(config["data"]["tickers"]),
                    config["data"]["start_date"],
                    config["data"]["end_date"])
    else:
        config = base_config
        logger.info("Full pipeline mode: %d assets, date range %s to %s",
                    len(config["data"]["tickers"]),
                    config["data"]["start_date"],
                    config["data"]["end_date"])

    set_seeds(config)
    ensure_directories(config)

    pipeline_start = time.time()
    phase_times = {}

    # -----------------------------------------------------------------------
    # Phase 2 -- Data download and cleaning
    # Downloads DJIA OHLCV data from Yahoo Finance, cleans it, computes
    # returns, and saves asset_data.parquet + market_data.parquet.
    # Gate 1: no NaN values, correct date coverage.
    # -----------------------------------------------------------------------
    try:
        from data.download import run_pipeline as run_data_pipeline

        # Inject the (potentially patched) config so the data module uses
        # the correct paths and ticker list.
        import data.download as _data_mod
        _orig_load = _data_mod.load_config
        _data_mod.load_config = lambda *a, **kw: config

        t0 = time.time()
        run_phase("Phase 2: Data Download and Cleaning", run_data_pipeline)
        phase_times["data"] = time.time() - t0

        _data_mod.load_config = _orig_load
    except Exception:
        logger.error("Pipeline aborted at Phase 2.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Phase 3a -- Feature engineering
    # Computes 24 features per asset per day across 4 groups (A-D), applies
    # rolling z-score normalisation, and saves features_normalized.parquet
    # and X_tensor.npy.
    # -----------------------------------------------------------------------
    try:
        from features.engineering import run_feature_pipeline
        import features.engineering as _feat_mod

        _orig_load = _feat_mod.load_config
        _feat_mod.load_config = lambda *a, **kw: config

        t0 = time.time()
        run_phase("Phase 3a: Feature Engineering", run_feature_pipeline)
        phase_times["features"] = time.time() - t0

        _feat_mod.load_config = _orig_load
    except Exception:
        logger.error("Pipeline aborted at Phase 3a.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Phase 3b -- Feature validation (Gate 2)
    # Runs the truncation test for look-ahead bias. Any mismatch between
    # features computed on the full and truncated datasets indicates leakage
    # and halts the pipeline.
    # -----------------------------------------------------------------------
    try:
        from features.validation import run_validation
        import features.validation as _val_mod

        _orig_load = _val_mod.load_config
        _val_mod.load_config = lambda *a, **kw: config

        t0 = time.time()
        run_phase("Phase 3b: Feature Leakage Validation (Gate 2)", run_validation)
        phase_times["validation"] = time.time() - t0

        _val_mod.load_config = _orig_load
    except Exception:
        logger.error("Pipeline aborted at Phase 3b.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Phase 4 -- Baseline strategies (Gate 3)
    # Runs all five baselines (equal weight, mean-variance, momentum,
    # buy-and-hold, risk parity) on each test fold and the concatenated
    # 2018-2024 period. Saves metric tables and verifies plausible values.
    # -----------------------------------------------------------------------
    try:
        from baselines.run_baselines import run_phase4
        import baselines.run_baselines as _base_mod

        _orig_load = _base_mod.load_config
        _base_mod.load_config = lambda *a, **kw: config

        t0 = time.time()
        run_phase("Phase 4: Baseline Strategies (Gate 3)", run_phase4)
        phase_times["baselines"] = time.time() - t0

        _base_mod.load_config = _orig_load
    except Exception:
        logger.error("Pipeline aborted at Phase 4.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Phase 6 -- Hyperparameter search (Gate 5)
    # Random search over 15 configurations (3 in quick mode). Evaluates each
    # on the 2016-2017 validation set and selects the configuration with the
    # highest validation Sharpe ratio. Saves results to tables/.
    # -----------------------------------------------------------------------
    try:
        from training.hyperparameter_search import (
            run_hyperparameter_search,
            run_gate5_check,
            save_search_results,
        )
        import training.hyperparameter_search as _hp_mod

        _orig_load = _hp_mod.load_config
        _hp_mod.load_config = lambda *a, **kw: config

        def _run_hp_search():
            tcn_results = run_hyperparameter_search(config, model_type="tcn")
            save_search_results(tcn_results, config)
            run_gate5_check(tcn_results)

            lstm_results = run_hyperparameter_search(config, model_type="lstm")
            save_search_results(lstm_results, config)
            run_gate5_check(lstm_results)

        t0 = time.time()
        run_phase("Phase 6: Hyperparameter Search (Gate 5)", _run_hp_search)
        phase_times["hp_search"] = time.time() - t0

        _hp_mod.load_config = _orig_load
    except Exception:
        logger.error("Pipeline aborted at Phase 6.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Phase 7a -- Walk-forward evaluation (Gate 6)
    # Trains the TCN model from scratch on each of three expanding training
    # windows, backtests each fold with transaction costs, and checks all
    # Gate 6 criteria (Sharpe vs equal weight, max drawdown, turnover,
    # fold stability, seed stability).
    # -----------------------------------------------------------------------
    try:
        from training.walk_forward import (
            run_walk_forward,
            run_stress_tests,
            run_gate6_checks,
            save_results,
        )
        import training.walk_forward as _wf_mod

        _orig_load = _wf_mod.load_config
        _wf_mod.load_config = lambda *a, **kw: config

        def _run_walk_forward():
            tcn_results = run_walk_forward(config, model_type="tcn")
            stress = run_stress_tests(tcn_results, config)
            gate6 = run_gate6_checks(tcn_results, config, stress)
            save_results(tcn_results, stress, gate6, config)

        t0 = time.time()
        run_phase("Phase 7a: Walk-Forward Evaluation (Gate 6)", _run_walk_forward)
        phase_times["walk_forward"] = time.time() - t0

        _wf_mod.load_config = _orig_load
    except Exception:
        logger.error("Pipeline aborted at Phase 7a.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Phase 7b -- Diagnostics and visualisations
    # Runs seed sensitivity analysis, feature group ablation study, and
    # produces all eight diagnostic charts. Also evaluates the 14-point
    # deployment readiness checklist.
    # -----------------------------------------------------------------------
    try:
        from training.phase7_diagnostics import run_phase7_diagnostics
        import training.phase7_diagnostics as _diag_mod

        _orig_load = _diag_mod.load_config
        _diag_mod.load_config = lambda *a, **kw: config

        t0 = time.time()
        run_phase("Phase 7b: Diagnostics and Visualisations", run_phase7_diagnostics)
        phase_times["diagnostics"] = time.time() - t0

        _diag_mod.load_config = _orig_load
    except Exception:
        # Diagnostics are non-critical: a plotting failure should not abort
        # the pipeline when walk-forward results have already been saved.
        logger.warning("Phase 7b diagnostics encountered an error. "
                       "Results from Phase 7a are still valid.")
        phase_times["diagnostics"] = 0.0

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    total_elapsed = time.time() - pipeline_start

    logger.info("")
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)
    logger.info("Mode: %s", "QUICK" if args.quick else "FULL")
    logger.info("")
    logger.info("Phase timings:")
    for phase_name, seconds in phase_times.items():
        logger.info("  %-25s  %6.1f s  (%4.1f min)", phase_name, seconds, seconds / 60)
    logger.info("")
    logger.info("Total elapsed: %.1f seconds (%.1f minutes)", total_elapsed, total_elapsed / 60)

    # Print the key result if available.
    _print_key_result(config)

    logger.info("=" * 70)
    logger.info("")
    logger.info("Output locations:")
    logger.info("  Metric tables   : %s", PROJECT_ROOT / config["paths"]["tables"])
    logger.info("  Figures         : %s", PROJECT_ROOT / config["paths"]["figures"])
    logger.info("  Model weights   : %s", PROJECT_ROOT / config["paths"]["checkpoints"])
    logger.info("")


def _print_key_result(config: dict) -> None:
    """Read and print the key result from the saved summary JSON, if available.

    Args:
        config: Full configuration dictionary (used to locate tables directory).
    """
    import json

    tables_path = PROJECT_ROOT / config["paths"]["tables"]
    summary_path = tables_path / "phase7_tcn_summary.json"

    if not summary_path.exists():
        return

    try:
        with open(summary_path) as f:
            summary = json.load(f)

        logger.info("")
        logger.info("KEY RESULTS (TCN + Attention, out-of-sample 2018-2024):")
        concat = summary.get("concat_metrics", {})
        if concat:
            logger.info("  Annualized Return   : %+.1f%%", concat.get("Ann. Return", 0) * 100)
            logger.info("  Annualized Sharpe   : %.3f", concat.get("Sharpe Ratio", 0))
            logger.info("  Max Drawdown        : %.1f%%", concat.get("Max Drawdown", 0) * 100)

        fold_sharpes = summary.get("fold_sharpes", [])
        if fold_sharpes:
            logger.info("  Per-fold Sharpe     : %s",
                        ", ".join(f"{f['sharpe']:.3f}" for f in fold_sharpes))

        gate_status = "PASS" if summary.get("gate6_passed") else "FAIL"
        logger.info("  Gate 6 verdict      : %s", gate_status)
    except Exception:
        pass  # Summary printing is best-effort; do not abort on parse errors.


if __name__ == "__main__":
    main()
