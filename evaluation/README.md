# evaluation/

This folder serves as a Python package namespace for the evaluation layer of the pipeline. It contains no independent logic of its own; all evaluation functionality is deliberately distributed across the modules that produce the results being evaluated, as described below.

## Purpose

The evaluation architecture in this project follows the principle that evaluation logic belongs as close as possible to the process that generates the results. Rather than aggregating all evaluation code in a single module, the pipeline separates the three distinct concerns of evaluation across the subsystems most suited to each.

This design has two advantages. First, it reduces the risk of inconsistency between the code that generates a result and the code that evaluates it. Second, it allows each evaluation component to be developed, tested, and maintained alongside the subsystem it measures, rather than as an afterthought in a separate module.

## Where Evaluation Logic Resides

### Performance Metric Computation

**Location:** `backtesting/metrics.py`

All nine standardised performance metrics (annualised return, annualised volatility, Sharpe ratio, maximum drawdown, Calmar ratio, Sortino ratio, hit rate, profit factor, and 95 percent conditional value at risk) are computed by `metrics.compute_all_metrics()`. This function accepts any daily return series and returns a consistent dictionary of metrics, regardless of which strategy produced the returns. By centralising metric definitions in the backtesting layer, the project guarantees that every strategy is evaluated with identical formulas and identical assumptions (252 trading days per year, zero risk-free rate).

### Backtest Simulation and Execution Modelling

**Location:** `backtesting/engine.py`

The backtest engine provides the simulation environment in which all strategies are evaluated. It enforces the shared execution model (signal generation at end of day, trade execution at next-day open), applies a uniform transaction cost of 10 basis points per unit of one-way turnover, and enforces portfolio constraints (long-only, maximum 30 percent single-asset weight, full investment). All strategy comparisons are conducted through this engine to ensure that no strategy receives more favourable execution treatment than another.

### Walk-Forward Out-of-Sample Evaluation

**Location:** `training/walk_forward.py`

The primary evaluation protocol for the deep learning model is the three-fold expanding-window walk-forward procedure. This script trains a fresh model on each expanding training window, applies the 21-trading-day embargo, generates predicted weights for each test period using only information available at the time of prediction, and computes performance metrics against the five baseline strategies over each test fold. The concatenated 2018-2024 results and the Gate 6 pass/fail verdict are produced here.

### Diagnostic and Robustness Evaluation

**Location:** `training/phase7_diagnostics.py`

Post-evaluation robustness checks are implemented in the diagnostics module. These include seed sensitivity analysis (five independent seeds), feature group ablation (zeroing each of the four feature groups in turn and measuring the Sharpe degradation), stress testing over the 2020 COVID crash, 2022 rate-hiking cycle, and 2008 financial crisis, and the 14-point deployment readiness checklist. Eight diagnostic visualisations are also generated here.

## Gate System

The pipeline enforces six quality gates at defined checkpoints. These are not implemented in this folder but are documented here for reference as they constitute the formal evaluation framework of the project.

| Gate | Location | Checks |
|------|----------|--------|
| Gate 1 | `data/download.py` | Data completeness: sufficient history, no excessive gaps, expected asset count |
| Gate 2 | `features/validation.py` | No look-ahead bias in features; feature tensor shape and NaN checks |
| Gate 3 | `baselines/run_baselines.py` | Baseline sanity: at least one baseline achieves a positive Sharpe ratio over the test period |
| Gate 4 | `features/engineering.py` | Feature normalization bounds: all values within the expected range after clipping |
| Gate 5 | `training/hyperparameter_search.py` | Best hyperparameter configuration achieves positive validation Sharpe exceeding equal-weight baseline |
| Gate 6 | `training/walk_forward.py` | Eight-criterion walk-forward evaluation gate; TCN achieves Partial Pass (all criteria except the 35 percent maximum drawdown threshold) |

## Contents

| File | Description |
|------|-------------|
| `__init__.py` | Package initialisation file; no exports |
| `README.md` | This file |
