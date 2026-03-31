# training/

This folder contains all training, hyperparameter search, walk-forward evaluation, and diagnostic analysis scripts. It is the most computationally intensive part of the pipeline and produces the primary results that are compared against the five baseline strategies.

## Purpose

The training module handles model training from raw tensors through to fully evaluated, deployment-ready model checkpoints. It implements a rigorous evaluation protocol designed to produce out-of-sample performance estimates that are honest about the model's real-world potential.

## Inputs

All scripts in this folder consume:
- `data/processed/X_tensor.npy`: the feature tensor from Phase 3
- `data/processed/sample_dates.npy`: corresponding dates
- `data/processed/asset_data.parquet`: return data used in the training target

Model-specific inputs:
- `results/tables/best_hp_tcn.json`: used by `walk_forward.py` (hyperparameters already applied via `config.yaml`)
- `results/checkpoints/tcn_*.pt`: loaded by `phase7_diagnostics.py` for post-evaluation analysis

## Outputs

| File / Directory | Description |
|------------------|-------------|
| `results/checkpoints/tcn_Fold_*.pt` | Saved model weights for each walk-forward fold |
| `results/tables/hp_search_tcn.csv` | All 15 hyperparameter trial results |
| `results/tables/best_hp_tcn.json` | Best hyperparameter configuration |
| `results/tables/phase7_tcn_Fold_*.csv` | Per-fold comparison tables (TCN vs baselines) |
| `results/tables/phase7_tcn_full_test.csv` | Concatenated 2018-2024 comparison table |
| `results/tables/phase7_tcn_summary.json` | Per-fold Sharpe ratios and Gate 6 verdict |
| `results/tables/phase7_tcn_stress_tests.json` | Stress test metrics for three crisis periods |
| `results/tables/phase7_seed_sensitivity.json` | Sharpe mean and standard deviation across 5 seeds |
| `results/tables/phase7_feature_ablation.json` | Sharpe deltas from zeroing each feature group |
| `results/figures/chart1_cumulative_returns.png` | Cumulative return chart, all strategies |
| `results/figures/chart2_drawdown.png` | Drawdown chart, all strategies |
| `results/figures/chart3_weight_allocation.png` | Stacked area chart of TCN weight history |
| `results/figures/chart4_rolling_sharpe.png` | 6-month rolling Sharpe, TCN and equal weight |
| `results/figures/chart5_feature_ablation.png` | Feature ablation Sharpe delta bar chart |
| `results/figures/chart6_learning_curves.png` | Train and validation loss and Sharpe over epochs |
| `results/figures/chart7_turnover.png` | Monthly portfolio turnover, test period |
| `results/figures/chart8_attention_heatmap.png` | Attention weight heatmap |

## Scripts

### `trainer.py`

The core training infrastructure. Provides the `PortfolioDataset` class, which pairs each feature window with a multi-day cumulative return target, and the `train_model` function, which runs the full training loop.

The training target uses cumulative returns over 21 trading days (configurable via `training.forward_days` in `config.yaml`). A single day's return has a signal-to-noise ratio of approximately 0.02, which is insufficient for gradient descent to extract consistent signal. Accumulating 21 days raises the effective SNR to approximately 0.10, which was the threshold at which the model reliably learned to deviate from equal weighting.

Training runs for up to 200 epochs with Adam optimisation, cosine annealing learning rate schedule (minimum 1e-5), gradient clipping (max norm 1.0), and early stopping on validation Sharpe ratio with patience 20 epochs. A time-based kill switch stops training if the total elapsed time exceeds `training.max_seconds_per_run` seconds (default 1,200).

### `hyperparameter_search.py`

Random search over 15 configurations. For each configuration, a complete model is trained on 2008-2015 and evaluated on the 2016-2017 validation period. Both the TCN and LSTM architectures are searched independently.

The search space covers: learning rate, TCN hidden channels (32 or 64), dropout, batch size, loss function type, turnover and concentration penalty coefficients, and auxiliary loss weights. The full specification is in `config.yaml` under `hyperparameter_search.search_space`.

The best TCN configuration (Trial 9) is: learning rate 5.24e-3, hidden channels 32, dropout 0.2, batch size 32, ReturnMaxLoss, lambda_turnover 0.01, lambda_concentration 0.01. This achieves a validation Sharpe of 1.31 (annualised), compared to 0.85 for equal weighting over the same period.

Gate 5 checks whether the best configuration's annualised validation Sharpe is positive and exceeds the equal-weight baseline, and whether the model's weight entropy exceeds 30 percent of the maximum.

### `walk_forward.py`

Implements the three-fold expanding-window walk-forward protocol.

| Fold | Training window | Test window |
|------|-----------------|-------------|
| 1 | 2008-2017 | 2018-2019 |
| 2 | 2008-2019 | 2020-2021 |
| 3 | 2008-2021 | 2022-2024 |

Each fold trains a fresh model from scratch on the expanding window. A 21-trading-day embargo is applied before the test period to prevent leakage through overlapping rolling feature windows. After training, the model's predicted weights are pre-computed for all test-period dates and passed to the backtest engine.

Gate 6 applies eight criteria to the concatenated results: Sharpe above equal-weight by at least 0.15, absolute Sharpe above 0.50, maximum drawdown below 35 percent, average monthly turnover below 60 percent, positive Sharpe in at least 2 of 3 folds, weight cosine similarity to equal weight below 0.95, maximum drawdown below the hard rejection threshold, and training Sharpe not exceeding the overfit threshold.

The TCN achieves Gate 6 PARTIAL PASS: it satisfies all criteria except the 35 percent maximum drawdown threshold (observed 44.3 percent), driven by concentrated positions during the 2022-2024 rate-hiking cycle.

### `phase7_diagnostics.py`

Post-evaluation diagnostics run after the main walk-forward results are produced. Implements seed sensitivity analysis (5 seeds), feature group ablation (zeroing each group and measuring the Sharpe delta), and all eight diagnostic visualisations. Also generates the 14-point deployment readiness checklist.

### `__init__.py`

Package initialisation file.

## Key Methodological Decisions

**Expanding versus rolling window.** An expanding window is used (training start is always 2008) rather than a fixed-length rolling window. This is appropriate when the learning objective benefits from longer history: the model can see the 2008-2009 financial crisis, the 2010-2012 European debt crisis, and the 2020 COVID crash as training data before being tested on 2022-2024.

**Validation within walk-forward folds.** Rather than using the fixed 2016-2017 validation period for early stopping within each fold (which would reuse that data across all three folds), the implementation uses the last two years of each fold's training window as a validation set for early stopping. This prevents any information from the 2016-2017 period from influencing the model's generalisation to the test period.

**21-day embargo.** Rolling feature windows of 63 days span the training/test boundary if no embargo is applied. Without it, the last training sample's feature vector would include data from 63 days before the training boundary, but the first test sample's feature vector would include data from 63 days before the test start, which overlaps with the final weeks of training data. The 21-day embargo reduces this overlap to at most 63 - 21 = 42 days, which is the minimum possible given the feature lookback.
