# Tactical Asset Allocation with Temporal Convolutional Networks

A rigorous, end-to-end deep learning system for dynamic portfolio allocation across DJIA constituent equities. The central question this project addresses is whether a Temporal Convolutional Network with self-attention can produce superior risk-adjusted returns compared to the full suite of classical portfolio strategies on genuinely out-of-sample data spanning 2018 to 2024.

The system is designed to institutional research standards: all feature normalisation uses strictly backward-looking rolling windows, transaction costs are incorporated in both the training objective and the backtest engine, walk-forward validation enforces a trading-day embargo between training and test periods, and all portfolio constraints are enforced within the network architecture rather than as post-processing steps.

---

## Results (2018 to 2024, out-of-sample)

| Strategy | Sharpe Ratio | Annualised Return | Maximum Drawdown |
|---|---:|---:|---:|
| Equal Weight | 0.883 | 17.0% | 32.5% |
| Mean-Variance | 1.133 | 24.0% | 30.7% |
| Momentum | 0.882 | 16.9% | 31.5% |
| Buy and Hold | 1.013 | 20.6% | 31.5% |
| Risk Parity | 0.857 | 15.4% | 31.7% |
| **TCN + Attention** | **1.169** | **33.7%** | **44.3%** |

The TCN achieves the highest Sharpe ratio and annualised return across all strategies. Its maximum drawdown of 44.3 percent exceeds the conservative 35 percent threshold set in the evaluation protocol, driven primarily by concentrated equity positions during the 2022 to 2024 rate-hiking cycle. Per-fold Sharpe ratios are 0.80 (2018 to 2019), 1.31 (2020 to 2021), and 1.31 (2022 to 2024), demonstrating consistent positive performance across all three test windows.

---

## Motivation

Classical portfolio construction methods such as Markowitz mean-variance optimisation are based on estimated moments of return distributions. These estimates are notoriously unstable over short windows and tend to produce portfolios that are highly sensitive to estimation error, particularly the covariance matrix. Rule-based methods such as momentum and risk parity rely on a small number of hand-crafted signals and cannot adapt to changing market regimes.

Deep learning offers an alternative: a model trained on a rich feature representation of market conditions can, in principle, learn to recognise the regimes and asset dynamics that matter for portfolio construction, without requiring the analyst to specify those relationships in advance. The cost is sample efficiency and interpretability. This project investigates whether that trade-off is favourable for a 30-asset universe over a six-year out-of-sample evaluation period.

The five classical baselines are not strawmen. Equal-weight allocation has been shown to be surprisingly competitive with optimised portfolios in academic research (DeMiguel, Garlappi, and Uppal, 2009). Mean-variance optimisation represents the theoretical optimum under classical assumptions. Beating this set of benchmarks on a risk-adjusted basis is the minimum credible bar for claiming that the neural network adds value.

---

## Methodology

### Data and Universe

The universe consists of 30 equities drawn from the DJIA composition as of the end of 2024. Daily OHLCV data is downloaded from Yahoo Finance for the period 2008 to 2024. Data quality checks enforce a maximum gap tolerance and a minimum history requirement before any ticker is accepted into the pipeline.

### Feature Engineering

Each asset is described by 24 features per trading day, organised into four groups.

**Group A (9 features):** Price-based signals capturing trend and momentum across multiple time horizons, including log returns at 1, 5, and 21 days; position relative to 20, 50, and 200-day moving averages; Bollinger Band position; 14-day RSI; and a MACD crossover indicator.

**Group B (4 features):** Volatility regime characterisation using 21-day and 63-day realised volatility, the Garman-Klass range-based estimator, and the ratio of short-term to long-term volatility.

**Group C (2 features per asset, plus 5 shared components):** Cross-sectional features describing each asset's return rank and z-score within the universe on each day, plus five PCA components derived from the rolling 63-day pairwise correlation matrix.

**Group D (9 features, shared across all assets):** Market regime indicators including the VIX level, S&P 500 drawdown from peak, yield curve slope, and market breadth.

All features are normalised using a rolling z-score with a 252-day backward-looking window and clipped to the range minus 3 to plus 3. The final input tensor has shape (number of samples, 63, 720), where 63 is the lookback window in trading days and 720 is the product of 30 assets and 24 features.

### Model Architecture

The primary model is a Temporal Convolutional Network with single-head self-attention, comprising 141,403 trainable parameters. Four TCN blocks with dilation factors 1, 2, 4, and 8 apply dilated causal convolutions to the input sequence. A temporal self-attention layer then summarises the TCN output into a single context vector, which is passed to a two-layer portfolio head.

The output layer uses a sigmoid-normalise procedure rather than the softmax activation used in most neural portfolio models. For a 30-asset universe, softmax provides a gradient of approximately 0.033 per asset, whereas sigmoid-normalise provides approximately 0.25 per asset. This seven-fold difference in gradient magnitude was found to be essential for preventing the model from converging to equal weights during training.

Portfolio constraints (non-negative weights, weights summing to 1, maximum 30 percent single-asset allocation) are enforced within the forward pass at the architecture level.

### Training Objective

The training target is the 21-day forward cumulative return for each sample. Using single-day returns produces a signal-to-noise ratio of approximately 0.02, which is insufficient for gradient descent to extract a consistent signal. Accumulating 21 days raises the effective SNR to approximately 0.10, which was the threshold at which the model reliably learned to deviate from equal weighting.

The selected loss function (ReturnMaxLoss) minimises the negative mean portfolio return, augmented by a turnover penalty and a concentration penalty, with transaction costs of 10 basis points per unit of turnover deducted from portfolio returns before computing the objective.

### Evaluation Protocol

The primary evaluation uses a three-fold expanding-window walk-forward protocol.

| Fold | Training Window | Test Window |
|------|----------------|-------------|
| 1 | 2008 to 2017 | 2018 to 2019 |
| 2 | 2008 to 2019 | 2020 to 2021 |
| 3 | 2008 to 2021 | 2022 to 2024 |

Each fold trains a fresh model from scratch. A 21-trading-day embargo is applied between the end of training data and the start of the test period to prevent leakage through overlapping rolling feature windows. All strategies are evaluated through the same backtest engine with the same execution model (signal at end of day, execution at next-day open) and the same transaction cost model.

---

## Repository Structure

```
tactical-asset-allocation/
├── run_all.py                    Entry point; orchestrates the full pipeline
├── config.yaml                   All hyperparameters, seeds, file paths, and thresholds
├── requirements.txt              Pinned package versions
├── utils.py                      Shared utilities: config loading, seed setting, directory creation
│
├── data/                         Phase 2: data acquisition and cleaning
│   └── download.py
│
├── features/                     Phase 3: feature engineering and leakage validation
│   ├── engineering.py
│   └── validation.py
│
├── models/                       Neural network architectures and loss functions
│   ├── tcn_attention.py          TCN with self-attention (primary model, 141,403 parameters)
│   ├── lstm_allocator.py         LSTM comparison model
│   └── losses.py                 ReturnMax, Sharpe, and mean-variance utility losses
│
├── training/                     Phase 6 to 7: hyperparameter search, walk-forward, diagnostics
│   ├── trainer.py                Core training loop with early stopping
│   ├── hyperparameter_search.py  Random search over 15 configurations (Gate 5)
│   ├── walk_forward.py           Three-fold expanding-window evaluation (Gate 6)
│   └── phase7_diagnostics.py     Seed sensitivity, feature ablation, visualisations
│
├── baselines/                    Phase 4: five classical portfolio strategies
│   ├── equal_weight.py
│   ├── mean_variance.py
│   ├── momentum.py
│   ├── buy_and_hold.py
│   ├── risk_parity.py
│   └── run_baselines.py          Orchestration and Gate 3 checks
│
├── backtesting/                  Shared evaluation infrastructure
│   ├── engine.py                 Backtest simulation engine
│   └── metrics.py                Nine standardised performance metrics
│
├── evaluation/                   Package namespace; evaluation logic resides in backtesting/ and training/
│
└── results/
    ├── figures/                  Eight diagnostic charts
    ├── tables/                   CSV metric tables and JSON result files
    └── checkpoints/              Saved model weights (.pt files, one per fold)
```

Each subfolder contains a `README.md` with full documentation of its inputs, outputs, scripts, and key design decisions.

---

## Setup

**Requirements:** Python 3.11, 8 GB RAM minimum (16 GB recommended), approximately 2 GB of disk space for data and checkpoints, and internet access for the data download phase.

### 1. Create a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS and Linux
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install PyTorch (CPU-only)

PyTorch must be installed before the remaining dependencies, because the CPU-only build is not served from the default PyPI index on Windows.

```bash
# Windows
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# macOS and Linux
pip install torch==2.5.1
```

### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Pipeline

### Quick verification (approximately 5 minutes)

Before running the full pipeline, use quick mode to confirm that the entire codebase executes without errors on your machine. This mode uses five assets and six years of data.

```bash
python run_all.py --quick
```

### Full pipeline (approximately 90 to 150 minutes on CPU)

```bash
python run_all.py
```

The orchestrator runs all phases in order, prints elapsed time per phase, and prints a final results summary including the TCN Sharpe ratio versus the equal-weight baseline.

### Running individual phases

Each script is independently runnable if you need to re-run a single stage after a failure.

```bash
python data/download.py                     # Data acquisition (2 to 5 minutes)
python features/engineering.py              # Feature computation (3 to 8 minutes)
python features/validation.py              # Leakage tests (1 to 2 minutes)
python baselines/run_baselines.py          # Baseline strategies (1 to 3 minutes)
python training/hyperparameter_search.py   # Hyperparameter search (30 to 60 minutes)
python training/walk_forward.py            # Walk-forward evaluation (30 to 60 minutes)
python training/phase7_diagnostics.py      # Diagnostics and charts (15 to 30 minutes)
```

---

## Expected Outputs

After a complete run, the following key files should exist.

| File | Description |
|------|-------------|
| `data/processed/asset_data.parquet` | Cleaned OHLCV data and daily returns for 30 equities |
| `data/processed/X_tensor.npy` | Feature tensor of shape (N, 63, 720) |
| `results/tables/baselines_Full_Test_2018_2024.csv` | Metric table for all five classical strategies |
| `results/tables/best_hp_tcn.json` | Best hyperparameter configuration (Trial 9) |
| `results/tables/phase7_tcn_full_test.csv` | TCN versus all baselines over the full test period |
| `results/tables/phase7_tcn_summary.json` | Per-fold Sharpe ratios and Gate 6 verdict |
| `results/tables/phase7_seed_sensitivity.json` | Sharpe mean and standard deviation across five seeds |
| `results/figures/chart1_cumulative_returns.png` | Cumulative return chart for all strategies |
| `results/figures/chart2_drawdown.png` | Drawdown chart for all strategies |
| `results/checkpoints/tcn_Fold_*.pt` | Saved model weights for each walk-forward fold |

To verify the primary result, open `results/tables/phase7_tcn_summary.json` and confirm that the per-fold Sharpe ratios are approximately 0.80, 1.31, and 1.31.

---

## Reproducibility

All random seeds are fixed via `config.yaml` (Python, NumPy, and PyTorch seeds are all set to 42). PyTorch deterministic algorithm mode is enabled. Re-running the full pipeline on the same machine and operating system should produce results within plus or minus 0.01 Sharpe of those reported.

Results may differ by up to approximately 5 percent across operating systems due to differences in BLAS implementations used by PyTorch and NumPy. The reported results were produced on Windows 11 with Python 3.11 and PyTorch 2.5.1.

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | 2.5.1 | TCN and LSTM model training |
| pandas | 3.0.0 | Data manipulation and time series |
| numpy | 2.4.2 | Numerical computation and tensor operations |
| yfinance | 1.1.0 | Historical OHLCV data download |
| matplotlib | 3.10.8 | Diagnostic visualisations |
| seaborn | 0.13.2 | Statistical chart styling |
| scipy | 1.17.0 | Mean-variance optimisation (SLSQP) |
| scikit-learn | 1.8.0 | PCA for correlation feature compression |
| PyYAML | 6.0.3 | Configuration file parsing |
| pyarrow | 23.0.0 | Parquet file read and write |

---

## Limitation and Future Work

The TCN achieves the best Sharpe ratio and annualised return of all strategies evaluated, but its 44.3 percent maximum drawdown exceeds the conservative 35 percent threshold in the evaluation protocol. The drawdown is concentrated in the 2022 to 2024 rate-hiking period, where the model's high-momentum positioning was caught by a sharp, broad-market sell-off driven by Federal Reserve policy: a regime that was not well-represented in the training data. The Sharpe ratio in that same fold (1.31) confirms that the model still navigated the period profitably on a risk-adjusted basis; the drawdown reflects the depth of the 2022 trough rather than a sustained underperformance.

The clearest direction for future work is adding an explicit drawdown constraint to the training objective, or increasing the concentration penalty during detected high-volatility regimes, to reduce peak-to-trough depth without sacrificing the return advantage.

---

## License

This project is released under the MIT License.
