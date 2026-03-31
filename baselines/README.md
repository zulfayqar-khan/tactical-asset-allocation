# baselines/

This folder implements five traditional portfolio strategies used as performance benchmarks throughout the evaluation. All strategies are evaluated under the same execution model, transaction cost assumptions, and portfolio constraints as the deep learning model, ensuring that any outperformance reflects genuine signal rather than favourable treatment.

## Purpose

Establishing credible baselines is essential to any fair evaluation of a deep learning portfolio model. A model that cannot outperform a simple equal-weight strategy on a risk-adjusted basis has not demonstrated that neural network-based allocation adds value. The five strategies here represent a progression from the simplest passive approach to the most sophisticated classical quantitative method.

## Inputs

All strategies consume the wide-format return and price data loaded by `backtesting.engine.load_backtest_data()` from `data/processed/asset_data.parquet`. No additional inputs are required.

## Outputs

`baselines/run_baselines.py` saves metric comparison tables to `results/tables/`:
- `baselines_Test_Fold_1_test_2018_2019.csv`
- `baselines_Test_Fold_2_test_2020_2021.csv`
- `baselines_Test_Fold_3_test_2022_2024.csv`
- `baselines_Full_Test_2018_2024.csv`

## Scripts

### `equal_weight.py`

**Equal-weight (1/N) strategy.** Allocates capital uniformly across all assets and rebalances back to equal weights on the first trading day of each month. This is simultaneously the simplest and most important benchmark: academic research has repeatedly shown it to be surprisingly difficult to beat on a risk-adjusted basis, particularly over horizons where estimation error is large relative to true return differences (DeMiguel, Garlappi, and Uppal, 2009). A model that cannot beat this benchmark has not extracted useful signal from the data.

### `mean_variance.py`

**Markowitz maximum Sharpe ratio optimisation.** Uses a 252-day rolling window to estimate expected returns as the sample mean and the covariance matrix from daily returns. Solves for the portfolio with the maximum Sharpe ratio subject to long-only and 30 percent maximum-weight constraints, using the SLSQP solver from SciPy. A small ridge regularisation term (1e-6 on the diagonal) stabilises the covariance matrix. Rebalances monthly. This strategy represents the state of the art for classical quantitative portfolio construction.

### `momentum.py`

**12-month cross-sectional momentum with a one-month skip.** Ranks all assets by their cumulative return over the prior 12 months, excluding the most recent month (the skip-month reversal adjustment). Assets in the top quartile are assigned double the equal weight; assets in the bottom quartile are assigned half the equal weight; the middle two quartiles retain the equal weight. All weights are normalised to sum to 1. Rebalances monthly. This strategy is motivated by the well-documented momentum factor in equity returns (Jegadeesh and Titman, 1993).

### `buy_and_hold.py`

**Buy-and-hold (zero rebalancing).** Invests at equal weight at the start of the evaluation period and never rebalances. Portfolio weights drift freely with asset price movements, concentrating over time in whichever assets have appreciated most. This strategy generates zero transaction costs after inception and serves as a practical lower bound on the cost of portfolio management.

### `risk_parity.py`

**Inverse-volatility weighting.** Allocates capital to each asset in proportion to the inverse of its 63-day rolling return standard deviation. The intuition is that each asset should contribute roughly equal volatility to the portfolio. This is the simplest form of risk budgeting. More sophisticated formulations account for asset correlations, but the inverse-volatility version is widely used in practice as a first-order approximation. Rebalances monthly.

### `run_baselines.py`

Orchestration script that runs all five strategies on each test fold and on the full 2018-2024 period, assembles comparison tables, and applies Gate 3 sanity checks. It is also called by `training/walk_forward.py` to generate baseline comparisons for each walk-forward fold alongside the deep learning model results.

### `__init__.py`

Package initialisation file.

## Results Summary (2018-2024 out-of-sample)

| Strategy | Sharpe | Ann. Return | Max Drawdown |
|----------|-------:|------------:|-------------:|
| Equal Weight | 0.883 | 17.0% | 32.5% |
| Mean-Variance | 1.133 | 24.0% | 30.7% |
| Momentum | 0.882 | 16.9% | 31.5% |
| Buy and Hold | 1.013 | 20.6% | 31.5% |
| Risk Parity | 0.857 | 15.4% | 31.7% |
| TCN + Attention | 1.169 | 33.7% | 44.3% |

The TCN model achieves the highest Sharpe ratio and annualised return of all strategies. Its higher maximum drawdown (44.3 percent versus the 35 percent Gate 6 threshold) reflects concentrated positions during the 2022 rate-hiking cycle, which is documented as the primary limitation of the current model.
