# backtesting/

This folder implements the portfolio simulation engine and performance metric library used to evaluate all strategies (both the deep learning model and the five traditional baselines) under a consistent and realistic set of market assumptions.

## Purpose

The backtesting infrastructure serves as the shared evaluation framework that ensures all strategy comparisons are fair. Every strategy, regardless of its complexity, is evaluated using the same execution model, the same transaction cost assumptions, and the same constraint enforcement. This prevents any strategy from appearing artificially superior due to favourable treatment in execution or cost modelling.

## Inputs

Both modules operate on wide-format DataFrames loaded from `data/processed/asset_data.parquet`:
- `returns_wide`: daily simple returns, indexed by date with tickers as columns
- `open_prices_wide`: daily open prices, same structure

These inputs are loaded via `engine.load_backtest_data()`.

## Outputs

`engine.run_backtest()` returns a dictionary containing:
- `daily_returns`: a daily portfolio return series (net of transaction costs)
- `cumulative`: cumulative portfolio value indexed by date
- `weights_history`: a DataFrame of realised daily weights for all assets
- `turnover`: daily turnover series
- `metrics`: the full metrics dictionary from `metrics.compute_all_metrics`

Results are assembled into comparison tables by `baselines/run_baselines.py` and `training/walk_forward.py`, which write them to `results/tables/`.

## Scripts

### `engine.py`

The core simulation module. Accepts any weight-generation function with the signature `(date, returns_history, current_weights, config) -> np.ndarray` and simulates daily portfolio management over a specified date range.

**Execution model.** Signals are generated at end-of-day on date t and trades execute at the open price on date t+1. Using same-day close prices would introduce look-ahead bias because the closing price is not known until after the market closes, at which point any order placed would not execute until the following day at earliest.

**Transaction costs.** 10 basis points (0.10 percent) per unit of one-way portfolio turnover, applied on every rebalancing day. The cost formula is: `cost = 0.001 * sum(|w_target - w_current|)`. This is deducted directly from the day's portfolio return.

**Rebalancing threshold.** Rebalancing is only triggered when total turnover exceeds 5 percent of the portfolio. Below this threshold, the portfolio drifts without incurring transaction costs. This prevents the engine from generating costs on trivial weight adjustments.

**Portfolio constraints.** The `enforce_constraints` function applies long-only (no short positions), maximum single-asset weight (30 percent), and full investment (weights sum to 1.0) constraints to every target weight vector before it is accepted. If a weight exceeds the maximum, the excess is iteratively redistributed to the remaining assets.

**Weight drift.** Between rebalances, portfolio weights change with daily asset returns. The engine applies `w_drifted = w * (1 + r)` at the end of each day and renormalises. This correctly models the fact that a buy-and-hold investor's exposure to rising assets increases automatically without any action.

### `metrics.py`

Computes nine standardised performance metrics from a daily return series. All metrics assume 252 trading days per year and a zero risk-free rate.

| Metric | Description |
|--------|-------------|
| Annualised Return | Compound annual growth rate via geometric mean |
| Annualised Volatility | Daily standard deviation scaled by sqrt(252) |
| Sharpe Ratio | Annualised return divided by annualised volatility |
| Max Drawdown | Largest peak-to-trough decline (reported as a positive fraction) |
| Calmar Ratio | Annualised return divided by max drawdown |
| Sortino Ratio | Annualised return divided by downside deviation only |
| Hit Rate | Fraction of calendar months with positive returns |
| Profit Factor | Gross monthly profits divided by gross monthly losses |
| 95% CVaR | Expected return in the worst 5 percent of monthly observations |

### `__init__.py`

Package initialisation file.

## Key Methodological Decisions

**Why 10 basis points.** This figure is broadly consistent with institutional transaction costs for liquid large-cap equities using electronic execution. It is conservative enough to penalise high-turnover strategies meaningfully without being punitive. Using the same cost for every strategy removes any possibility of the deep learning model receiving a lower effective cost than the baselines.

**Why next-day open execution.** This is the most conservative feasible assumption. Using same-day close prices would require knowing the closing price before placing the order, which is impossible in live trading. Using next-day close would be realistic for very small accounts but would require predicting returns from one additional day's data, which is not modelled here.
