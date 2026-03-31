# features/

This folder implements Phase 3 of the pipeline: feature engineering and leakage validation. It transforms the raw OHLCV and market data produced in Phase 2 into a normalised three-dimensional tensor suitable for input to the neural network models.

## Purpose

The feature engineering stage computes 24 features per asset per trading day across four conceptually distinct groups. The features are designed to capture the principal dimensions of information available to a portfolio manager: price momentum and trend, volatility and risk regime, relative cross-sectional rankings, and broad market conditions. All features are computed using strictly backward-looking rolling windows to ensure no future information is encoded in any feature value.

After computation, each feature is normalised using a rolling z-score with a 252-day lookback window and clipped to the range [-3, +3]. This normalisation scheme ensures that the model receives inputs of consistent scale without encoding any global statistics that would constitute look-ahead bias.

The final output is a three-dimensional NumPy tensor of shape `(num_samples, 63, 720)`, where 63 is the lookback window in trading days and 720 is the product of 30 assets and 24 features per asset. This tensor is the primary input to all model training and evaluation stages.

## Inputs

Reads the following files from `data/processed/`:
- `asset_data.parquet`: cleaned OHLCV and return data from Phase 2
- `market_data.parquet`: market regime indicators from Phase 2

## Outputs

All outputs are written to `data/processed/`:

| File | Description |
|------|-------------|
| `features_normalized.parquet` | Long-format table: Date, Ticker, and 24 normalised feature columns. |
| `X_tensor.npy` | Feature tensor of shape `(num_samples, 63, 720)`. |
| `sample_dates.npy` | Array of Timestamps corresponding to each sample in X_tensor. |

## Scripts

### `engineering.py`

Computes all 24 features and assembles the input tensor. Runnable as `python features/engineering.py`.

**Group A: Price-based features (9 per asset)**

These features capture trend and momentum in absolute and relative terms.

- Log returns over 1, 5, and 21 trading days (short, weekly, and monthly horizon momentum).
- Price relative to 20-day, 50-day, and 200-day simple moving averages (trend position indicators at multiple time scales).
- Bollinger Band position: (close minus lower band) divided by (upper band minus lower band), measuring how far the current price sits within the recent volatility envelope.
- 14-day Relative Strength Index (RSI), capturing the ratio of recent gains to losses.
- MACD crossover signal (binary): 1 if the MACD line is above the signal line, 0 otherwise.

**Group B: Volatility features (4 per asset)**

These features characterise each asset's current risk regime.

- Realised volatility over 21 days and 63 days (annualised standard deviation of log returns).
- Garman-Klass volatility estimate: a range-based estimator using Open, High, Low, and Close prices that achieves better statistical efficiency than the close-to-close estimator.
- Volatility ratio (21-day divided by 63-day): values above 1.0 indicate a spike in short-term volatility relative to the recent regime.

**Group C: Cross-sectional features (2 per asset)**

These features capture each asset's position within the universe on a given day, providing information that cannot be derived from any single asset's price history in isolation.

- Cross-sectional return rank: each asset's 21-day cumulative return ranked as a percentile across all 30 assets.
- Cross-sectional return z-score: the same 21-day return standardised cross-sectionally.

A correlation PCA component is also computed: the rolling 63-day pairwise correlation matrix is compressed to 5 PCA components, which are appended as shared features.

**Group D: Market regime features (9 per day, shared across all assets)**

These features describe the aggregate market environment rather than any individual asset.

- VIX level (or a realised volatility proxy from SPY returns if VIX data is unavailable).
- S&P 500 drawdown from expanding peak.
- Yield curve slope: 10-year minus 3-month Treasury yield.
- Market breadth: fraction of DJIA assets with positive 21-day returns.

Rolling z-score normalisation is applied separately to each feature and each ticker, using only historical data available at each point in time. Values are clipped at plus or minus 3 standard deviations to limit the influence of extreme observations.

`build_input_tensors` assembles the normalised features into the sliding window format required by the TCN. Each sample at date t contains the feature values from [t-lookback+1, t] for all assets, arranged as a (lookback, 720) matrix.

### `validation.py`

Implements look-ahead bias tests for Gate 2. Runnable as `python features/validation.py`.

The primary test is the truncation test: features are computed on the full dataset and on a dataset truncated to the first 80 percent of dates. If feature values for any overlapping date differ between the two runs (to a tolerance of 1e-10), look-ahead bias is present and the pipeline halts. Additional checks confirm that feature values fall within the expected clip range, no NaN values remain in the final normalised features, and the input tensor has the correct shape and dimensionality.

### `__init__.py`

Package initialisation file.

## Key Methodological Decisions

**Rolling versus global normalisation.** Global z-score normalisation would incorporate future statistics into each normalised value. Rolling normalisation is strictly backward-looking at the cost of higher variance during the early sample period when only a short window of history is available.

**63-day lookback window.** This corresponds to approximately three trading months, which is long enough to capture medium-term momentum signals while remaining short enough for the TCN's dilated convolutional layers to provide meaningful temporal context aggregation across the full window.

**Correlation PCA.** The full pairwise correlation matrix for 30 assets contains 435 unique values per date. Compressing to 5 PCA components retains the dominant modes of covariance structure while keeping the feature count manageable. The PCA decomposition is fit using an expanding window to remain backward-looking.
