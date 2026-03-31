# data/

This folder implements Phase 2 of the pipeline: raw data acquisition, cleaning, validation, and storage. It is the first computational stage and its outputs are required by every subsequent phase.

## Purpose

The data pipeline downloads daily Open, High, Low, Close, and Volume (OHLCV) data together with adjusted close prices for the 30 Dow Jones Industrial Average (DJIA) constituent stocks, spanning 2008 to 2024. It also downloads market-level regime indicators (S&P 500, VIX, and Treasury yields) used in Phase 3 feature engineering. The pipeline applies systematic cleaning, computes return series, and validates data integrity before saving the results to Parquet format.

## Inputs

The pipeline has no file-based inputs at the start of the project. All data is downloaded live from Yahoo Finance via the `yfinance` library. The ticker list, date range, and cleaning parameters are read from `config.yaml` at the project root.

An internet connection is required. Yahoo Finance occasionally applies rate limiting; if a download fails, waiting five to ten minutes before retrying usually resolves the issue.

## Outputs

All outputs are written to `data/processed/` (or `data/processed_quick/` in quick mode):

| File | Description |
|------|-------------|
| `asset_data.parquet` | Long-format table with columns: Date, Ticker, Open, High, Low, Close, AdjClose, Volume, SimpleReturn, LogReturn, PriceRelative. One row per asset per trading day. |
| `market_data.parquet` | Wide-format market indicators indexed by Date: SPY adjusted close, VIX level, 10-year Treasury yield (TNX), 3-month Treasury yield (IRX). |
| `outlier_returns.csv` | Rows from asset_data where the absolute daily simple return exceeds 20 percent. These are reviewed but not removed; they represent genuine events such as earnings surprises and index reconstitutions. |

Raw yfinance output is also saved to `data/raw/djia_raw.parquet` for reference.

The `data/raw_quick/` and `data/processed_quick/` directories are populated when running the pipeline in quick mode (`python run_all.py --quick`), which uses five assets and a compressed date range.

## Scripts

### `download.py`

The main pipeline script, runnable as `python data/download.py`. Its execution proceeds through six steps:

1. **Download.** Calls `yfinance.download()` for all DJIA tickers and market tickers over the configured date range. The `auto_adjust=False` flag is used so that the raw and adjusted close prices are both available for separate use.

2. **Reshape.** Converts the multi-level yfinance DataFrame to long format (one row per ticker per date).

3. **Clean.** For each ticker, trims leading NaN rows (pre-IPO dates), forward-fills then back-fills interior gaps up to the configured maximum (5 days by default), and drops any ticker that still has NaN values after filling. All tickers are then inner-joined on dates to ensure a balanced panel.

4. **Compute returns.** Derives three return types from the adjusted close price:
   - Simple return (used in the backtest engine for portfolio value tracking)
   - Log return (used in feature engineering, where additivity across time is useful)
   - Price relative (used in the multi-day compounding target in the training dataset)

5. **Download market data.** Downloads SPY, VIX (`^VIX`), TNX (`^TNX`), and IRX (`^IRX`) separately and forward-fills any gaps.

6. **Validate (Gate 1).** Runs four checks: no NaN values in the final dataset, date coverage encompasses 2008 through 2024, no daily return exceeds the outlier threshold (informational, not blocking), and no asset pair correlation exceeds 0.98 (informational, not blocking). The two critical checks are NaN absence and date coverage.

## Key Methodological Decisions

**Why Parquet instead of CSV.** Parquet preserves column data types natively (no date re-parsing), compresses approximately ten times smaller than CSV, and supports column-level reads. This matters for the feature engineering stage, which reads only specific columns from large files.

**Why `auto_adjust=False`.** Separating raw close from adjusted close makes the data pipeline explicit about which price series is used for each purpose. Feature computation uses adjusted close (to account for dividends and splits), while the backtest engine uses open prices (for next-day execution simulation).

**Survivorship bias caveat.** The ticker list reflects DJIA composition as of end-2024. Two members that were removed from the index during the study period have been replaced: Walgreens Boots Alliance (WBA, delisted) is replaced by Amazon (AMZN), and DowDuPont (DOW) is replaced by NVIDIA (NVDA). This introduces a degree of survivorship bias that is acknowledged as a limitation of the study. A historical composition approach would be methodologically preferable but would require a paid data subscription.

**Gap fill policy.** Up to 5 consecutive missing trading days are forward-filled. This threshold was chosen to cover market holidays and occasional data feed outages without masking genuine trading halts. Gaps exceeding 5 days are treated as a data error and the affected ticker is dropped.
