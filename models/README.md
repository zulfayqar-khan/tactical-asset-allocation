# models/

This folder defines the neural network architectures and differentiable loss functions used for end-to-end portfolio allocation. It contains no training or evaluation logic; those components reside in `training/`.

## Purpose

The model layer translates a sequence of historical features into a portfolio weight vector that satisfies all required constraints: non-negative weights, weights summing to 1.0, and no single asset exceeding a 30 percent allocation. All constraints are enforced within the forward pass of each model, making the output directly usable by the backtest engine.

## Inputs

Both model classes accept a feature tensor of shape `(batch, lookback, input_dim)`, where `input_dim = num_assets * num_features = 720` for the full 30-asset pipeline. The tensor is produced by `features/engineering.py` and loaded by the training and walk-forward modules.

## Outputs

Both model classes return a weight tensor of shape `(batch, num_assets)` satisfying the portfolio constraints stated above. During training, the auxiliary prediction attributes `model.pred_returns` and `model.pred_vol` are also populated for use by the multi-task loss.

## Scripts

### `tcn_attention.py`

The primary model architecture: a Temporal Convolutional Network with single-head self-attention (141,403 trainable parameters).

The architecture proceeds through four stages:

1. **Causal convolutional backbone (`CausalConv1d`, `TCNBlock`).** Four residual blocks apply dilated causal convolutions with dilation factors [1, 2, 4, 8] and kernel size 3. The causal constraint is enforced by left-padding each convolution and trimming the corresponding right-side output, ensuring that the representation at time t depends only on inputs at times t and earlier. Residual connections between blocks prevent gradient degradation as depth increases.

2. **Temporal attention (`TemporalAttention`).** A single-head self-attention layer processes the TCN output sequence. Query, key, and value projections are computed for every timestep, and scaled dot-product attention weights determine how much each historical timestep contributes to the final summary vector extracted from the last position of the context sequence.

3. **Portfolio head.** A two-layer dense network maps the attention summary to per-asset logits, which are then transformed into portfolio weights using the sigmoid-normalise procedure described below.

4. **Sigmoid-normalise output (critical design choice).** Each asset's logit is scaled by a learnable gain parameter and passed through a sigmoid function independently. The resulting scores are normalised to sum to 1. This is the key departure from the softmax output used in most neural portfolio models. For 30 assets, the sigmoid gradient at the midpoint is approximately 0.25 per asset, whereas softmax provides only 1/30 = 0.033 per asset, a 7.5-fold difference. This stronger gradient signal was essential for preventing the model from converging to equal weights during training.

5. **Maximum weight enforcement.** Weights exceeding 30 percent are clamped and the excess is redistributed among other assets using `torch.clamp`, which preserves gradient flow.

Two auxiliary heads predict per-asset next-day returns and per-asset absolute returns (a volatility proxy). These are used only during training by the `MultiTaskLoss` wrapper.

### `lstm_allocator.py`

A two-layer LSTM comparison model with the same output head design as the TCN. This model is trained and evaluated alongside the TCN to verify that the convolutional architecture genuinely adds value over a standard recurrent baseline. The LSTM processes the input sequence recurrently, maintaining a hidden state across timesteps, and the final hidden state of the last layer is passed to the portfolio head.

Both models share the same sigmoid-normalise output, learnable gain, auxiliary heads, and maximum weight constraint, so that any difference in results can be attributed to the backbone architecture alone.

### `losses.py`

Three differentiable portfolio loss functions and a multi-task wrapper.

All three primary losses include transaction costs (10 basis points per unit of turnover, deducted from portfolio returns before computing the objective), a turnover penalty term, and a concentration penalty term.

**ReturnMaxLoss** (selected by Phase 6 hyperparameter search): minimises the negative mean portfolio return. The clearest gradient signal: "allocate more weight to assets with higher returns." Risk control comes from the penalty terms rather than from the loss function structure itself.

**SharpeRatioLoss**: minimises the negative Sharpe ratio of the batch portfolio returns. More principled in its risk-return tradeoff but subject to numerical instability when the batch return standard deviation is near zero.

**MeanVarianceUtilityLoss**: minimises negative mean-variance utility (expected return minus gamma times variance), where gamma is a configurable risk aversion parameter. Avoids the division-by-zero issue of the Sharpe loss.

**MultiTaskLoss**: wraps any primary loss with MSE auxiliary losses for the return and volatility prediction heads, weighted by configurable coefficients (alpha_return, alpha_vol). The auxiliary losses provide denser gradient signal to the shared backbone, reducing the risk of degenerate feature representations.

### `__init__.py`

Package initialisation file.

## Key Methodological Decisions

**TCN versus LSTM.** TCNs process all timesteps in parallel through dilated convolutions, enabling faster training and more stable gradient flow over long sequences. LSTMs process sequences recurrently, which can capture longer dependencies but is slower and more prone to gradient issues for lookback windows of 63 days. The TCN was found to produce slightly better Sharpe ratios in the walk-forward evaluation.

**Number of parameters.** The TCN model has 141,403 parameters, which is deliberately modest. With approximately 2,000 training samples per fold, a much larger model would be at serious risk of overfitting to the training period. The model complexity was constrained to ensure that out-of-sample generalisation remained the primary source of performance.

**Learnable gain parameter.** Initialising the gain from the softmax temperature allows the model to begin training with a weight distribution similar to softmax (relatively flat) and then learn to concentrate or diversify as the data requires. Fixing the gain at 1.0 produced slightly worse results in initial experiments.
