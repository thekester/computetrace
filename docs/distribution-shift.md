# Distribution shift in ComputeTrace

## Empirical evidence

The early Pythia calibration covers the observed token range of all 23 DataDecide test checkpoints. The feature distributions still separate. The following statistics come from the loss-plus-weights Ridge fit on that single outer fold. Standard deviations and coefficients are calculated from Pythia calibration checkpoints.

| Feature | Minimum test z | Maximum test z | Ridge coefficient |
|---|---:|---:|---:|
| WikiText loss | −1.82 | −0.62 | −0.527 |
| Block RMS | +8.97 | +22.31 | +0.116 |
| Layer RMS variation | +1.11 | +3.70 | +0.049 |
| Last/first layer RMS | +0.90 | +7.59 | +0.083 |
| Near-zero share | −1.71 | −1.50 | +0.002 |
| Skewness | −4.62 | +5.62 | −0.003 |
| Kurtosis | +3.58 | +7.98 | −0.020 |

Ridge predicts `log₁₀(tokens) = intercept + Σ(coefficient × z)`. Block RMS adds **1.04 to 2.59 log₁₀ tokens** to the fitted DataDecide predictions. Refit without RMS and the checkpoint-weighted error factor falls from **583.42× to 10.13×**. The trajectory-equal factor falls from **612.02× to 10.27×**, so the conclusion survives weighting the four DataDecide trajectories equally. The calibration-median comparator reaches **2.55×** under checkpoint weighting. Removing RMS therefore reduces an observed extrapolation failure while leaving substantial transfer error.

For **Pythia 31M at step 30,000**, the entire 31M trajectory is held out. The model overestimates tokens by **268.83×**, a residual of **+2.429 log₁₀ tokens**. Kurtosis is **+7.63 calibration standard deviations** and contributes **+2.625 log₁₀ tokens** to the prediction. That term belongs to the fitted model. The observed error also depends on the intercept, other feature contributions and the reference token count.

[Raw and standardized ranges](../results/v0.2/feature_distribution_shift.csv), [exact per-feature decomposition](../results/v0.2/ridge_contributions.csv), [individual residuals](../results/v0.2/predictions.csv), [figure](../results/v0.2/figures/shift_and_outlier.pdf).

## Selective prediction

The three distances operate on calibration-standardized loss and weight features. They are maximum absolute z-score, distance to the nearest calibration point, and shrinkage Mahalanobis distance with a diagonal floor of `1e-6` in standardized units. Thresholds use distances from held-out calibration trajectories to the remaining calibration trajectories. Each inner fit estimates its own scaling and covariance. Test checkpoints are scored against the full outer calibration set. The 80th, 90th, 95th and 100th calibration percentiles are fixed before evaluation. The chosen policy flag identifies the displayed rule and never changes the fitted regressor.

| Protocol and policy | Retained | Retained factor | Errors of at least 10× avoided |
|---|---:|---:|---:|
| Pythia size, full coverage | 24/24 | 2.73× | 0/3 |
| Pythia size, any distance at the 95th percentile | 23/24 | 2.24× | 1/3 |
| Early transfer, full coverage | 23/23 | 583.42× | 0/23 |
| Early transfer, any distance at the 95th percentile | 0/23 | — | 23/23 |

The early-transfer rules detect severe support mismatch. They deliver zero numeric estimates on this set at the evaluated thresholds. Retained error is undefined at zero coverage. The matched-corpus protocol has one calibration trajectory per outer fold, so it only contributes the full-coverage policy. Macro coverage gives each trajectory equal weight among eligible trajectories. Macro retained error gives equal weight to trajectories with retained checkpoints.

[Coverage and error](../results/v0.2/abstention.csv), [per-checkpoint decisions](../results/v0.2/abstention_predictions.csv), [coverage figure](../results/v0.2/figures/coverage_error.pdf).

## Interpretation to test

RMS is a strong clue about why this fitted model extrapolates. Its values may reflect layer width, initialization and the mixture of matrix types used in the aggregate. Architecture, corpus, tokenizer, optimizer and schedule vary together in the cross-family panel. A matched comparison can help distinguish these explanations. Removing one feature also refits the remaining coefficients, so the leave-one-out change and that feature’s contribution in the full model measure different quantities.

For a constant calibration feature, the scaler uses a divisor of 1. Its exported `z` values are then raw deviations from the calibration mean, with zero calibration variance flagged separately. Neither feature-wise range checks nor the three distances establish whether a checkpoint shares the calibration data-generating process.

## Reproduction

```powershell
uv run --offline --locked --no-sync python scripts/verify_observations.py
uv run --offline --locked --no-sync computetrace analyze --personal-features results/slm-tavenel/features.csv --output results/analysis-reproduction --abstention-policy max_abs_z
```

The first command independently checks the highlighted RMS and kurtosis findings from the v0.1 Git blob. The second produces the support tables, contribution rows, residuals, thresholds and figures above. [Runbook](../results/v0.2/README.md).
