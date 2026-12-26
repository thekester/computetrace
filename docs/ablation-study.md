# Ridge ablations and robustness

## Design

Each Ridge fold uses `alpha=1` and calibration-only standardization. The seven parent panels cover model size, WikiText loss, six block-weight statistics and their combinations. Every feature is removed once from each parent panel. That gives **32 single deletions per fold**, including the two intercept-only fits obtained by removing the sole feature from the loss-only and size-only panels. An intercept-only Ridge fit predicts the mean log-token label of the calibration fold. The baseline median predicts the median log label. Both statistics are fitted independently within each fold.

The paired RMS and kurtosis removal is reported as an additional exploratory comparison in the two combined panels. Every ablation refits the scaler and Ridge model. Parent and ablation predictions use the same calibration and evaluation checkpoints. This design covers all **29 folds in eight protocols** across the three CSV analyses. All 32 single deletions per protocol are exported, including those that worsen the error.

The checkpoint-weighted factor is `10^mean(abs(log10(predicted tokens / reference tokens)))`. The trajectory-equal factor first averages absolute log residuals within each `(family, trajectory)`, then weights trajectories equally before exponentiating. Losses, ranks and interval outcomes are computed from checkpoint predictions as specified in the [artifact guide](../results/v0.2/README.md#artifact-guide). The trajectory-equal summary reports macro log MAE, factor, MAPE and the share within ±30%. This reduces weighting differences from unequal checkpoint counts. It leaves correlations between trajectories possible.

## Observed ablations

These are full-panel results. In the [subsequent refitting analysis](calibration-refit.md#what-changes-with-the-source), removing 31M from both calibration and evaluation reverses the sign of the Pythia kurtosis contrast. The early transfer RMS ablation improves all four reduced-source fits, each of which still trails the median.

| Protocol | Loss only | Loss + weights | Without RMS | Without kurtosis |
|---|---:|---:|---:|---:|
| Pythia size holdout | 4.62× | 2.73× | 3.16× | 1.79× |
| DataDecide size holdout | 1.94× | 2.52× | 2.55× | 2.87× |
| Early Pythia → DataDecide | 5.68× | 583.42× | 10.13× | 713.86× |
| Standard Pythia seed holdout, same size | 2.52× | 1.42× | 1.49× | 1.33× |
| Standard Pythia size holdout across seeds | 4.92× | 2.20× | 2.06× | 2.03× |
| Matched standard ↔ deduplicated Pythia | 2.41× | 2.42× | 1.96× | 2.14× |

These are checkpoint-weighted factors. Removing RMS worsens the deduplicated Pythia size holdout and sharply improves early cross-family transfer. Removing kurtosis improves the Pythia size holdout and worsens both DataDecide size holdout and early transfer. On deduplicated Pythia, combining weights with loss improves the factor relative to loss alone and increases MAPE from **281.4% to 1,344.7%**. Removing kurtosis reduces that MAPE to **73.0%**. The different error measures expose the influence of a few large overestimates.

The standard Pythia seed holdout takes the share within ±30% from **12/54** with loss to **35/54** with loss and weights. In the matched-corpus protocol the combined factor is essentially unchanged, and MAPE rises from **110.0% to 245.2%**. Those panels use already collected CSVs from the earlier follow-up. Their exposure to prior exploratory analysis makes them descriptive evidence.

[Published-input ablation table](../results/v0.2/feature_ablation.csv), [seed ablation table](../results/v0.2/seeds/feature_ablation.csv), [corpus ablation table](../results/v0.2/corpus/feature_ablation.csv), [publication figure](../results/v0.2/figures/leave_one_feature_out.pdf).

## Fixed robustness comparisons

These estimators use fixed configurations and compare loss only with loss plus weights. Ridge is fitted with standard scaling, median/IQR scaling, an `asinh` transform of training-standardized features with rescaling afterward, or clipping to the train bounds before standardization. Huber uses a fixed robust loss, Theil–Sen has a fixed random seed, Bayesian Ridge estimates its regularization on each calibration fold, and the original ordinary least squares and random forest controls are retained. The final evaluation families never select a scaler, penalty or transformation.

| Method with loss + weights | Early transfer factor |
|---|---:|
| Standard Ridge | 583.42× |
| Robust scaling + Ridge | 45.12× |
| Huber | 8,388.37× |
| Theil–Sen | 35,822.63× |
| Bayesian Ridge | 4,594.38× |
| Asinh + Ridge | 21.32× |
| Clipping + Ridge | 10.92× |
| Ordinary least squares | 7,385.97× |
| Random forest | 8.94× |

The calibration-median comparator is **2.55×** on the same early transfer. None of the tested regressors using loss alone or loss plus weights beats that comparator in the reported early-transfer comparison. The nominal Bayesian Ridge 95% intervals with loss and weights covered **0 of 23** test checkpoints. These intervals describe the fitted regression assumptions and show poor empirical coverage under this shift. [Complete robustness table](../results/v0.2/robustness.csv), [individual intervals](../results/v0.2/predictions.csv).

## Reproduction

```powershell
uv run --offline --locked --no-sync computetrace analyze --personal-features results/slm-tavenel/features.csv --output results/analysis-reproduction --abstention-policy max_abs_z
uv run --offline --locked --no-sync computetrace analyze --features results/pythia-standard-seeds/features.csv --output results/analysis-reproduction/seeds --abstention-policy max_abs_z
uv run --offline --locked --no-sync computetrace analyze --comparison-features results/pythia-standard-corpus/features.csv --protocol paired_corpus_transfer --output results/analysis-reproduction/corpus
```

The [independent calculation](../results/v0.2/independent_verification.json) covers the RMS and kurtosis comparisons on the committed pilot, separately from this analysis code. Reproduce it with `uv run --offline --locked --no-sync python scripts/verify_observations.py`.
