# Checkpoint-grid evaluation and error breakdowns

This analysis starts from the 54 published standard Pythia feature rows. The core estimators are the original Ridge with `alpha=1.0`, calibration-only `StandardScaler`, and the three original feature panels. A separate retrospective evaluation applies the same fits to existing TinyStories checkpoints with irregular save positions. The next controlled comparison has its own frozen protocol and reserved seeds. [Historical audit](checkpoint-grid.md), [prospective protocol](preregistration-paired-grid.md)

## Standard Pythia

The [fixed-schedule replay](fixed-calibration.md) fits on a specified set of durations before using any test labels. It reconstructs the original six- and five-duration comparisons and adds all twenty three-duration schedules.

Hold out the whole trajectory for every split. Double exclusion also removes the target token count from every remaining calibration trajectory. With a common batch size it removes the corresponding step. The matched control drops a different duration with the same number of removed checkpoints from each trajectory. Interpolation and extrapolation use the actual calibration extrema after the double exclusion.

| Loss + weights protocol | Test checkpoints | Prediction rows | Geometric error factor | Median error factor | Within ±30% | Above 2× | Above 10× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed held out | 54 | 54 | 1.42× | 1.24× | 64.8% | 16.7% | 0.0% |
| Seed and duration held out | 54 | 54 | 2.10× | 1.96× | 25.9% | 48.1% | 3.7% |
| Matched-size control | 54 | 270 | 1.39× | 1.22× | 64.4% | 13.7% | 1.1% |
| Interior interpolation | 36 | 36 | 1.63× | 1.52× | 36.1% | 30.6% | 0.0% |
| Boundary extrapolation | 18 | 18 | 3.51× | 2.69× | 5.6% | 83.3% | 11.1% |

For a prediction `P` and true token count `T`, the symmetric factor is `max(P/T, T/P)`. Its geometric mean is `10 ** mean(abs(log10(P/T)))`. Median factor and fractions above 2× and 10× use that symmetric factor. The ±30% band uses `0.70 ≤ P/T ≤ 1.30`. The breakdown reports mean absolute log₁₀ error alongside the factor and includes separate groups for optimizer step, instantiated parameter count or controlled size, and trajectory. Every prediction records its signed and absolute log error. The matched control gives a checkpoint's five alternatives a total weight of one for error summaries. In `summary.csv`, `within_30_count` counts qualifying prediction rows and `checkpoints` counts distinct observations. [Breakdowns](../results/checkpoint-grid-evaluation/error_breakdowns.csv), [individual predictions](../results/checkpoint-grid-evaluation/predictions.csv), [split membership](../results/checkpoint-grid-evaluation/split_membership.csv)

The paired tables align feature panels on the exact fold and test checkpoint, and average matched-control differences within each checkpoint before averaging within trajectories. They use 20,000 percentile bootstrap draws of whole trajectories, stratified by family and size. Positive differences favor the candidate for every reported contrast. The intervals condition on the recorded fits and nine Pythia trajectories. The 270 matched-control rows contribute 54 checkpoint averages to those contrasts.

Adding loss to weights gains +14.81 percentage points within ±30% in the ordinary seed holdout, with a 95% trajectory-bootstrap interval of [+5.56, +24.07] points. With double exclusion, the difference is −12.96 points [−20.37, −5.56]. In interpolation, the combined panel improves mean absolute log₁₀ error by 0.023 [0.010, 0.044] and loses 16.67 points within ±30%. This reflects the different outcomes measured by an average error and a threshold. [Paired fold differences](../results/checkpoint-grid-evaluation/paired_predictions.csv), [checkpoint-level averages](../results/checkpoint-grid-evaluation/paired_checkpoints.csv), [trajectory intervals](../results/checkpoint-grid-evaluation/paired_summary.csv)

## Exploratory weight features

The [later representation audit](literature-audit.md) changes all three coordinate-sampled features together. The original exact-kurtosis comparison below changes only one. A current profile run includes the additional all-entry panels. Replaying the historical grid directly from the archived [profiles](../results/checkpoint-grid-evaluation-profiles/checkpoint_profiles.csv) retains the original panel list.

The 54 pinned standard Pythia snapshots were already available locally. The profile includes fan-in-normalized RMS, RMS per attention/MLP matrix type, three pooled sample quantiles per layer, exact and sampled excess kurtosis, and approximate stable rank. Stable rank divides squared Frobenius norm by the squared leading singular value from the seeded rank-12 approximation. The regression uses the mean across matrices when stable rank is included, and the mean across layers of each respective pooled sample quantile when quantiles are included.

| Fixed candidate panel | Change from loss + weights | Double holdout geometric factor | Within ±30% |
| --- | --- | ---: | ---: |
| Baseline | Original six weight statistics and loss | 2.10× | 14/54 |
| Fan-in RMS | Replaces global RMS | 2.09× | 15/54 |
| Matrix-type RMS | Replaces global RMS with four linear-matrix types | 1.91× | 15/54 |
| Layer quantiles | Adds three layerwise quantile aggregates | 1.88× | 20/54 |
| Exact kurtosis | Replaces sampled excess kurtosis | 2.34× | 18/54 |
| Stable rank | Adds approximate mean stable rank | 2.42× | 14/54 |

These are exploratory comparisons on the same inspected panel. Exact kurtosis increased the geometric factor despite improving tolerance coverage. Stable rank increased the geometric factor and produced five errors above 10×, compared with two for the original combined panel. Forward selection on these test results would require a new evaluation cohort. [Matrix profiles](../results/checkpoint-grid-evaluation-profiles/matrix_profiles.csv), [layer profiles](../results/checkpoint-grid-evaluation-profiles/layer_profiles.csv), [candidate errors](../results/checkpoint-grid-evaluation-candidates/error_breakdowns.csv), [candidate contrasts](../results/checkpoint-grid-evaluation-candidates/paired_summary.csv)

## Existing irregular cohort

The named `irregular_grid_holdout` uses only same-size cohorts with pairwise disjoint token exposure schedules. It holds out the entire trajectory. On the existing TinyStories data the explicit irregular evaluation has 15 test trajectories and 225 test checkpoints, with 60 calibration observations per fold. Loss, weights, and loss plus weights reached 225/225, 94/225 and 225/225 within ±30%, and geometric factors of 1.11×, 1.49× and 1.06×. The combined panel reached 6/6 in extrapolation under the separate support-region assessment. This historical cohort answers an irregular-grid question under one training recipe. The prospective paired experiment compares the schedules with the same test checkpoints. [Irregular evaluation](../results/checkpoint-grid-evaluation-irregular/error_breakdowns.csv), [prediction rows](../results/checkpoint-grid-evaluation-irregular/predictions.csv), [paired uncertainty](../results/checkpoint-grid-evaluation-irregular/paired_summary.csv)

## Reproduction

Use the locked environment from the repository root. Output paths must be fresh. The profile command uses only cached checkpoints. The other three commands use local CSVs.

```powershell
uv run --offline --locked --no-sync python -m computetrace.grid --features results/pythia-standard-seeds/features.csv --output results/checkpoint-grid-evaluation-reproduction
uv run --offline --locked --no-sync python -m computetrace.matrix_profile --manifest configs/pythia-standard-seeds.csv --spectral --output results/checkpoint-grid-evaluation-profiles-reproduction
uv run --offline --locked --no-sync python -m computetrace.grid --features results/pythia-standard-seeds/features.csv --candidate-profiles results/checkpoint-grid-evaluation-profiles-reproduction/checkpoint_profiles.csv --output results/checkpoint-grid-evaluation-candidates-reproduction
uv run --offline --locked --no-sync python -m computetrace.grid --controlled-features results/controlled-history/features.csv --controlled-truth results/controlled-history/ground_truth.csv --output results/checkpoint-grid-evaluation-irregular-reproduction
uv run --offline --locked --no-sync pytest -q
```
