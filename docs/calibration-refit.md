# Sensitivity to the calibration trajectories

**Exploratory analysis of existing measurements.** Leaving one Pythia source size out changed the early transfer error of loss-plus-weights Ridge from 37.34× to 1,634.56× across four fits, even though all four predicted the same 23 DataDecide checkpoints. Dropping RMS helped on every split. Predicting the calibration median still gave the smallest error of the three methods on each split.

![Early transfer error by omitted source and the change in the kurtosis ablation after refitting](../results/calibration-refit/calibration-refit.png)

[Vector figure](../results/calibration-refit/calibration-refit.pdf) · [Individual predictions](../results/calibration-refit/predictions.csv) · [Scores](../results/calibration-refit/comparisons.csv) · [Feature comparisons](../results/calibration-refit/contrasts.csv)

## Why refit?

The [trajectory bootstrap](statistical-rigor.md) varies the test histories while keeping predictions fixed. Following the distinction between fixed and varied factors in [Bouthillier et al., §3.2](https://arxiv.org/pdf/2103.03098v1#page=6), this check varies the calibration histories too. The paired comparison separates changes in the fits from changes in which checkpoints receive scores. [Agarwal et al., §4.1](https://arxiv.org/pdf/2108.13264v4#page=6) motivates keeping dependent observations together and reporting the small number of experimental units. The deletion design below is specific to ComputeTrace.

1. Reproduce the original median and Ridge estimates on each panel. Use validation NLL on TinyStories and WikiText bits per byte on public models. Compare every selected log prediction against its archive with absolute tolerance 10⁻¹². All 3,006 matched exactly in this run.
2. Remove one entire trajectory from every fold in a panel. Separately, where seed labels recur across sizes, remove all trajectories sharing one seed label. A label block tests possible dependence across sizes. Identical seed numbers alone do not establish dependence.
3. Drop the omitted group's tests. Keep the remaining test set identical for each pair of scores. **Fixed** uses the original fits. **Refit** recomputes the median of log tokens or fits StandardScaler and Ridge with α = 1 on each remaining calibration fold. Test labels enter the retrospective joint split to define exclusions, never the fit. See the [fixed-schedule check](fixed-calibration.md) for a prediction procedure with unknown test duration.
4. For each deletion report both errors and the number of checkpoints with a smaller calibration fold. Some folds are unaffected, especially on same-size holdout. For example, one standard trajectory deletion changes 12 of 48 remaining same-size predictions per method. Removing a seed label across sizes affects all 36. During transfer, only Pythia source trajectories are deleted.

There are **92 deletion conditions** across nine panel–protocol combinations. They reuse observations extensively. The extrema below describe sensitivity to this finite set of deletions. They are neither confidence limits nor independent trials. Each factor is 10 raised to the checkpoint mean absolute log₁₀ error. The score table also reports median factors, threshold rates and equal-trajectory mean absolute log₁₀ error. DataDecide has unequal trajectory lengths. In the contrasts table, positive gains favor the candidate for both error reduction and accuracy increase.

## What changes with the source?

| Omitted Pythia size | Early transfer with loss + weights | Without RMS | Median | Pythia size holdout gain from removing kurtosis, fixed → refit |
|---|---:|---:|---:|---:|
| 14M | 1,634.56× | 10.13× | 2.55× | +0.244 → +0.123 |
| 31M | 307.16× | 7.08× | 2.55× | +0.009 → −0.162 |
| 70M | 147.27× | 12.01× | 2.55× | +0.241 → +0.286 |
| 160M | 37.34× | 17.11× | 2.55× | +0.241 → +0.082 |

The last column concerns a separate within-Pythia experiment with log₁₀ MAE units. For each row the two gains use the same 18 remaining targets. Removing 31M from scoring alone nearly erases the historical benefit of dropping kurtosis. Removing 31M from calibration too reverses it. The refitted factor rises from 1.90× to 2.75× when kurtosis is dropped.

For the original 31M step 30,000 case, the predicted-to-observed ratio was 268.83×. Removing 14M, 70M or 160M from calibration yielded 22.49×, 1,253.73× and 20.92× respectively. The direction of the miss persists. Its magnitude depends strongly on the other sizes. This observation alone cannot distinguish an atypical target feature from unstable regression coefficients.

## All nine evaluations

Ranges for loss plus weights after recalibration. The pilot has four trajectories per family, each representing a different size. Standard Pythia has nine trajectories at three sizes. The local TinyStories panel has 15 trajectories at three sizes.

| Panel and evaluation | Omit one trajectory | Omit one seed label across sizes |
|---|---:|---:|
| Pilot Pythia, unseen size | 1.897–3.842× | — |
| Pilot DataDecide, unseen size | 2.000–6.596× | — |
| Pilot early Pythia → DataDecide | 37.34–1,634.56× | — |
| Pilot full Pythia → DataDecide | 64,368.61–973,093.90× | — |
| Standard Pythia, new seed | 1.333–1.505× | 1.441–1.716× |
| Standard Pythia, new seed and duration | 2.094–2.231× | 2.082–2.499× |
| Standard Pythia, unseen size | 2.008–2.648× | 2.036–3.228× |
| TinyStories, irregular same-size grid | 1.063–1.067× | 1.067–1.076× |
| TinyStories, unseen size | 1.289–1.357× | 1.317–1.343× |

In all three standard Pythia seed-label deletions, adding loss to weights reduced log₁₀ MAE on the shared grid by 0.037–0.070. On joint exclusion it **increased** error by 0.0025–0.0187. This difference in ranking supports keeping the evaluation axes separate, as motivated by [Dehghani et al., §3](https://arxiv.org/pdf/2107.07002v1#page=6). TinyStories uses the original validation stream in this comparison. The [overlap sensitivity](validation-overlap.md) is a separate experiment.

## Reproduction

Run at repository root with the locked environment and fresh output directories. All inputs are local CSV files. The [run record](../results/calibration-refit/run.json) contains their SHA-256 digests and nine archive checks. The [second calculation](../results/calibration-refit/verification.json) reconstructs the splits independently from the inputs and uses NumPy normal equations. It matched all 40,830 refitted residuals within 1.16 × 10⁻¹⁴ log₁₀ units. The refit analysis took 6.618 s and verification took 0.790 s excluding interpreter startup. The last two commands check the historical bootstrap inputs and the reserved training inputs without training models.

```powershell
uv run --offline --locked --no-sync python -m computetrace.refit --output cache/refit-reproduction
uv run --offline --locked --no-sync python scripts/check_refit.py cache/refit-reproduction
uv run --offline --locked --no-sync python scripts/plot_refit.py cache/refit-reproduction
uv run --offline --locked --no-sync python -m computetrace.trajectory_uncertainty --grid-predictions results/checkpoint-grid/predictions.csv --output cache/bootstrap-reproduction
uv run --offline --locked --no-sync python -m computetrace.paired_grid --check-inputs cache/controlled-data
```

## What would confirm it?

The archival analyses share features, training histories and design choices. The two implementations check arithmetic and split construction on these data. Independent confirmation requires fresh trajectories. The [reserved paired-grid design](preregistration-paired-grid.md) tests only the effect of nearby versus shared durations. To test the ablations separately, freeze the feature comparisons, target families, sample sizes, margins and reporting rule before inspecting a new source and target cohort. Use multiple seeds per size and cross data orders with initializations. Compare against both loss alone and the calibration median. Separate the transfer test from the within-family kurtosis test. The pilot confounds source size with trajectory identity, and changing family also changes training recipe, data and tokenizer.
