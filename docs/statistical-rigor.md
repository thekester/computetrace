# Uncertainty at the training-trajectory level

## Standard Pythia panel

This retrospective analysis uses the released out-of-fold predictions for the loss-only and loss-plus-weights Ridge estimators. There are **54 paired checkpoints per protocol**, from **nine trajectories**, **three nominal sizes**, and **one architecture family**. The six checkpoints within a trajectory share training history. Every summary preserves checkpoint-level pairing between the two estimators. [Released predictions](../results/v0.2/seeds/predictions.csv)

The primary descriptive interval samples complete trajectories with replacement within each nominal size. Each replicate therefore preserves the three sizes and all six checkpoints per selected trajectory. Sensitivity analyses sample the nine trajectories without size strata and sample the three seed labels as blocks across sizes. The latter allows dependence between trajectories sharing a seed label across sizes. The checkpoint-iid columns are comparison diagnostics. Leave-one-trajectory, leave-one-size, and leave-one-seed summaries expose influence directly.

The paired metrics are the reduction in mean absolute log₁₀ token error and the increase in the fraction of estimates within ±30%. Both signs favor adding weight statistics when positive. For this balanced six-checkpoint panel, equal checkpoint and equal trajectory weighting give the same point estimate. The interval holds the published predictions fixed. The calibration folds overlap, so it leaves refitting uncertainty outside its scope. The seed-block sensitivity has only three resampling units. Bootstrap draws improve numerical resolution within an assumption and add no independent training histories.

| Held-out protocol | Log₁₀ MAE reduction [95% trajectory-stratified interval] | Improvement within ±30%, pp [95% interval] |
| --- | ---: | ---: |
| New seed at a known size | 0.2504 [0.2105, 0.2858] | +42.59 [+33.33, +53.70] |
| New size within standard Pythia | 0.3498 [0.3050, 0.4038] | +14.81 [+9.26, +20.37] |

The contrasts retain their direction under all three cluster schemes. At known size, the log-MAE interval is [0.1945, 0.2948] with unstratified trajectories and [0.1923, 0.2843] with seed blocks. The actual intervals reflect this panel's dependence and heterogeneity. Results are exploratory and concern only the existing Pythia predictions. [All intervals](../results/statistical-rigor/intervals.csv) · [Trajectory contrasts](../results/statistical-rigor/trajectory_effects.csv) · [Leave-one-block results](../results/statistical-rigor/leave_one_out.csv) · [Input digest and settings](../results/statistical-rigor/metadata.json)

```powershell
.venv/Scripts/python.exe -m computetrace.trajectory_uncertainty --output results/statistical-rigor-reproduction
```

## Sensitivity of the checkpoint-grid comparison

For Ridge with loss and weights, the grid audit compares the double holdout against two conditions that keep the target duration in calibration. For the matched control, average the five alternative-duration removals for each checkpoint before taking the paired difference. The bootstrap thus resamples 54 paired checkpoint contrasts in nine trajectories, stratified across three sizes. The two matched conditions each use ten calibration checkpoints per prediction. [Grid audit](checkpoint-grid.md)

| Condition compared with the double holdout | Log₁₀ MAE reduction [95% interval] | Improvement within ±30%, pp [95% interval] |
| --- | ---: | ---: |
| Seed-only holdout | 0.1716 [0.1354, 0.2135] | +38.89 [+27.78, +50.00] |
| Matched alternative-duration removal | 0.1786 [0.1455, 0.2148] | +38.52 [+28.89, +48.15] |

These are exploratory intervals for the fixed predictions in the audit. Calibration sets overlap across folds, and this calculation leaves pipeline refitting uncertainty outside its scope. The three cross-size seed blocks are an additional sensitivity check. [Grid intervals](../results/statistical-rigor-grid/intervals.csv), [paired contrasts](../results/statistical-rigor-grid/paired_checkpoints.csv), [leave-one-out results](../results/statistical-rigor-grid/leave_one_out.csv)

```powershell
.venv/Scripts/python.exe -m computetrace.trajectory_uncertainty --grid-predictions results/checkpoint-grid/predictions.csv --output results/statistical-rigor-grid-reproduction
```

## Refitting and panel integrity

The [refitting study](calibration-refit.md) recomputes preprocessing and Ridge after whole trajectories or seed blocks are removed. Compare the original and refitted predictions on identical remaining targets within a deletion. These sensitivity ranges supplement the fixed-prediction intervals above.

The interval reader now checks the exact six references per standard trajectory, their exposure counts, each calibration size and all five distinct alternative durations for every matched control set. It uses the grid evaluator's signed log residual rule at the ±30% boundary. Replaying the 20,000 draws produced byte-identical copies of all five files in [the archived grid analysis](../results/statistical-rigor-grid/).

## Prospective learning-rate evaluation

The learning-rate near-match hypothesis was tested on 12 fresh seed–slice blocks. The protocol, code and tests were published before the CPU run, and the decision appeared in a separate commit. Two of 12 pairs met the distance criterion, with a 95% exact interval of [2.09%, 48.41%] around the recurrence rate. The prespecified 25% threshold lies within that interval, yielding `INCONCLUSIVE`. [Protocol and rules](https://github.com/thekester/computetrace/commit/d15c8f334556876dcd390ed4b052ef7126fd6440), [publication record and result](https://github.com/thekester/computetrace/blob/69eabc34a63c8e8a8ebb5f135c6c5c17406cb00f/results/lr-replication/REPORT.md)

## Next prospective estimator evaluation

The [protocol and evaluator](https://github.com/thekester/computetrace/commit/d1ce65af803c7c2e294cdba9f99ef05022ecf44c) reserve 16 trajectories and fix the two schedules, predictors, metric, exclusions and decision margin. GitHub recorded the [push workflow](https://github.com/thekester/computetrace/actions/runs/52023099003) at 2026-12-26 23:11:52 UTC. No reserved training runs were executed for v0.3.0. Publish their labels, predictions, trajectory contrasts and decision in a separate future commit. The previously inspected Pythia and controlled-history panels remain exploratory evidence.
