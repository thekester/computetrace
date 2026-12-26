# Can we choose calibration checkpoints before seeing the target?

**Yes, on this retrospective Pythia panel.** A single fit for each calibration schedule can estimate all six checkpoints of the held-out trajectory. These fits reconstruct the historical seed-only, joint and matched-control predictions. The fairly large change in accuracy when a duration disappears from calibration persists. Its magnitude depends on which other durations remain available.

This is an exploratory comparison on previously analyzed data. [Kapoor and Narayanan, §2](https://arxiv.org/pdf/2207.07048v1#page=5) motivates separating the estimator's information from the evaluation labels. [Model Zoos, §3](https://arxiv.org/pdf/2209.14764v1#page=5) motivates withholding a complete training history. [The Benchmark Lottery, §3](https://arxiv.org/pdf/2107.07002v1#page=6) motivates showing more than one schedule. The [first audit](literature-audit.md) relates these choices to the other papers.

## Design

1. Use all nine standard Pythia trajectories at three sizes, with steps 1,000, 3,000, 10,000, 30,000, 100,000 and 143,000. Validate each identity, revision and token label against the pinned manifest.
2. Hold out a whole trajectory within size. Choose all 20 three-duration schedules, all six five-duration schedules and the full schedule from the two remaining runs. No schedule depends on the checkpoint being predicted. There are 243 trajectory–schedule combinations.
3. For each combination, fit the median of log₁₀ tokens and the three original Ridge panels with calibration-only standardization and α = 1. Add a decreasing isotonic regression from WikiText bits per byte to log₁₀ tokens, with endpoint clipping. This is a local comparator inspired by the learning curves in [Kaplan et al., §1.2](https://arxiv.org/pdf/2001.08361v1#page=5). It imports no fitted exponents and assumes no compute optimum.
4. Predict the entire held-out trajectory using only the feature columns. After prediction, classify test durations as shared, unseen interior or unseen boundary. The support flag for the isotonic comparator uses the observed calibration loss range. The main scores retain every clipped prediction. Conditional scores use the same in-range observations for every method.
5. Average repeated schedule effects within checkpoint and then within trajectory for paired comparisons. Resample whole trajectories within each size for 20,000 percentile draws with seed 433. The interval conditions on the fitted models and fixed schedules. It omits refitting uncertainty and corrections for multiple comparisons. Three trajectories per size limit precision, as discussed in [Agarwal et al., §4.1](https://arxiv.org/pdf/2108.13264v4#page=6) and [Bouthillier et al., §3](https://arxiv.org/pdf/2103.03098v1#page=6).

The 7,290 predictions describe **54 test checkpoints from nine trajectories**. With three calibration durations each test checkpoint occurs in ten schedules with its duration and ten without it. With five it occurs in five shared schedules and one unseen schedule. All six durations together provide only a shared comparison. The full and five-duration fits reproduce 1,512 archived predictions across the four original estimators, with maximum difference 1.78 × 10⁻¹⁵ in log₁₀ tokens. The historical procedure chose a fold per target using its label. This replay constructs the same fits without consulting that label. Both designs require calibration trajectories of a known matching size.

[Individual estimates](../results/fixed-calibration/predictions.csv) · [Calibration and test membership](../results/fixed-calibration/membership.csv) · [Run record](../results/fixed-calibration/run.json)

## Results

The geometric factor is 10 raised to the mean absolute log₁₀ error. The tolerance measure is the fraction with predicted-to-true ratio from 0.70 to 1.30. In each row the scores give every distinct test checkpoint equal weight. Each alternative schedule receives equal weight within a checkpoint.

| Calibration durations per trajectory | Test support | Ridge loss | Isotonic loss | Ridge weights | Ridge loss + weights | Combined within ±30% |
|---|---|---:|---:|---:|---:|---:|
| 6 | All shared | 2.52× | 1.79× | 1.61× | 1.42× | 64.8% |
| 5 | All | 2.78× | 1.97× | 1.66× | 1.49× | 58.0% |
| 5 | Unseen | 5.95× | 3.78× | 2.02× | 2.10× | 25.9% |
| 3 | All | 4.88× | 2.70× | 2.43× | 2.20× | 46.0% |
| 3 | Unseen | 11.96× | 4.84× | 3.95× | 3.58× | 24.8% |

With five calibration durations, the isotonic model places 0/54 unseen cases within tolerance, compared with 1/54 for Ridge loss. Its smaller mean log error coexists with poor calibration at the specified tolerance. The loss lies inside the training range for 36/54 unseen cases. On that subset the isotonic factor is 4.22×. The median baseline on all 54 unseen cases is 8.53×.

The three-duration combined panel has factors of 1.36× on shared positions, 1.64× on unseen interior positions and 5.76× on unseen boundary positions. The 20 schedules yield all-position factors from 1.41× to 8.10×. This range describes sensitivity to the fixed schedule. Selecting the best schedule from these results would require independent evaluation.

![Paired gains when adding loss to weights](../results/fixed-calibration/figures/paired-gains.png)

Positive values favor adding loss to weights. Bars are 95% trajectory bootstrap intervals for the recorded predictions. On unseen positions, the paired mean absolute log error reduction is +0.043 [+0.022, +0.064] with three calibration durations and −0.017 [−0.036, +0.001] with five. Changes in tolerance coverage are −2.41 [−5.93, +1.30] and −12.96 [−20.37, −5.56] percentage points, respectively. Neither set of intervals establishes an effect in a new family.

[Vector figure](../results/fixed-calibration/figures/paired-gains.pdf) · [Summary](../results/fixed-calibration/summary.csv) · [Every schedule](../results/fixed-calibration/schedules.csv) · [Size, trajectory and step](../results/fixed-calibration/error_breakdowns.csv) · [Checkpoint averages](../results/fixed-calibration/paired_checkpoints.csv) · [Paired uncertainty](../results/fixed-calibration/paired_summary.csv)

## Engineering checks

The shared feature matrix builder now rejects unapproved columns, including training loss, steps, token labels, seeds and optimizer settings, even in custom panels. The archived panels already used explicit observable columns. Candidate joins require agreement with the historical six statistics within 10⁻¹² and reject incomplete optional columns. Same-size folds check actual parameter counts. A size holdout must exclude the whole held-out parameter count. Probability outputs are bounded against floating-point roundoff.

## Reproduction

Run from the root with a fresh destination. The fixed-schedule run uses local CSVs only and took 5.86 seconds on this machine. The plot reads the paired summary.

```powershell
uv run --offline --locked --no-sync python -m computetrace.fixed_calibration --output cache/replay-fixed
uv run --offline --locked --no-sync python scripts/plot_fixed_calibration.py --root cache/replay-fixed
uv run --offline --locked --no-sync pytest -q
```

The [prospective paired-grid protocol](preregistration-paired-grid.md) remains unchanged. It reserves new initializations and compares matched schedules. A separate replication would need new data orders and an independently chosen architecture to assess transfer.
