# How far can token estimates extrapolate?

**Exploratory reanalysis of the 225 archived TinyStories checkpoints.** The 15 training histories cover three sizes, five seeds per size and one shared corpus order. The earlier [225/225 result](controlled-history.md#held-out-estimates) for loss and the combined Ridge panel included 219 interior predictions. Restricting calibration to early training changes the question.

## Reproducing the 1,000-step diagnostic

Hold out one complete trajectory within size. Test its checkpoints strictly after step 1,000. For each of the four other runs, use all 15 checkpoints, only those through step 1,000, or the latest *k* checkpoints where *k* is that run's early count. These arms share exactly 47 targets. Each cell gives hits within ±30% and geometric error factor.

| Ridge inputs | Full range | Early only | Late, matched count |
|---|---:|---:|---:|
| Validation NLL | 47/47 · 1.13× | 40/47 · 1.28× | 47/47 · 1.07× |
| Six weight statistics | 32/47 · 1.29× | 3/47 · 5.38× | 43/47 · 1.18× |
| NLL and weights | 47/47 · 1.07× | 30/47 · 1.27× | 47/47 · 1.07× |

The matched comparison changes temporal coverage at fixed count. It also removes early examples and changes the fitted feature scales. For weights, switching from early to late calibration reduced trajectory-mean log₁₀ MAE by 0.670, with a paired 95% interval of [0.531, 0.806]. A separate calculation in the [regression tests](../tests/test_temporal_generalization.py) checks all 423 diagnostic Ridge predictions against NumPy normal equations.

With early calibration, loss underestimated all 47 targets. Weights overestimated all 16 at 1M and all 15 at 5M, but underestimated 13/16 at 10M. The weights-only factors by size were 9.29×, 4.16× and 3.98×. Pooling signed errors obscures that reversal.

**Does adding weights help over loss?** The trajectory-mean reduction in absolute log₁₀ error was 0.002 [−0.019, 0.021]. The change in tolerance accuracy was −21.7 percentage points [−32.8, −11.1]. Removing one seed label across all sizes and refitting made combined Ridge worse than loss alone on both metrics in all five checkpoint-weighted comparisons. Weights alone ranged from 3.99× to 6.00×. Deletions change the targets as well as the calibration pool.

[Predictions and signed errors](../results/temporal-generalization/predictions.csv) · [Scores by size](../results/temporal-generalization/summary.csv) · [Paired intervals](../results/temporal-generalization/paired.csv) · [Refits after deletion](../results/temporal-generalization/seed_deletions.csv)

## Temporal distance

![Geometric error as a function of distance from calibration](../results/temporal-generalization/extrapolation.png)

The panels have different logarithmic vertical scales. Within each panel, each checkpoint contributes once per method. The horizontal ratio is test presentations divided by the **largest observed calibration exposure** in its fold. Bins exclude their left endpoint and include their right endpoint. The 20% origin adds observations beyond 3×. In that last bin, 28 targets gave factors of 1.65× for loss, 36.60× for the combination and about 1.31 million for weights. These are unconstrained regression predictions far outside their fitted range. No predictions were truncated. Ratio bins differ in size composition and training stage.

[Vector plot](../results/temporal-generalization/extrapolation.pdf) · [All forward bins and estimators](../results/temporal-generalization/ratios.csv)

| Calibration interval | Test checkpoints | Ridge loss | Ridge weights | Ridge combined | Matched spread, weights |
|---|---:|---:|---:|---:|---:|
| First 40% | 50 | 1.29× | 4.87× | 1.29× | 1.30× |
| First 60% | 26 | 1.23× | 2.27× | 1.16× | 1.32× |
| First 80% | 11 | 1.20× | 1.79× | 1.10× | 1.48× |
| Last 60% | 175 | 1.25× | 3.35× | 2.47× | 1.72× |

Cutoffs use the [planned](../configs/controlled-history.json) 2,441 × 4,096 = 9,998,336 targets, rounded down to integer tokens. The early side includes the boundary. Reverse calibration uses exposures above 40% to predict at or below 40%. The ratio is recorded for every prediction, but only forward restricted tests enter the distance plot. The spread controls choose evenly spaced **ranks** including the endpoints of each full source trajectory, rounded to the nearest index, with the same per-source counts and test observations as the restricted arm.

Rolling origins at 20%, 40%, 60% and 80% predict only the following 20 percentage points of the held-out trajectory. The four disjoint windows contain 37, 24, 15 and 11 targets. Calibration expands across other trajectories. Neither the target's past nor its future enters fitting. Forward windows overlap, and the final forward and rolling windows coincide. Three runs have no snapshot in (60%, 80%] and four have none above 80%. All empty windows are logged. A fit requires eight calibration observations across at least two source runs. All 293 nonempty schedules qualified.

[Fold audit](../results/temporal-generalization/folds.csv) · [Checkpoint membership](../results/temporal-generalization/membership.csv) · [Input digests and versions](../results/temporal-generalization/run.json)

## Competing estimators and coverage

All feature transforms are fitted on calibration alone. Ridge uses StandardScaler and α = 1. The original weights are RMS, layer RMS coefficient of variation, last-to-first RMS, near-zero fraction, skew and kurtosis. Robust Ridge substitutes RobustScaler. Bayesian Ridge uses the same standardization as Ridge. Other comparators use the median log₁₀ exposure, decreasing isotonic regression with endpoint clipping, and ordinary least squares of log₁₀ exposure on log₁₀ validation NLL.

For the 47 diagnostic targets under early calibration, all methods made 47 predictions. Log-log loss gave 31 hits and 1.22×, free and constrained power laws each gave 25 hits and 1.37×, isotonic gave 14 and 1.67×, and the median gave zero and 7.88×. Combined robust Ridge gave 22 and 1.47×. Combined Bayesian Ridge gave 35 and 1.19×. Ranking by the same data used to choose these analyses is exploratory.

Both power laws minimize squared NLL residuals for L(D) = c + B(D/s)⁻ᵅ, where s is the minimum calibration exposure and A = B sᵅ. For each exponent, solve for a nonnegative amplitude and intercept by least squares. The free intercept can be negative. The constrained fit restricts c to [0, minimum calibration loss] and recomputes B at a binding limit. Search α in [10⁻⁵, 10] by bounded scalar minimization and check endpoints. Invert in log space using log₁₀ s + (log₁₀ B − log₁₀(L − c))/α.

A flat loss, fewer than three distinct exposures, zero amplitude, an exponent within 1% of the lower limit or 10⁻⁵ of the upper limit, or a Jacobian condition number above 10⁸ flags an unidentifiable fit. These numerical screening choices cannot establish scientific identifiability. Solver failures, nonfinite predictions and L ≤ c have separate status codes. Failed attempts retain their rows with blank estimates. [Fit diagnostics](../results/temporal-generalization/fits.csv) include tentative parameters even for rejected optima. Five free fits were unidentifiable, leaving 35/47 predictions in the late matched arm and 164/175 in reverse. No other failures or impossible inversions occurred in the main panel.

Signed error is log₁₀(predicted / observed). A hit requires a ratio in [0.70, 1.30]. Geometric factor is 10 raised to mean absolute signed error. Coverage is successful predictions divided by attempted predictions. Summary errors and hit rates condition on successful predictions. Paired contrasts use common successes only and report eligible and paired counts. Positive gains favor the candidate. Average paired differences within trajectory and then equally across trajectories. Resample whole trajectories within size, 20,000 percentile draws with seed 433, holding predictions fixed. These unadjusted intervals omit refitting uncertainty and shared corpus effects. There are five seed labels, reused across sizes. The 14,182 prediction attempts contain many repeated observations.

## Planning checks

The [nearest observed calibration durations](../results/temporal-planning/nearest.csv) use all four same-size source trajectories. For each test, group the absolute offset from its nearest source by percentage of test exposure. Exact matches were absent, 98 gaps fell in (0%, 2%], 98 in (2%, 5%], 23 in (5%, 10%] and six in (10%, 20%]. None exceeded 20%. The [gap scores](../results/temporal-planning/gaps.csv) describe natural variation only. A controlled comparison with exact and ±40% positions requires new snapshots. No weights were interpolated.

For a separate future study, assume fixed calibration and fresh independent test seed blocks, each spanning all three sizes. Average the early diagnostic loss-minus-combined absolute log error within run, then across sizes per seed. The [five historical blocks](../results/temporal-planning/blocks.csv) have sample SD 0.0184. Simulate 20,000 normal panels per sample size (seed 433), asking whether the lower endpoint of a two-sided 95% Student interval exceeds zero. With a hypothetical 0.02 gain, about a 4.7% ratio of geometric factors, [simulated detection](../results/temporal-planning/power.csv) rises from 45% at five blocks to 93% at twelve. Doubling the assumed SD reduces those estimates to 16% and 41%. These are planning scenarios. The pilot has few blocks and overlapping training folds. No registered sample size or decision is changed.

## Reproduction

Run at repository root in the locked environment with fresh destinations. No training or network access is required.

```powershell
uv run --offline --locked --no-sync python -m computetrace.temporal_generalization --output cache/replay-temporal
uv run --offline --locked --no-sync python -m computetrace.temporal_planning --predictions cache/replay-temporal/predictions.csv --output cache/replay-planning
uv run --offline --locked --no-sync pytest -q
```

The [paired-grid protocol](preregistration-paired-grid.md) runs separately and concerns small local schedule offsets. The [repetition pilot](repetition-results.md) changes the training stream in a separate cohort.
