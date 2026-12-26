# Checkpoint-grid audit

The [expanded evaluation](checkpoint-grid-evaluation.md) gives step, size and trajectory breakdowns, paired feature differences and cached standard-Pythia matrix candidates in separate output directories.

In standard Pythia same-size holdouts, the training trajectories are disjoint, but all three seeds at each size share six checkpoint durations. This design estimates performance on a new initialization at known durations. The double holdout tests prediction at an unseen duration on a new trajectory.

| Ridge features | Seed held out | Seed and duration held out | Error factor, seed | Error factor, seed and duration |
|---|---:|---:|---:|---:|
| Loss | 12/54 | 1/54 | 2.52× | 5.95× |
| Weights | 27/54 | 21/54 | 1.61× | 2.02× |
| Loss + weights | 35/54 | 14/54 | 1.42× | 2.10× |

The counts tally predictions within ±30% of the reference. The error factor is `10 ** MAE(log10(tokens))`. All estimates use fixed Ridge `alpha=1` with fold-local standardization. Checkpoint-weighted and trajectory-macro metrics are reported separately.

The combined model achieved 174/270 within ±30% (64.44%, error factor 1.39×) when calibration kept the test duration and dropped a different one. Each control calibration contains 10 checkpoints, as in the actual double holdout, compared with 12 in the seed-only holdout. Each test checkpoint contributes five dependent control predictions. Removing the test duration reduced accuracy at the same calibration size on this panel. That comparison measures sensitivity to the calibration durations included in the fit.

At the 36 interior checkpoints, the seed-only and double holdouts gave 3/36 and 1/36 for loss, 23/36 and 19/36 for weights, and 23/36 and 13/36 for loss plus weights. On the 18 endpoints, after the double exclusion, the counts were 0/18, 2/18, and 1/18, respectively. Weights alone held up better than the combined model on interior Pythia points under this intervention. TinyStories offers an independent setting for assessing whether that ordering persists. [Public audit summary](../results/checkpoint-grid/summary.csv)

![Accuracy and geometric error on standard Pythia](../results/checkpoint-grid/checkpoint_grid.png)

## Split definitions

| Protocol | Calibration and test |
|---|---|
| `seed_holdout` | Calibrate on other complete trajectories at the same size, test the held-out trajectory. |
| `seed_step_holdout` | Hold out the trajectory and remove every calibration checkpoint with the target token count. Remove equal optimizer steps when every trajectory has the same constant token-to-step ratio. |
| `matched_step_control` | Keep the target token count and drop an alternative with the same count of removed observations from each calibration trajectory. Enumerate all eligible alternatives. |
| `interpolation_holdout` | Restrict the double holdout to test tokens strictly between calibration extrema after removal. |
| `extrapolation_holdout` | Restrict the double holdout to test tokens outside the resulting calibration range. |
| `size_holdout` | Test a held-out width within the available family or controlled cohort. |
| `corpus_holdout` | Transfer both directions between standard and deduplicated Pythia, matched by size, seed and token positions. |
| `architecture_holdout` | Transfer both directions between primary GPT-NeoX Pythia and OLMo DataDecide checkpoints. This comparison changes the corpus, tokenizer, optimizer configuration, size and schedule together with architecture. |

Optimizer steps index exposure only under a common batch convention. The double holdout always enforces token-count disjointness. It allows numeric step overlap when an equal step represents a different token count. The other protocols in `analysis.py` retain their existing names and behavior.

## Matrix statistics

For all 67 cached public pilot checkpoints, profile the stored two-dimensional, floating-point transformer block matrices. These diagnostics use the incoming dimension of conventional `(out, in)` linear weights as fan-in. Predefined panels replace the single RMS with mean `sqrt(fan_in) * RMS`, replace it with two attention and MLP RMS values, or replace sampled excess kurtosis with the all-element excess kurtosis. The tables also export separate matrix-type profiles (QKV, attention output, MLP expansion, contraction and other), and layer quantiles pooled over independently sampled entries (up to 8,192 per matrix). Matrix summaries weight matrices equally. For fused projections, the unit is the stored matrix. The controlled model family has an explicit initial Gaussian scale and reports RMS relative to that scale in its diagnostic tables.

| Ridge panel | Pythia size holdout | DataDecide size holdout | Early Pythia → DataDecide | Full Pythia → DataDecide |
|---|---:|---:|---:|---:|
| Loss + weights | 2.73× | 2.52× | 583.42× | 922,534.65× |
| Fan-in RMS replacement | 2.55× | 2.50× | 7.55× | 2,393.15× |
| Attention and MLP RMS replacement | 2.74× | 2.51× | 839.94× | 402,203.67× |
| Exact excess kurtosis replacement | 3.55× | 2.63× | 634.07× | 799,863.55× |
| Calibration median | 4.93× | 3.04× | 2.55× | 67.98× |

Fan-in RMS lowered the error in these fixed Ridge fits. In early transfer, the RMS input shifted from +8.97–22.31 calibration standard deviations to +20.81–55.10 after normalization, while the error improved. The fitted contribution depends on the other features and training-fold coefficients. This experiment provides evidence of improved error in the reported fits, with a large remaining distribution shift. The early-transfer median retained the lowest error of these comparisons. Exact excess kurtosis increased error in both size holdouts and in early transfer. [Error table](../results/weight-profile/feature_comparison.csv), [standardized ranges](../results/weight-profile/feature_shift.csv)

Across four deduplicated Pythia sizes at the same token count, the fan-in normalization reduced the largest-to-smallest RMS ratio at the two earliest primary counts (2.83× to 1.25× and 2.02× to 1.39×) and increased it at the four later counts. The log-RMS slope versus log parameters moved from negative at all six durations to positive at five of six. The relationship between RMS and model size varies with the stage of training in this panel. [Matched-size analysis](../results/weight-profile/matched_size_shift.csv)

The Pythia 31M mean block-matrix excess kurtosis changes from 1.39 to 16.78 using all values at steps 10,000 and 30,000, compared with 1.48 to 15.66 with sampled values. The spectral probe profiles these two checkpoints only. A seeded rank-12 approximation gives the leading singular values, approximate spectral norm and stable rank. The entropy describes energy among the estimated leading values. Adjacent-layer cosine uses the same named matrix and matching shape. The spectral variables are exploratory diagnostics and were excluded from Ridge. [Checkpoint moments](../results/weight-profile/checkpoint_profiles.csv), [spectral matrices](../results/weight-profile/spectral-probe/matrix_profiles.csv)

## Reproduction

Run from the root of the repository with the locked CPU environment. The grid uses the three existing public CSV panels. The matrix commands use the cached checkpoint files pinned in `configs/checkpoints.csv` and fail if a required file is missing.

```powershell
uv run --offline --locked --no-sync python -m computetrace.grid --output results/public-grid-reproduction
uv run --offline --locked --no-sync python -m computetrace.matrix_profile --compare results/features.csv --output results/weight-profile-reproduction
uv run --offline --locked --no-sync python -m computetrace.matrix_profile --select pythia-31m@step10000 --select pythia-31m@step30000 --spectral --output results/spectral-probe-reproduction
uv run --offline --locked --no-sync pytest -q
```

The public grid exported 406 folds and 2,464 prediction rows across all eight protocols. Subset predictions appear under their own protocol and under the corresponding region in the named seed baselines. [Fold membership](../results/checkpoint-grid/split_membership.csv), [individual predictions](../results/checkpoint-grid/predictions.csv), [input hashes and elapsed time](../results/checkpoint-grid/run.json), [matrix run](../results/weight-profile/run.json), [spectral run](../results/weight-profile/spectral-probe/run.json)
