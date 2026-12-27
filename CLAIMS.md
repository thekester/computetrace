# ComputeTrace claims

| Status | Meaning |
| --- | --- |
| `HYPOTHESIS` | Claim proposed for testing. |
| `EXPLORATORY` | Result from an inspected cohort or a comparison defined during analysis. |
| `CONFIRMATORY` | Endpoint and decision rule fixed before a reserved experiment. |
| `REPRODUCED` | Result recalculated from existing inputs or artifacts. |
| `REPLICATED` | A scoped result obtained on new cases. |
| `INCONCLUSIVE` | Available evidence leaves the stated question open. |
| `CONTRADICTED` | Evidence is incompatible with the scoped claim. |

| Claim | Status and scope | Evidence and reproduction |
|---|---|---|
| The v0.1 analysis produces the published tables, report and figures. | `REPRODUCED` from commit `908268e83f6e12e503c0d8228dd8e205e5101fdd`. Four CSVs and four figures matched byte for byte in this environment. | [Archive comparison and command](results/v0.2/baseline/reproduction.json) |
| Early Pythia → DataDecide Ridge with loss and weights has a 583.42× checkpoint-weighted factor. Removing RMS reduces it to 10.13×. | `REPRODUCED` for the published fit, independently recalculated on the immutable pilot. `EXPLORATORY` for feature removal. The calibration-median factor is 2.55×. | [Independent calculation](results/v0.2/independent_verification.json), [ablation commands and data](docs/ablation-study.md#reproduction) |
| RMS is unusually large in the early-transfer test input and pushes predictions upward in this fit. | `EXPLORATORY`. All 23 test values are +8.97 to +22.31 calibration standard deviations away in the positive direction. The contribution ranges from +1.04 to +2.59 log₁₀ tokens. | [Standardization, contributions and commands](docs/distribution-shift.md#reproduction) |
| Pythia 31M at step 30,000 is overestimated by 268.83×. Removing kurtosis from the combined panel reduces the Pythia size holdout factor from 2.73× to 1.79×. | `REPRODUCED` for the outlier estimate, independently recalculated on the pilot. `EXPLORATORY` for feature removal, which worsens the corresponding DataDecide size holdout and early-transfer errors. | [NumPy result](results/v0.2/independent_verification.json), [reproduction commands](docs/ablation-study.md#reproduction) |
| Weight statistics improve some within-regime estimates. | `EXPLORATORY`. In standard Pythia same-size seed holdouts, loss plus weights reaches ±30% on 35/54 predictions, versus 12/54 for loss alone. The gain is +42.59 percentage points with a 95% interval of [+33.33, +53.70] from size-stratified trajectory resampling of the fixed predictions. | [Seed summary](results/v0.2/seeds/summary.csv), [Trajectory analysis and command](docs/statistical-rigor.md) |
| The tested robustness methods leave a large early-transfer error. | `EXPLORATORY`. The best score among the tested loss-only or loss-plus-weights regressors remains above the calibration median in these fixed comparisons. | [Robustness table](results/v0.2/robustness.csv), [exact command](results/v0.2/README.md#published-input-panel) |
| The 95th-percentile distance rules abstain on all early-transfer predictions. | `EXPLORATORY`. Each rule retains 0/23 DataDecide checkpoints and 23/24 Pythia size-holdout checkpoints. Zero coverage leaves transfer error under abstention unestimated. | [Policy counts and reproduction](docs/distribution-shift.md#selective-prediction) |
| Width, initialization or matrix layout may explain part of the transfer gap. | `HYPOTHESIS`. Cross-family comparisons vary several properties together. | [Independent confirmation designs](docs/limitations.md#proposed-independent-confirmation) |
| The within-Pythia improvement extends to independently trained trajectories from another architecture family. | `INCONCLUSIVE`. The trajectory analysis covers one architecture family and holds the released calibration predictions fixed. | [Panel and next prospective evaluation](docs/statistical-rigor.md) |

## Temporal extrapolation and repetition

| Claim | Status and scope | Evidence and reproduction |
|---|---|---|
| At fixed presentations, the combined estimate varies non-monotonically with the prefix length. | `EXPLORATORY` on four conditions at five seeds. On the original validation block the five-pass to one-pass ratio was 1.056 and the ten-pass ratio was 0.962. Six of twenty runs came from the pilot. | [Endpoint estimates and limitations](results/repetition-extension/REPORT.md), [paired observations](results/repetition-extension/pairs.csv) |
| The five-pass increase in estimated presentations persists across validation samples. | `CONTRADICTED` on the same models. The ratio fell to 0.963 on four additional blocks pooled, and 0.940 after removing overlapping windows. Direct loss differences also changed sign. The result depends on the text sample. | [Validation analysis](results/repetition-validation/REPORT.md), [block and mask results](results/repetition-validation/summary.csv) |
| The weights-only extrapolation gap disappears when moments include all matrix entries. | `CONTRADICTED` in the exploratory 1,000-step diagnostic. The factor fell from 5.38× to 5.00×. In both fits 13/15 trajectories exceeded 2×. | [Analysis and commands](docs/campaign-evidence.md), [robust summaries](results/temporal-representation/summary.csv) |
| The 1,000-step diagnostic is reproducible. | `REPRODUCED` arithmetic on an `EXPLORATORY` design. Weights alone yield 32, 3 and 43 tolerance hits on 47 later checkpoints for full, early and count-matched late calibration. | [Methods and commands](docs/temporal-generalization.md), [individual estimates](results/temporal-generalization/predictions.csv) |
| Adding weights to loss reduces early-calibrated Ridge error on later targets. | `INCONCLUSIVE` in the exploratory diagnostic. Trajectory-mean log₁₀ MAE gain +0.002 [−0.019, +0.021]. Tolerance accuracy fell by 21.7 points on average across trajectories. | [Paired effects](results/temporal-generalization/paired.csv), [deletion sensitivity](results/temporal-generalization/seed_deletions.csv) |
| Repeating a shorter prefix ten times changes endpoint estimates at a fixed training budget. | `EXPLORATORY`. Combined Ridge gave a geometric ratio of 0.976 across three new initialization pairs. Individual contrasts differed in sign. Equivalence remains untested. | [Local prospective protocol](docs/repetition-protocol.md), [observations and commands](docs/repetition-results.md) |

## Representation audit

| Claim | Status and scope | Evidence and reproduction |
|---|---|---|
| Relabeling MLP hidden units leaves the historical weights-only estimate unchanged. | `CONTRADICTED` on the archived local decoder cohort. A single permutation per checkpoint changed 127/225 estimates by a factor above 1.10× across 15 trajectories. The largest factor was 2.162×. | [Audit procedure](docs/literature-audit.md#relabeling-test), [changes by trajectory](results/literature-audit/checks/by_trajectory.csv) |
| All-entry features remove sensitivity to the tested permutations. | `EXPLORATORY`. Prediction change factors stayed within 2 × 10⁻¹⁴ of one for both feature panels on this cohort. | [Individual predictions](results/literature-audit/symmetry/predictions.csv), [reproduction](docs/literature-audit.md#reproduction) |
| Full-matrix statistics improve token estimation across all evaluation axes. | `CONTRADICTED` in the fixed comparison. The combined Ridge factor rose from 2.10× to 2.93× on standard joint exclusion and from 583.42× to 857.06× on early transfer. Its point estimate fell from 2.20× to 1.88× on standard size holdout. | [Transfer comparison and uncertainty](docs/literature-audit.md#does-stability-improve-accuracy), [all axes](results/literature-audit/checks/error_changes.csv) |

## Fixed calibration and validation

| Claim | Status and scope | Evidence and reproduction |
|---|---|---|
| Standard Pythia seed, joint and matched predictions can be generated with calibration chosen independently of each test duration. | `REPRODUCED` for 1,512 estimates from the four archived estimators. Each fitted model predicts a whole trajectory before support classification. | [Design and commands](docs/fixed-calibration.md), [verification](results/fixed-calibration/run.json) |
| A monotone loss curve improves both average and threshold accuracy on unseen Pythia positions. | `CONTRADICTED` for the five-duration grid. Its geometric factor improved from 5.95× to 3.78× compared with Ridge loss. Tolerance hits fell from 1/54 to 0/54. | [Estimator results](results/fixed-calibration/summary.csv), [reproduction](docs/fixed-calibration.md#reproduction) |
| The two TinyStories streams have no shared passages of at least 16 tokens. | `CONTRADICTED` for the archived training and validation prefixes. Even restricting matches to story interiors, 1,294 validation targets lie in a matching span. None of the 75 complete validation stories was identical to a complete training story. | [Overlap report](results/tinystories-overlap/report.json), [protocol and limits](docs/validation-overlap.md) |
| Removing all windows touching a shared span preserves the same-size ±30% result in this cohort. | `EXPLORATORY`. Both loss-only and combined fits retained 225/225 hits with 7,040 validation targets. The combined size holdout reached 118/225. Shared text below the threshold and semantic similarity remain untested. | [Audit and commands](docs/validation-overlap.md#reproduction), [scores](results/tinystories-rescore/summary.csv) |

## Sensitivity to calibration histories

| Claim | Evidence status | Audit |
|---|---|---|
| The archived estimates selected for deletion analysis are reproducible. | `REPRODUCED` for 3,006 original predictions. A separate NumPy calculation also checked the 40,830 refitted residuals. | [Archive checks](results/calibration-refit/run.json), [second calculation](results/calibration-refit/verification.json) |
| Removing RMS makes early transfer competitive with the calibration median. | `CONTRADICTED` on all four source deletions. The ablated factor ranged from 7.08× to 17.11× against 2.55× for the median. | [Analysis and commands](docs/calibration-refit.md), [paired scores](results/calibration-refit/comparisons.csv) |
| Dropping kurtosis helps across Pythia source compositions. | `CONTRADICTED` as a general claim. After excluding 31M and refitting, the factor rose from 1.90× to 2.75× for the same 18 test checkpoints. | [Contrasts](results/calibration-refit/contrasts.csv) |
| Adding loss to weights depends on whether the Pythia test duration appears in calibration. | `EXPLORATORY`. Across all three seed-label deletions, loss reduced log MAE on the shared grid and increased it under joint exclusion. | [Results and limitations](docs/calibration-refit.md#all-nine-evaluations) |

## Checkpoint-grid follow-up

| Claim | Status and scope | Evidence and reproduction |
|---|---|---|
| Sharing checkpoint positions reduces log₁₀ MAE by more than 0.02 compared with nearby irregular positions. | `HYPOTHESIS`. The two schedules and 16 new trajectories are preregistered. The reserved experiment has no results in v0.3.0. | [Frozen protocol](docs/preregistration-paired-grid.md), [publication commit](https://github.com/thekester/computetrace/commit/d1ce65af803c7c2e294cdba9f99ef05022ecf44c) |
| Removing the tested duration reduces standard Pythia same-size Ridge accuracy. | `EXPLORATORY`. Loss plus weights falls from 35/54 to 14/54 within ±30%. The matched control gained +38.52 points over the double holdout, with a 95% trajectory-stratified interval of [+28.89, +48.15] after averaging repeated controls within each checkpoint. The drop persists in interpolation. | [Public grid audit](docs/checkpoint-grid.md), [trajectory intervals](docs/statistical-rigor.md#sensitivity-of-the-checkpoint-grid-comparison) |
| TinyStories validation loss estimates unseen durations within a fixed size, with a large drop across size configurations. | `EXPLORATORY`. Loss alone and loss plus weights both achieve 225/225 within ±30% with unseen seeds and durations. Across size configurations, the counts fall to 41/225 and 119/225 respectively. This is a fixed corpus, data order and training recipe. | [Controlled history and commands](docs/controlled-history.md#held-out-estimates) |
| Fan-in RMS improves selected Ridge predictions with a large remaining distribution shift. | `EXPLORATORY`. The factor drops from 583.42× to 7.55× in early transfer while the normalized input has larger calibration-standardized deviations. The median achieves 2.55×. Findings describe fixed comparisons on cached pilot checkpoints. | [Matrix study and commands](docs/checkpoint-grid.md#matrix-statistics) |
| Halving the learning rate yielded one near-match in the six weight statistics at a substantially different token count. | `EXPLORATORY`. In a one-seed TinyStories screen, 122,880 and 53,248 tokens had a maximum difference of 0.352 control standard deviations across these features. One of 240 eligible pairs met the specified rule. | [Confounder screen and commands](docs/controlled-history.md#confounder-screen) |
| The near-match criterion is met in more than 25% of fresh TinyStories seed–slice blocks under the frozen recipe. | `INCONCLUSIVE` after a `CONFIRMATORY` design. The observed proportion was 2/12 (16.67%) with a 95% exact interval of [2.09%, 48.41%]. The threshold, metric and exclusions were published before the 24 runs. | [Published protocol](https://github.com/thekester/computetrace/commit/d15c8f334556876dcd390ed4b052ef7126fd6440), [published results](https://github.com/thekester/computetrace/blob/69eabc34a63c8e8a8ebb5f135c6c5c17406cb00f/results/lr-replication/REPORT.md) |
