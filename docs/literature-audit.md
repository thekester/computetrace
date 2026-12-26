# Does the representation change the token estimate?

**Exploratory audit of archival data.** Relabeling hidden units in a trained decoder changed a weights-only Ridge estimate by as much as **2.16×**. In the numerical check, the largest absolute logit difference was **1.38 × 10⁻¹⁴**. Computing the six weight features from all entries restored stability under the tested relabelings. Its effect on prediction error depended on the evaluation population. The original Ridge and all historical tables remain available.

![Prediction changes on TinyStories and changes in absolute log error across evaluations](../results/literature-audit/checks/symmetry-transfer.png)

[Vector figure](../results/literature-audit/checks/symmetry-transfer.pdf) · [Per-trajectory changes](../results/literature-audit/checks/by_trajectory.csv) · [All contrasts](../results/literature-audit/checks/error_changes.csv)

## What the thirteen papers change in the project

Three follow-ups address open questions in this table. The [fixed-schedule replay](fixed-calibration.md) removes target-dependent fold selection from prediction and tests a monotone loss baseline. The [validation audit](validation-overlap.md) checks shared token sequences between the two historical TinyStories streams. The [refitting study](calibration-refit.md) separates test composition from calibration sensitivity and finds a reversal in the kurtosis ablation.

These are applications of the papers to ComputeTrace. The papers do not report the measurements below. See the [technical reading notes](compute-trace-literature.md) and [methodology review](research-methodology.md) for the comparison populations and references.

| Source and relevant point | Check or correction | Remaining boundary |
|---|---|---|
| [Biderman et al., Pythia, §§2.2–2.4 and Appendix B](https://arxiv.org/pdf/2304.01373v2#page=4) | Check the pinned Pythia aliases, positive optimizer steps and 2,097,152 positions per step across four manifests. All 133 Pythia rows passed, including repeated records across manifests. | This checks the declared clock. Later small models and additional seeds require release-specific provenance. Earlier Pythia versions can have other batch sizes. |
| [Hoffmann et al., Chinchilla, §3 and Appendix F](https://arxiv.org/pdf/2203.15556v1#page=27) | Retain both the all-parameter proxy and causal matrix-operation count. Keep token exposures independent of an assumed compute optimum. | Actual kernels, sequence packing, padding and device utilization remain unmeasured. |
| [Kaplan et al., §1.3](https://arxiv.org/pdf/2001.08361v1#page=6) | Added a fourth convention excluding both vocabulary matrices, counting tied parameters once. Pythia 14M has 14,067,712 total parameters, 7,628,800 after removing the input table and 1,189,888 after removing both. | The new column removes vocabulary parameters only. Kaplan also excludes learned positional embeddings when present. Positions processed can include repeated text. |
| [Unterthiner et al., §4.2](https://arxiv.org/pdf/2002.11448v4#page=5) | Keep layer and matrix-role summaries. Check the original sampled panel against a matched all-entry panel. | CNN accuracy, rank correlation and token calibration answer different questions. Biases and normalization vectors stay outside this six-feature panel. |
| [Zhou et al., Neural Functional Transformers, §3](https://arxiv.org/pdf/2305.13546v1#page=3) | Check consistency under paired expansion-row and contraction-column permutations. The sampled estimator fails this check. | Only one relabeling per checkpoint and one symmetry class were probed. |
| [Schürholt et al., Model Zoos, §3](https://arxiv.org/pdf/2209.14764v1#page=5) | Reject split overlap by trajectory, repository, available history ID, checkpoint ID and weight digest. Check profile identity, step and revision. | Each public repository here represents one trajectory. Undeclared common ancestry or re-encoded copies can escape these checks. |
| [Eldan and Li, TinyStories, p. 2](https://arxiv.org/pdf/2305.07759v2#page=2) | Check local shard identity by content and verify the tokenizer and streams. Only the pinned pair receives the published dataset revision. Record the actual training precision separately from stored dtype. | The local tokenizer, context and architecture differ from the paper. Different shard digests cannot rule out overlapping passages. |
| [Yang et al., Tensor Programs V, Table 3](https://arxiv.org/pdf/2203.03466v2#page=5) | Preserve fan-in RMS as a separate normalization and distinguish it from the stored model's initialization scale. | The controlled sizes vary depth and width. A fan-in rescaling cannot identify a parameterization effect or implement μP training. |
| [Raff, §2](https://arxiv.org/pdf/1909.06674v1#page=2) | Re-run the archived pilot and separately recalculate four observations with NumPy. Require fresh output paths and explicit permission for network retrieval. | Re-execution and a separate calculation on these inputs do not establish independent replication. |
| [Bouthillier et al., §§2–3](https://arxiv.org/pdf/2103.03098v1#page=6) | Vary the coordinate assignment while keeping the fitted estimator fixed. Compare feature panels with identical training trajectories, targets and Ridge settings. | Shared data order, fixed sampling seed and overlapping training folds limit the variance captured here. |
| [Agarwal et al., §§4.1–4.3](https://arxiv.org/pdf/2108.13264v4#page=6) | Weight repeated alternatives within checkpoints, including unequal counts in trajectory summaries. Bootstrap whole trajectories within size. | Three Pythia and five TinyStories trajectories per size provide limited interval resolution. Additional draws cannot add independent histories. |
| [Dehghani et al., §3](https://arxiv.org/pdf/2107.07002v1#page=6) | Show every evaluation axis, including opposite rankings under duration and size holdouts. | There is no prespecified population mixture justifying a single overall winner. |
| [Kapoor and Narayanan, §§2.4 and 3](https://arxiv.org/pdf/2207.07048v1#page=5) | Keep labels and metadata outside the estimator. Validate the prospective device, precision, threads, architecture, exposures, schedule, identities and timestamps. | The retrospective double exclusion uses the reference duration to construct a different fold per test position. This evaluates sensitivity to missing support. It is not a procedure for choosing calibration data for a checkpoint of unknown duration. |

[Manifest and compute checks](../results/literature-audit/checks/verification.json) · [Four accounting conventions](../results/literature-audit/compute/compute_references.csv). All historical columns agreed for all 143 rows. The grown release keeps cumulative FLOP estimates blank. Holding the compute coefficient fixed makes relative compute error equal to relative token error.

## Relabeling test

Use the 225 archived TinyStories snapshots from 15 trajectories, with five trajectories at each size and one common text order. Verify every file digest and reproduce the archived six features and 450 original log predictions to absolute tolerances of 10⁻¹² and 10⁻¹⁰ respectively. Apply one deterministic permutation per layer to the hidden units of each MLP. A generator seeded with 817 plus the zero-based CSV row index supplies the permutations. The pointwise GELU commutes with the permutation and the output projection cancels it. These layers have no biases. Compare FP64 logits on the first 128 validation input positions. Recompute the features using the stored FP32 values. Keep the archived validation loss fixed to isolate the weight representation. No stored model is changed.

For every same-size irregular holdout, fit a calibration-only StandardScaler and Ridge with α = 1 on 60 original checkpoints from four other trajectories. Use this same fit on original and relabeled test weights. The response is log₁₀ cumulative token positions. The symmetric change factor is the larger of the two ratios of the estimates. The dotted line in panel A marks 1.10×. This is a comparison between predictions, separate from error against a training record.

| Features | Median change | Largest change | Change above 1.10× |
|---|---:|---:|---:|
| Sampled weights | 1.134× | 2.162× | 127/225 |
| Loss plus sampled weights | 1.023× | 1.275× | 17/225 |
| All-entry weights, with or without loss | 1.000× | ≤ 1 + 2 × 10⁻¹⁴ | 0/225 per panel |

The historical implementation samples up to 8,192 coordinates per matrix using seed 433. Moving identical values to different positions changes which values are sampled. The exploratory panel replaces three statistics together, the fraction with magnitude below 10⁻⁴, skewness and excess kurtosis. RMS, layer RMS coefficient of variation and last-to-first RMS ratio already use all entries. Each matrix has equal weight. This comparison does not isolate the effect of any single statistic.

[Logit checks and feature values](../results/literature-audit/symmetry/observables.csv) · [Individual predictions](../results/literature-audit/symmetry/predictions.csv) · [Run record](../results/literature-audit/symmetry/run.json)

## Does stability improve accuracy?

For this question, refit on the corresponding unpermuted calibration features in each arm. The error factor is 10 raised to the mean absolute error in log₁₀ tokens over checkpoints. Smaller is better. Each cell shows sampled → all-entry features. The two Pythia cohorts are separate. The same test records recur across protocols.

| Evaluation | Test checkpoints | Weights | Loss plus weights |
|---|---:|---:|---:|
| TinyStories, same size, irregular grid | 225 | 1.486× → 1.452× | 1.063× → 1.058× |
| Standard Pythia, seed | 54 | 1.61× → 2.34× | 1.42× → 1.84× |
| Standard Pythia, seed and duration | 54 | 2.02× → 2.78× | 2.10× → 2.93× |
| Standard Pythia, size | 54 | 3.94× → 2.97× | 2.20× → 1.88× |
| Deduplicated Pythia, size | 24 | 9.52× → 17.01× | 2.73× → 3.93× |
| DataDecide, size | 23 | 4.18× → 7.33× | 2.52× → 2.43× |
| Early Pythia → DataDecide | 23 | 72.37× → 24.34× | 583.42× → 857.06× |
| Primary Pythia → DataDecide | 23 | 4,555.09× → 18.95× | 922,534.65× → 280,881.71× |

Early transfer still produces **0/23 within ±30%** for all four weight-based fits. The calibration median achieves 2.55×. Full transfer also changes the exposure support. No cross-family conclusion can isolate the effects of architecture, tokenizer, corpus and training recipe.

The paired tables use a **reduction** in absolute log error, so a positive value favors the exact panel. Panel B plots the opposite sign, exact minus sampled. For standard Pythia with loss and weights, the reduction was −0.144 [−0.238, −0.067] for joint exclusion and +0.067 [−0.016, +0.127] for size exclusion. For TinyStories weights alone it was +0.0103 [+0.0016, +0.0193]. These are descriptive 95% percentile intervals from 20,000 draws of whole trajectories within size, seed 433. They condition on the recorded fits, omit model-selection uncertainty and have no multiplicity correction. A size holdout here still conditions on the specific three sizes. The matched-control tables assign each target one total weight. With unequal replication, unweighted legacy rank, R² and median-ratio summaries are left blank.

[Standard predictions](../results/literature-audit/grid/predictions.csv) · [Standard paired contrasts](../results/literature-audit/grid/paired_summary.csv) · [TinyStories contrasts](../results/literature-audit/symmetry/paired_summary.csv) · [Pilot predictions](../results/literature-audit/pilot/predictions.csv) · [Pilot trajectory averages](../results/literature-audit/pilot/feature_comparison_macro.csv)

## Reproduction

Run from the root with the locked environment. The full audit requires the original local public weight cache, the 225 archived TinyStories weight files under `cache/controlled-main` and the validation array under `cache/controlled-data`. The last command alone can rebuild the cross-checks and figure from the published tables in a copy of the audit directory without its `checks` subdirectory. Use a fresh root for each replay.

```powershell
$r = 'cache/literature-replay'
uv run --offline --locked --no-sync python -m computetrace.symmetry --output "$r/symmetry"
uv run --offline --locked --no-sync python -m computetrace.matrix_profile --manifest configs/pythia-standard-seeds.csv --compare results/pythia-standard-seeds/features.csv --output "$r/standard"
uv run --offline --locked --no-sync python -m computetrace.grid --features results/pythia-standard-seeds/features.csv --candidate-profiles "$r/standard/checkpoint_profiles.csv" --output "$r/grid"
uv run --offline --locked --no-sync python -m computetrace.matrix_profile --compare results/features.csv --output "$r/pilot"
uv run --offline --locked --no-sync computetrace compute --offline --additional-features results/slm-tavenel/features.csv --additional-features results/pythia-standard-seeds/features.csv --additional-features results/pythia-standard-corpus/features.csv --output "$r/compute"
uv run --offline --locked --no-sync python scripts/audit_literature.py --root $r
```

The recorded CPU wall times were 138.6 s for relabeling and scoring, 31.2 s for the standard profiles, 14.3 s for the grid and 93.5 s for the pilot profiles. Some commands ran concurrently. See [baseline commands](../README.md#reproduce-the-study) for the separate reproductions. The frozen [paired-grid protocol](preregistration-paired-grid.md) retains the original sampled estimator. No reserved initialization was trained here.

**Independent follow-up.** Before collecting a separate cohort, publish a protocol for several permutations per snapshot and multiple independent initialization and data-order blocks. Freeze the sampled and exact panels, report per-trajectory change factors, and compare paired absolute log errors on an unseen architecture. Keep the existing paired-grid cohort dedicated to its declared endpoint.
