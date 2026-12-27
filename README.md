# ComputeTrace

**[Training Token Estimates from Weights Depend on the Calibration Window](paper/main.pdf)**

Research preprint by Théophile Avenel. [LaTeX source, figures and reproduction instructions](paper/README.md)

## What can a checkpoint reveal about training history?

| Research question | Evidence and scope |
|---|---|
| Do weights add information beyond validation loss? | In the [controlled TinyStories holdout](docs/controlled-history.md#held-out-estimates), adding weights reduced geometric error from 1.11× to 1.06×. Both fits reached 225/225 within ±30%. Most test durations fell inside calibration support. |
| How far do estimates extrapolate? | On 47 later checkpoints, weights-only Ridge reached 3/47 hits after early calibration and 43/47 with the same count of later examples. The [temporal study](docs/temporal-generalization.md) reports signed errors, power-law comparisons and trajectory uncertainty. |
| What changes when training data repeat? | At five passes the combined token estimate rose 5.6% on the [original validation block](results/repetition-extension/REPORT.md) and fell 3.7% on [four additional blocks pooled](results/repetition-validation/REPORT.md), relative to one pass. All 20 runs had the same actual budget. |

These are exploratory results. The [preregistered paired-grid experiment](docs/preregistration-paired-grid.md) started separately on 27 December 2026 after verification of the published trainer and input hashes. [Extrapolation figure](results/temporal-generalization/extrapolation.pdf) · [Repetition figure](results/repetition-pilot/repetition.pdf)

The [guide to 22 papers](docs/campaign-evidence.md) connects published methods to these experiments. With all-entry moments, 13 of 15 trajectories still exceed a 2× error factor for early-calibrated weights-only Ridge. The [four-condition repetition study](docs/repetition-extension.md) reuses the six pilot runs and adds fourteen. A [validation follow-up](results/repetition-validation/REPORT.md) checks the estimates and direct language-model losses on four additional blocks of text.

## Study overview

The [trajectory-level uncertainty analysis](docs/statistical-rigor.md) reuses the released standard Pythia predictions and compares trajectory, seed-block and checkpoint resampling. The [scientific methodology](docs/research-methodology.md) covers reproducibility, benchmark selection, and leakage. The [claim register](CLAIMS.md) records the status and scope of each result.

ComputeTrace tests whether language-model checkpoints contain enough information to estimate cumulative pretraining tokens. It compares simple weight statistics with language-model loss, then measures how the estimates hold up on an unseen model size and a different training family. The public pilot and the reanalysis run on a laptop CPU. The archived TinyStories cohort trained locally with GPU autocast and FP32 weights.

The [audit against thirteen papers](docs/literature-audit.md) found that relabeling hidden units changed some weights-only estimates by up to 2.16× on TinyStories. Computing statistics over every matrix entry removed this instability in the audit. The change increased error on several Pythia tests. [Prediction stability and transfer figure](results/literature-audit/checks/symmetry-transfer.pdf)

The [fixed calibration study](docs/fixed-calibration.md) scores all six held-out Pythia checkpoints with a single fit per schedule. It reconstructs 1,512 historical estimates and compares a monotone loss curve with the Ridge estimators. The [TinyStories overlap audit](docs/validation-overlap.md) measures exact shared passages and checks their influence on the loss-based estimates.

The [calibration sensitivity study](docs/calibration-refit.md) refits Ridge after removing whole trajectories. For the same 23 DataDecide checkpoints, early transfer error ranged from 37.34× to 1,634.56× depending on which Pythia source size was removed. Dropping RMS improved each fit, though the calibration median still performed better. [Figure](results/calibration-refit/calibration-refit.pdf)

## Pilot findings

The study evaluated 44 Pythia and 23 DataDecide checkpoints, plus four exploratory SLM-Tavenel releases. Block matrix RMS rose with training tokens across all four Pythia trajectories, with Spearman correlations of 0.77–0.94. DataDecide correlations ranged from −0.90 to 0.03.

Adding weight statistics to WikiText loss reduced held-out Pythia log-MAE from 0.664 to 0.436 and brought 8 of 24 predictions within ±30%, up from 3. Large overestimates raised MAPE from 281% to 1,345%. In DataDecide's own size holdouts, adding weights increased log-MAE from 0.289 to 0.401.

With early Pythia calibration, all 23 DataDecide references fell inside the training-token range. The loss-plus-weights ridge model still placed zero predictions within ±30%. Loss alone placed one within that band, and the baseline using the median of log training tokens placed three. The corresponding geometric error factors were 583×, 5.68× and 2.55×. [Full results](results/report.md), [reference versus predicted tokens](results/figures/predictions.png).

The [follow-up analysis](docs/transfer-diagnostics.md) attributes much of the transfer error to shifted block RMS, examines the Pythia 31M kurtosis transition with exact moments, and tests robust regression, abstention, seed and corpus transfer, and three theoretical compute conventions.

The checkpoint-grid audit found that on standard Pythia, loss plus weights reached ±30% on 35/54 predictions when only the seed was held out and 14/54 when the test duration was also excluded from calibration. Its matched-size control kept the test duration and reached 174/270 repeated predictions. A separate TinyStories experiment uses preassigned irregular durations and local model training. [Checkpoint-grid audit](docs/checkpoint-grid.md), [controlled training history](docs/controlled-history.md)

## Reproduce the study

The immutable v0.1 baseline is [commit 908268e](https://github.com/thekester/computetrace/tree/908268e83f6e12e503c0d8228dd8e205e5101fdd). The [v0.2 runbook](results/v0.2/README.md) records the historical commands. Use fresh output directories with the current code. The two verification scripts accept `--output` and default to `cache/baseline-reproduction` and `cache/verification-reproduction`. [Claims register](CLAIMS.md)

Run the following from the repository root with Python 3.11 and [uv](https://docs.astral.sh/uv/) and the locked environment already available.

```powershell
uv run --offline --locked --no-sync python scripts/reproduce_v01.py
uv run --offline --locked --no-sync python scripts/verify_observations.py
uv run --offline --locked --no-sync computetrace analyze --personal-features results/slm-tavenel/features.csv --output results/analysis-reproduction --abstention-policy max_abs_z
uv run --offline --locked --no-sync pytest -q
```

### Regenerate checkpoint features

Use a separate output directory for re-extraction. `--offline` reads the pinned weights and corpora from `cache/`. Extraction, compute accounting and transition profiling default to offline mode. Only `--allow-download` enables retrieval of missing public weights and corpora. Repeating an extraction with the same settings resumes from its `work/` directory. The SLM-Tavenel option authorizes running the implementation from its pinned model revisions.

```powershell
uv run --offline --locked --no-sync computetrace extract --offline --output cache/reextracted
uv run --offline --locked --no-sync computetrace extract --offline --manifest configs/slm-tavenel.csv --allow-custom-code --output cache/reextracted/slm-tavenel
```

### Docker Desktop

```powershell
docker build -t computetrace:local .
New-Item -ItemType Directory -Force -Path cache,results | Out-Null
$cacheMount = "type=bind,source=$($PWD.Path)\cache,target=/study/cache"
$resultsMount = "type=bind,source=$($PWD.Path)\results,target=/study/results"
docker run --rm --network none --mount $cacheMount computetrace:local extract --offline --output cache/reextracted
docker run --rm --network none --mount $cacheMount computetrace:local extract --offline --manifest configs/slm-tavenel.csv --allow-custom-code --output cache/reextracted/slm-tavenel
docker run --rm --network none --mount $resultsMount computetrace:local analyze --personal-features results/slm-tavenel/features.csv --output results/docker-analysis-reproduction --abstention-policy max_abs_z
```

## Protocol

| Suite | Primary checkpoints | Reference token positions |
|---|---:|---|
| Pythia deduplicated Pile, 14M / 31M / 70M / 160M | 24 | Step × 2,097,152 |
| DataDecide C4, 4M / 10M / 20M / 60M, default seed | 23 | Step × global batch of 32 / 32 / 64 / 96 sequences × 2,048 positions |
| SLM-Tavenel, 1M / 10M / grown 25M / 124M | 4 exploratory releases | Published training records |

Pythia primary checkpoints use steps 1,000, 3,000, 10,000, 30,000, 100,000 and 143,000. Five additional checks per size at steps 32 through 512 increase coverage at small token budgets. DataDecide 4M uses five well-spaced checkpoints through the documented final step 5,725. The other sizes use six each. The DataDecide sequence length comes from the released checkpoint configuration. The manifests pin each selected checkpoint to an immutable Hub revision and carry the reference token positions. Those count presentations, including repeated data. [Pythia paper](https://arxiv.org/abs/2304.01373), [Pythia training protocol](https://github.com/EleutherAI/pythia#using-pythia), [DataDecide paper](https://arxiv.org/abs/2504.11393), [DataDecide model card](https://huggingface.co/allenai/DataDecide-c4-4M), [pinned DataDecide configuration](https://huggingface.co/allenai/DataDecide-c4-4M/blob/1cc8308f532fab34ca2b331f8df737eb5f56fec2/config.json).

The study tests whether weight statistics change across training, whether they improve estimates over loss alone, and whether performance drops across families. Analysis uses the following observations and evaluation designs.

- **Weights.** Compute exact mean, variance, RMS and Frobenius norm from the stored values of two-dimensional transformer-block matrices. Use deterministic samples of up to 8,192 elements per matrix for quantiles, skew, excess kurtosis and the share of values below `1e-4` in absolute value. Average statistics across matrices and export block-level summaries. Ridge uses RMS, its variation across layers, the last-to-first layer RMS ratio, near-zero fraction, skew and kurtosis. Matrix layouts and initializations differ between architectures.
- **Behavior.** Score a 32 KiB UTF-8 prefix of the WikiText-2 raw test split, 100 deterministic synthetic inventory passages and 100 fixed excerpts from *Pride and Prejudice*. Use float32 inference and teacher-forced 256-token windows with stride 192. Each document starts with a BOS token or the EOS fallback. Score each text token once and report cross-entropy, perplexity, next-token accuracy, predictive entropy and bits per source UTF-8 byte. The regression uses only WikiText loss in bits per byte. The other corpora provide descriptive checks. [WikiText test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet), [Gutenberg edition](https://www.gutenberg.org/ebooks/1342).
- **Held-out estimation.** Hold out each size's entire training trajectory within Pythia and within DataDecide. For transfer, train on primary Pythia checkpoints and predict all DataDecide checkpoints. Repeat using Pythia steps 32–3,000 to cover the DataDecide token range. Preprocessing fits only on the training fold. The feature allowlist excludes checkpoint identifiers, training steps, training logs and token labels.
- **Models and metrics.** Predict `log10(training tokens)` using the training-fold median, ordinary least squares, ridge with fixed `alpha=1`, and a random forest with fixed settings. The main comparison uses ridge with loss alone versus ridge with loss and weights. The artifact includes parameter-count and other signal ablations. Report log MAE, its multiplicative factor, MAPE, Spearman correlation, log-space R² and fraction within ±30%. Label in-range and extrapolation cases from the training-fold token ranges.
- **Compute.** Use `6 × N × D` as a theoretical proxy, with `N` the instantiated parameter count including embeddings and counting tied weights once, and `D` the observed or inferred training-token positions. This convention can be imprecise for small models with large embedding tables. Relative compute error equals relative token error under the shared `N`. The grown 25M checkpoint uses its cumulative lineage token budget and has blank compute fields. [Chinchilla paper](https://arxiv.org/abs/2203.15556), [25M model card](https://huggingface.co/athenista/slm-tavenel-25m/blob/a34c08d1bd4b91a244f170ae26096ff059afc37a/README.md).

Each public suite contributes four training trajectories. The checkpoints within a trajectory share history, and the Pythia sizes share a training data order. Cross-family transfer changes architecture, tokenizer, corpus and training regime together. Early calibration places the DataDecide labels inside the Pythia exposure range. The observed input features can still lie well outside calibration support. WikiText and the Gutenberg excerpts may overlap pretraining data. The synthetic passages form a narrow distribution. Training-set membership and the accuracy of frontier-scale compute estimates are outside the study's scope.

## Research context

ComputeTrace is an independent pilot motivated by the PRISM project on verifying declared training compute. Work on popular-text recall estimates model size using a different target and protocol. Research on training-compute thresholds describes the policy context for measurement. [PRISM project](https://prism-research.org/projects/2027a/declared-compute-verification), [popular-text study](https://arxiv.org/abs/2605.29223), [compute threshold study](https://arxiv.org/abs/2405.10799).

The [research glossary](GLOSSARY.md) defines the terms used in the pilot. The [research interview notes](docs/grill-computetrace.md) track the open questions for the next study.

The [literature notes for ComputeTrace](docs/compute-trace-literature.md) connect eight papers to the checkpoint labels, compute conventions, weight features and controlled follow-up experiments.

The [expanded checkpoint-grid evaluation](docs/checkpoint-grid-evaluation.md) reports individual errors, paired differences and trajectory-resampled intervals. It includes a [frozen protocol for the next paired grid experiment](docs/preregistration-paired-grid.md).

## Artifacts

- [Results report](results/report.md) and [full metrics](results/summary.csv)
- [Checkpoint features](results/features.csv), [block-level features](results/layer_features.csv) and [extraction provenance](results/extraction.json)
- [Predictions](results/predictions.csv), [trajectory metrics](results/trajectory_metrics.csv) and [within-trajectory correlations](results/learning_correlations.csv)
- [Learning curves](results/figures/learning_curves.png), [Pythia layer profiles](results/figures/layer_profiles.png), [reference versus predicted tokens](results/figures/predictions.png) and [ridge ablations](results/figures/ablations.png)
