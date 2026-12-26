# ComputeTrace v0.2 results and reproduction

The immutable reference is [commit 908268e](https://github.com/thekester/computetrace/tree/908268e83f6e12e503c0d8228dd8e205e5101fdd). The v0.2 experiments ran on a laptop CPU using local CSVs and the existing locked environment. The main panel uses the published 67 Pythia and DataDecide checkpoints plus four SLM-Tavenel releases. The supplemental panels use the already extracted standard Pythia seeds and matched corpus CSVs. No checkpoint extraction or download is required for these runs.

## Reproduce the baseline and verify the four observations

Run all commands from the repository root with the locked environment already available. `uv sync --offline --locked` can recreate it when its dependencies are cached.

```powershell
uv run --offline --locked --no-sync python scripts/reproduce_v01.py
uv run --offline --locked --no-sync python scripts/verify_observations.py
```

The first command reads the source and inputs directly from the v0.1 commit and executes that code in a temporary directory. It compares all four numeric tables with the committed originals, records byte comparisons for the tables and PNGs, and compares the report text. The second command reads the committed input CSV and uses a separate NumPy calculation of the centered Ridge normal equations. [Baseline comparison](baseline/reproduction.json), [independent calculation](independent_verification.json).

## Published-input panel

```powershell
uv run --offline --locked --no-sync computetrace analyze --personal-features results/slm-tavenel/features.csv --output results/v0.2 --abstention-policy max_abs_z
```

This command runs the original five protocols. It produces the primary result for every feature ablation, standardization range, coefficient, contribution, residual, robust method and abstention policy discussed in the v0.2 reports. `max_abs_z` selects one policy in the per-checkpoint export. All three distance rules and the full-coverage comparator are evaluated at the fixed quantiles regardless of which rule is selected. [Run metadata](run.json), [checkpoint-level metrics](summary.csv), [per-trajectory metrics](trajectory_metrics.csv), [trajectory-equal summaries](trajectory_summary.csv).

## Supplemental CSV panels

```powershell
uv run --offline --locked --no-sync computetrace analyze --features results/pythia-standard-seeds/features.csv --output results/v0.2/seeds --abstention-policy max_abs_z
uv run --offline --locked --no-sync computetrace analyze --comparison-features results/pythia-standard-corpus/features.csv --protocol paired_corpus_transfer --output results/v0.2/corpus
```

The first command runs standard Pythia seed holdouts at the same size and size holdouts across seeds. The second runs both directions of standard versus deduplicated Pythia at matched size, seed and token positions. These commands reanalyze existing measurements from the earlier follow-up. [Seed metrics](seeds/summary.csv), [seed run metadata](seeds/run.json), [matched corpus metrics](corpus/summary.csv), [matched corpus run metadata](corpus/run.json).

## Artifact guide

| Artifact | Unit of observation |
|---|---|
| [`predictions.csv`](predictions.csv) | Held-out checkpoint × fold × estimator × feature panel, including signed and absolute log residuals |
| [`summary.csv`](summary.csv) | Protocol and estimator, weighting checkpoints equally |
| [`trajectory_metrics.csv`](trajectory_metrics.csv) | Family and trajectory within each protocol and estimator |
| [`trajectory_summary.csv`](trajectory_summary.csv) | Protocol and estimator, weighting trajectories equally |
| [`feature_ablation.csv`](feature_ablation.csv) | Fold or pooled protocol, recording parent panel, deletion and change in log MAE |
| [`feature_distribution_shift.csv`](feature_distribution_shift.csv) | Fold and feature, including raw and standardized calibration and test ranges |
| [`calibration_z_scores.csv`](calibration_z_scores.csv) and [`ridge_contributions.csv`](ridge_contributions.csv) | Calibration and held-out checkpoint terms of each nonempty standardized Ridge fit |
| [`outlier_checkpoints.csv`](outlier_checkpoints.csv) | Held-out Ridge cases with an absolute log₁₀ residual of at least 1 |
| [`robustness.csv`](robustness.csv) | Original and robust methods with loss and with loss plus weights |
| [`abstention.csv`](abstention.csv) and [`abstention_predictions.csv`](abstention_predictions.csv) | Coverage and retained error, plus the threshold and decision for each checkpoint |

An intercept-only Ridge fit has no feature rows. Scores with empty retained sets or unrepresentable materialized estimates leave the corresponding numeric fields blank. The prediction table retains finite log-space values for analyses of extreme extrapolation.

Figures are available as vector PDFs and 260 DPI PNGs. [Ablations](figures/leave_one_feature_out.pdf), [feature shift and the Pythia residual](figures/shift_and_outlier.pdf), [coverage and error](figures/coverage_error.pdf).

## Validation

```powershell
uv run --offline --locked --no-sync pytest -q
```

| Run completed on the i7-12650H host | Elapsed |
|---|---:|
| v0.1 archive reproduction and comparisons | 7.295 s |
| Independent NumPy verification | 0.033 s |
| v0.2 published-input analysis | 12.561 s |
| v0.2 standard-seed CSV analysis | 10.995 s |
| v0.2 matched-corpus CSV analysis | 7.027 s |
| Full pytest suite, 33 passed | 8.37 s |

The v0.2 analyses and test suite ran concurrently on the same host. The values are per-run wall times, with figure generation and CSV writes included in analysis time. The baseline reproducer checks 1,455 rows across four tables. The analyses produced 5,626, 6,264 and 2,088 checkpoint prediction records in the published-input, seed and corpus panels respectively. Available physical memory was about 63.7 GiB and each analysis limited numerical libraries to one thread. The tests used tiny local fixtures for extraction paths.

[Distribution shift](../../docs/distribution-shift.md), [ablation study](../../docs/ablation-study.md), [limitations and independent tests](../../docs/limitations.md), [claims register](../../CLAIMS.md).
