# Scientific methodology for ComputeTrace

This guide applies five research papers to evaluations that estimate cumulative pretraining tokens from checkpoint observables. The experiment defines the population, the information available to the estimator, and the training histories that support its uncertainty interval.

## From the literature to the benchmark

| Source | Application to ComputeTrace |
| --- | --- |
| Raff, independent reproducibility | Raff attempted 255 implementations from written descriptions and reported 162 successes under the study's criteria. Record which evidence comes from rerunning archived code, independently reconstructing a calculation, or evaluating a frozen method on fresh data. Publish enough detail to reconstruct one feature, exposure label, prediction and score, including split membership and numerical tolerances. [§2](https://arxiv.org/pdf/1909.06674v1#page=2) |
| Bouthillier et al., benchmark variance | Distinguish initialization, training-data sampling and order, optimizer settings, architecture, checkpoint schedule and calibration fit. Record which are fixed, crossed or sampled. Pair feature panels on the same held-out checkpoints and calibration assignments. A claim about the full selection-and-fitting procedure requires repeating those steps within each outer calibration split. A fixed hyperparameter comparison estimates performance conditional on that choice. [§§2, 3.2 and 5](https://arxiv.org/pdf/2103.03098v1#page=6) |
| Agarwal et al., few-run uncertainty | Resample entire training trajectories, stratifying by size when the target fixes the size mix. Keep all six checkpoints from a Pythia trajectory together. Figure 6 found undercoverage with three runs in its Atari analysis. Treat the three-seed-label sensitivity as descriptive. Tolerance curves can supplement log-MAE, with pointwise bands labeled as such. Show tail errors alongside any trimmed summary. Resampling saved predictions conditions the interval on the recorded fits. [§§4.1–4.3 and Figure 6](https://arxiv.org/pdf/2108.13264v4#page=6) |
| Dehghani et al., benchmark selection | Name the generalization axis in each result. A new initialization at known durations, a new duration, a new size and a new architecture family define different evaluations. Freeze inclusion rules and weights before comparing estimators. Report estimates separately by axis and expose changes in model ordering. [§§3 and 7](https://arxiv.org/pdf/2107.07002v1#page=6) |
| Kapoor and Narayanan, leakage | Provide evidence for split separation, legitimate inference inputs, and a test population that matches the claim. Keep step, reference exposure and identifiers that encode them outside the estimator's features. Fit preprocessing and select models using calibration only. For independent-trajectory transfer, keep near-duplicate snapshots and branches of the same training history together. A held-out duration is an extra requirement when the claim concerns unseen exposure. [§§2.4, 3.2 and Appendix A](https://arxiv.org/pdf/2207.07048v1#page=7) |

## What the existing panels cover

- **Archived reproduction.** The v0.2 runbook records checks on outputs from immutable v0.1 inputs. The claim register identifies specific estimates independently recalculated from archived artifacts. [Runbook](../results/v0.2/README.md) · [Claim register](../CLAIMS.md)
- **Standard Pythia.** There are 54 checkpoint predictions per protocol from nine trajectories across three sizes and one architecture family. The trajectory-stratified intervals describe those frozen predictions. The crossed seed-label sensitivity has three blocks. Additional checkpoints within the same histories would refine duration coverage while leaving the number of independent trajectories unchanged. [Trajectory analysis](statistical-rigor.md)
- **New duration.** The seed-only panel deliberately shares checkpoint durations across trajectories. This matches the known-duration question when the estimator has no target label at inference. The double holdout adds a duration exclusion to support the new-duration question. Its matched-size control produces five dependent predictions per test checkpoint. A result on standard Pythia alone remains scoped to its data and architecture. [Checkpoint grid](checkpoint-grid.md)
- **Controlled local training.** The TinyStories panel has a shared training-data prefix and irregular preassigned save positions. It varies initialization and records the relevant metadata. Corpus-order variation and independent architecture-family transfer require distinct evidence. [Training history](controlled-history.md)

## Worked review of the benchmark definition

Recompute the tolerance count directly from the saved reference and predicted tokens. Use `abs(predicted / reference - 1) <= 0.30` on the same 54 distinct Pythia checkpoints, with the original pairing by trajectory and checkpoint. The two regimes reverse the ordering of the fixed Ridge panels under this metric.

| Pythia calibration regime | Weights only | Loss + weights | Change from adding loss to weights |
| --- | ---: | ---: | ---: |
| New seed at known durations | 27/54 | 35/54 | +14.81 pp |
| New seed and unseen duration | 21/54 | 14/54 | −12.96 pp |

This calculation verifies the published tolerance metric from exported predictions. An independent implementation of checkpoint extraction and calibration would test a wider part of the written protocol. The reversal is `EXPLORATORY` and specific to the Pythia panel and tolerance metric. The regimes also differ in calibration size. To assess the effect of removing the tested duration at equal sample size, use the matched control and average its repeated alternatives within checkpoint before resampling trajectories. Nine training trajectories support the comparison. [Predictions](../results/checkpoint-grid/predictions.csv), [Matched control and intervals](statistical-rigor.md#sensitivity-of-the-checkpoint-grid-comparison)

Run the following from the repository root. It uses only Python's standard library and the exported predictions.

```powershell
@'
import csv

with open('results/checkpoint-grid/predictions.csv', newline='', encoding='utf-8') as fp:
    rows = list(csv.DictReader(fp))
expected_keys = None
for protocol in ('seed_holdout', 'seed_step_holdout'):
    for signals in ('weights', 'loss+weights'):
        group = [r for r in rows if r['comparison'] == 'standard_pythia_same_size'
                 and r['protocol'] == protocol and r['method'] == 'ridge' and r['signals'] == signals]
        keys = {(r['trajectory'], r['ref'], r['tokens']) for r in group}
        assert len(keys) == len(group) == 54
        assert len({r['trajectory'] for r in group}) == 9
        if expected_keys is None:
            expected_keys = keys
        assert keys == expected_keys
        count = sum(abs(float(r['predicted_tokens']) / float(r['tokens']) - 1) <= .30 for r in group)
        print(protocol, signals, count, len(group))
'@ | python -
```

## Record for the next experiment

Both projects use the same review questions. Fill the record before the reserved run and attach the evidence after execution.

| Record field | What to specify |
| --- | --- |
| Claim and population | Generalization target, primary contrast, metric, weights and practical margin. |
| Inputs and split | Allowed observations and when they become available, group key for the split, and verification of train–test separation. |
| Sources of variation | Fixed, crossed and sampled factors. Pairing unit, independent unit, counts per stratum and uncertainty procedure. |
| Frozen decision | Sample size, exclusions, missing-data handling, numerical tolerance and decision rule. Link the protocol version published before execution. |
| Evidence and limits | Input revisions, code version, reproduction command, per-unit outputs, scope of any independent check and status in `CLAIMS.md`. |

1. **Population and assignment.** Define the primary generalization axis before opening test labels. Assign whole trajectories to calibration and evaluation. Group branches from common training histories when testing independent-trajectory transfer. Freeze the duration grid and exclusions if unseen duration is part of the claim.
2. **Information boundary.** List the allowed input columns and timing of access. Keep labels and metadata that reveal them in the evaluator. Verify grouping, duration overlap when relevant, and snapshot duplication. Fit standardization, feature selection, hyperparameters, and abstention thresholds using calibration only. Freeze the fitting procedure before evaluating the reserved data.
3. **Primary comparison.** Fix the feature panels, comparator, minimum meaningful error change, metric, trajectory count and size strata, weighting, interval procedure, exclusions, and decision rule. Report additional tolerance and coverage metrics with their denominators. Distinguish the fixed-prediction interval from a full-pipeline evaluation with refitting.
4. **Artifacts and decisions.** Publish the protocol and code before training or opening labels for the reserved evaluation. Archive the relevant manifests and hashes, commands and exit statuses, fold membership, individual predictions and trajectory contrasts. Report exploratory analyses and prospective decisions with the appropriate status in the [claim register](../CLAIMS.md).
