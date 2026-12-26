# Frozen protocol for paired shared and irregular checkpoint grids

This prospective comparison tests whether a shared calibration grid lowers absolute log₁₀ token-estimation error relative to an irregular grid. Both arms use the same test checkpoints and calibration trajectories. The existing Pythia and TinyStories cohorts supplied exploratory evidence. This protocol reserves new initializations and a paired design before model training. The plan was frozen locally at SHA-256 `ce56335f0c46b6de51f1dfdbce40321511c76c2d8b99abd75c798a6393ccf3a2`. Publish the protocol, manifest and evaluator in a source commit before generating the new cohort, then use a separate results commit. [Frozen machine-readable plan](../configs/paired-irregular-grid.json)

## Training, split and sample size

- Train 16 small causal decoders, eight trajectories each at nominal 1M and 5M parameters. Use distinct seeds 53001–53016, the pinned TinyStories tokenizer and fixed train and validation streams. Each run uses four CPU threads, FP32, 32 sequences of 128 positions, 512 optimizer steps and 2,097,152 target positions. Use AdamW with constant `3e-4` learning rate, `0.01` weight decay, `1.0` gradient clipping and `0.02` initialization standard deviation. The cohorts differ in width and depth as declared in the manifest. The question conditions on the shared corpus and data order.
- Save the union of a common 12-position schedule and a 12-position irregular schedule for every trajectory. The irregular schedule uses offsets of one to four steps in both directions, with disjoint same-size positions across seeds. This tests the effect of nearby calibration observations versus exactly shared durations. Evaluate six common test anchors at steps 80, 144, 208, 272, 320 and 416, all interior to the calibration support in each arm. The design has 384 saved snapshots and 96 paired test checkpoints across 16 trajectories.
- Leave out one entire trajectory at a time within size. Shared calibration uses the common schedule from the other seven trajectories and includes every tested duration. Irregular calibration uses their irregular schedules and contains none of the six tested durations. Both use 84 calibration observations in each comparison. Test observations, features, training histories and all other estimator settings are paired.
- Include every planned trajectory and checkpoint. A missing run, schedule or metadata mismatch, duplicate checkpoint, or failed fit halts evaluation. Document infrastructure corrections at the original design. The number of runs, anchors and feature panels is fixed before inspecting results.

## Primary comparison and reporting

Use a training-fold `StandardScaler` and Ridge `alpha=1` on validation NLL and the original six weight statistics. The primary metric is `mean(abs(log10(P/T)))` on the six test anchors within each trajectory. Take the irregular-minus-shared difference within each trajectory. Estimate the mean across the 16 paired trajectories with a two-sided 95% percentile interval from 20,000 bootstrap draws, resampling whole trajectories with replacement within each of the two sizes. Fix the resampling seed at 433. The one directional decision passes only if the lower endpoint exceeds `0.02` log₁₀ units. A lower endpoint at or below the margin leaves the directional result inconclusive. The interval quantifies variation across trajectories for these recorded fits. Its scope is the fixed training recipe and two-size mix.

Report loss and weights separately as secondary fits, individual predictions and fold membership, error breakdowns, and paired comparisons. These summaries are descriptive outside the primary decision. Normalized candidates belong to the separate exploratory evaluation.

## Evaluation integrity

The evaluator reconstructs each opaque checkpoint ID from the trajectory, step and recorded weight digest. It checks that all rows share a trainer source digest and PyTorch version, and that each trajectory has one consistent UTC time interval. The exporter checks the weight files against their recorded digests. These local consistency checks cannot establish the date of public registration or independently authenticate the trainer. Compare the recorded source digest with the published trainer and retain the runtime environment.

The primary comparison requires exactly the 96 planned targets in both schedules with 84 calibration observations each. The evaluator writes the six-anchor means for all 16 runs to `paired_schedule_trajectories.csv`. The same feature and resampling restrictions apply to programmatic calls and the command line.

## Execution after protocol publication

The trainer checks the frozen inputs again at launch. Export records the actual device, CPU threads, computation precision, stored dtype, schedule completion and UTC run timestamps. The evaluator rejects inconsistent records. Compare timestamps with the externally published protocol commit before interpreting the result. The archival [relabeling audit](literature-audit.md) has no effect on the frozen estimator, seeds, sample size or decision rule.

Run only after publishing the protocol commit. Use the existing local tokenized dataset and the locked CPU environment. The first command verifies the plan and all three input hashes before launching any training.

```powershell
uv run --offline --locked --no-sync python -m computetrace.paired_grid --check-inputs cache/controlled-data
if ($LASTEXITCODE -ne 0) { throw 'Frozen inputs failed validation' }
uv run --offline --locked --no-sync python -m computetrace.controlled --plan configs/paired-irregular-grid.json --arm full --device cpu --threads 4 --data cache/controlled-data --output cache/paired-irregular-grid
uv run --offline --locked --no-sync python -m computetrace.controlled_export --runs cache/paired-irregular-grid --data cache/controlled-data --output results/paired-irregular-grid-data --expected-runs 16
uv run --offline --locked --no-sync python -m computetrace.grid --controlled-features results/paired-irregular-grid-data/features.csv --controlled-truth results/paired-irregular-grid-data/ground_truth.csv --paired-grid-plan configs/paired-irregular-grid.json --output results/paired-irregular-grid-evaluation
```

Archive the publication timestamp, starts and finishes of the training runs, input hashes, both schedule tables, the 96 checkpoint pairs and `paired_schedule_decision.json` with the results. The historic TinyStories checkpoints are a separate cohort.
