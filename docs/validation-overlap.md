# TinyStories validation overlap

**Exploratory audit of the archived controlled cohort.** The same validation stream supplied the loss feature for every historical checkpoint. Separate shards can still share text. Following the data separation questions in [Kapoor and Narayanan, §2](https://arxiv.org/pdf/2207.07048v1#page=5), we checked the actual token streams and rescored the saved models. The [TinyStories paper](https://arxiv.org/pdf/2305.07759v2#page=2) describes the source domain. These measurements apply only to [our local decoder recipe](controlled-history.md), byte-level BPE and consumed prefixes.

## How much text repeats?

The completed runs consumed 9,998,336 next-token targets and one initial input. The evaluator uses 16,384 targets and one initial input. File hashes must match the archived cohort. The overlap search uses a bucket filter for candidate pairs, verifies exact token equality and extends each maximal match. It visits all token offsets including chunk boundaries. For each threshold we count the union of covered validation targets, excluding position zero. A target can occur in many matches. It counts only once per threshold.

| Minimum exact length | Targets in a shared span | Targets in a shared span within stories |
|---|---:|---:|
| 16 tokens | 1,769 / 16,384 | 1,294 / 16,384 |
| 32 tokens | 167 / 16,384 | 97 / 16,384 |
| 64 tokens | 0 / 16,384 | 0 / 16,384 |
| 128 tokens | 0 / 16,384 | 0 / 16,384 |

The longest exact match was 35 tokens in the packed stream and 33 after cutting matches at story separators. No complete validation story matched a complete training story among the 75 complete validation stories. The document check compares token sequences between two separators and excludes the possibly truncated final story on each side. The span check includes available fragments. The full-stream scan is a conservative upper bound for earlier snapshots. Per-checkpoint coverage clips matches at the last consumed token. No per-checkpoint coverage value is an estimator input.

[Search record and input hashes](../results/tinystories-overlap/report.json) · [Maximal spans by token offset](../results/tinystories-overlap/spans.csv) · [Checkpoint-specific counts](../results/tinystories-overlap/checkpoints.csv)

## Loss sensitivity

We verify each stored checkpoint against its SHA-256 digest and use CPU FP32 inference on the original sequence boundaries with batches of 32 sequences of 128 positions. The baseline uses all 16,384 targets. Two alternatives remove targets from the score using the same fixed mask for all trajectories, sizes and durations. Both use the inclusive packed-stream matches of length at least 16 from the complete common training prefix. The mask never depends on which checkpoint is being predicted.

- **Exclude targets** retains 14,615 targets. Excluded tokens can still occur in the input context of retained targets.
- **Exclude windows** retains 55 full sequences or 7,040 targets. It excludes any sequence with a matched input or target token, including overlaps across a window boundary.

Run the original loss-only and combined Ridge regressions for each scoring condition with unchanged weight features and training-fold preprocessing. The comparison uses the full CPU score as the reference to isolate the mask effect. The historical GPU used BF16 autocast, which can change the loss slightly. The separate archived row checks the original scoring convention. All arms use the same test checkpoints. The irregular holdout excludes an entire trajectory at fixed size. Size holdout excludes every trajectory of the test size.

### Results on 225 saved checkpoints

The cells give the geometric error factor and the number of predictions within ±30%. Every column contains the same 225 checkpoints from 15 trajectories.

| Evaluation | Full CPU | Exclude targets | Exclude windows |
|---|---:|---:|---:|
| Same size, loss | 1.112× · 225 | 1.106× · 225 | 1.106× · 225 |
| Same size, loss + weights | 1.063× · 225 | 1.063× · 225 | 1.062× · 225 |
| Held-out size, loss | 1.623× · 41 | 1.606× · 40 | 1.613× · 40 |
| Held-out size, loss + weights | 1.332× · 119 | 1.324× · 119 | 1.327× · 118 |

The same-size tolerance result survived both exclusions. Across sizes the combined score still missed the tolerance on 107/225 checkpoints after excluding windows. Relative to the full CPU baseline, removing windows reduced mean absolute log₁₀ error by 0.00031 [−0.00023, +0.00084] within size and 0.00179 [+0.00108, +0.00253] across sizes for the combined fit. These descriptive 95% percentile intervals use 20,000 draws of entire trajectories within size, seed 433, with the predictions fixed. The same five seed labels recur across the three sizes. The comparisons condition on one data order and three configurations.

[Checkpoint losses](../results/tinystories-rescore/losses.csv) · [Predictions](../results/tinystories-rescore/predictions.csv) · [All scores](../results/tinystories-rescore/summary.csv) · [Paired uncertainty](../results/tinystories-rescore/paired_summary.csv) · [CPU run record](../results/tinystories-rescore/run.json)

## Reproduction

The first two commands use the cached arrays and 225 saved local CPU-readable checkpoints. The third is a separate replay of the regressions from archived CSVs alone. Use fresh destinations.

```powershell
uv run --offline --locked --no-sync python -m computetrace.overlap --output cache/replay-overlap
uv run --offline --locked --no-sync python -m computetrace.rescore --overlap cache/replay-overlap --output cache/replay-rescore
uv run --offline --locked --no-sync python -m computetrace.rescore --losses results/tinystories-rescore/losses.csv --output cache/replay-scored-csv
```

The overlap scan took 20.4 seconds. Rescoring and regression took 414.1 seconds with four PyTorch CPU threads. Replaying the fits from CSV took 0.83 seconds and reproduced all three prediction and summary tables byte for byte.

The thresholds were chosen during exploration. Short formulaic passages and shared story boundaries can yield exact matches. These checks do not measure semantic duplication, membership or memorization. Removing passages also changes the composition of the scoring text. A future study should fix disjoint text sources, vary training order and reserve an untouched validation set before training. The [paired-grid design](preregistration-paired-grid.md) keeps its original scoring stream and endpoint.
