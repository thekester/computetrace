# The five-pass result depends on the validation text

**Exploratory follow-up.** With five passes over a shorter training prefix, the combined token estimate rose 5.6% relative to one pass on the original validation sample. It fell 3.7% when we pooled four additional samples. All five seeds changed direction. Each model saw exactly the same number of training targets. The change in estimated exposure therefore reflects sensitivity to the evaluation text and the corresponding calibration.

![Changes in validation loss and combined estimates against one pass for each initialization](validation.png)

## Same checkpoints, different evaluation text

A positive loss difference means the repeated condition predicted the text less accurately than the single pass. Ratios above one mean the combined estimator assigned more training presentations to the repeated condition. The actual ratio is 1.000 throughout.

| Passes | Source fraction | External data fraction | Original loss Δ | Additional loss Δ | Original estimate ratio | Additional ratio | Additional ratio after filtering |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.500 | 0.984 | −0.0134 | +0.0624 | 1.006 | 0.930 | 0.905 |
| 5 | 0.200 | 0.904 | −0.0623 | +0.0246 | 1.056 | 0.963 | 0.940 |
| 10 | 0.100 | 0.781 | +0.0319 | +0.1741 | 0.962 | 0.814 | 0.776 |

The original CPU scores differed from the archived losses by at most 0.000255 nats per target across all 95 checkpoints. The five-pass ratio reproduced to three decimals. The four additional blocks contain 65,536 targets. Excluding windows affected by exact training overlap leaves 29,184 targets and a five-pass loss difference of +0.0443. Applying the same filter to the original sample leaves 7,040 targets and a difference of −0.0713. Filtering preserves the reversal.

### How much does one block matter?

| Validation block | First token offset | Five-pass loss Δ | Seeds with lower loss / 5 | Combined ratio |
|---|---:|---:|---:|---:|
| Original | 0 | −0.0623 | 5 | 1.056 |
| 1 | 16,439 | −0.0395 | 5 | 1.029 |
| 2 | 32,893 | +0.0300 | 0 | 0.958 |
| 3 | 49,467 | +0.1133 | 0 | 0.866 |
| 4 | 65,879 | −0.0053 | 4 | 0.996 |

The five-pass result is sensitive even within the new sample. Dropping each additional block in turn gives mean loss differences of +0.0460, +0.0228, −0.0050 and +0.0346, respectively. Omitting block 3 changes the sign. These values average the three retained block differences before rounding. With overlap filtering, the four corresponding means weighted by retained targets range from +0.0166 to +0.0600. At ten passes, loss increased for every seed in every unfiltered block.

## What the published equation contributes

In [Muennighoff et al., pp. 3–4](https://arxiv.org/pdf/2305.16264v5#page=3), a budget of D presentations over U source positions gives R = D/U − 1 repetitions. For k complete passes, the [effective data term in Eq. 5](https://arxiv.org/pdf/2305.16264v5#page=4), divided by D, is

```text
D′/D = (1 + s × (1 − exp(−(k − 1)/s))) / k
```

We use their [published s = 15.387756](https://arxiv.org/pdf/2305.16264v5#page=23) as a reference. It smooths the fall in distinct positions as passes increase. Their full loss model also includes an effective parameter term. We neither fit that model nor treat D′ as a measured token count. Their [training setup](https://arxiv.org/pdf/2305.16264v5#page=5) shuffles data between epochs and uses learning-rate decay. Our small decoders cycle over fixed prefixes at constant learning rate. Prefix length changes which stories are seen, how often they recur and which stories appear last.

## How to read the comparison

- **Models.** The [same 20 endpoints](../repetition-extension/REPORT.md) have 936,192 parameters each and saw 9,994,240 next-token targets. Subtract the single-pass value within each of five initializations. The three pilot seeds and two newer seeds have all been analyzed previously.
- **Validation.** Reconstruct the original 16,385 IDs from the [pinned shard](../controlled-history/corpus.json). Start each subsequent block at the next story separator beyond the preceding block. This prevents a single source story from straddling samples. Duplicate content may still recur. All blocks come from one synthetic corpus.
- **Overlap.** Search the actual four training streams including wrap boundaries, plus the longest consumed calibration prefix. Mark any exact contiguous match of at least 16 token IDs. Drop each 128-target context whose inputs or targets intersect a mark. Use identical masks across all models. This check can miss near-duplicates and can change the mix of text.
- **Estimation.** Verify checkpoint hashes and run CPU FP32 inference on 75 historical calibration checkpoints and 20 endpoints per block. Pool losses by retained target count before fitting. For each sample and mask, refit standardization and Ridge (α = 1) using the 75 historical checkpoints only. Compute the geometric mean of within-seed estimate ratios. The endpoint lies beyond the final calibration step. Scoring the original block again controls for the change in evaluation precision.
- **Scope.** This check was designed after observing the original five-pass estimate. The four additional blocks reuse the models and training data. They test sensitivity to the evaluation text. They provide no independent training replication or confirmatory test.

## Reproduce

[Per-checkpoint losses](losses.csv) · [Paired changes](pairs.csv) · [All blocks and masks](summary.csv) · [Replay metadata](run.json) · [Scoring code](../../src/computetrace/repetition_validation.py)

From the repository root, replay the fits and figure in a fresh directory. The CSV contains the results of local CPU inference. This replay needs neither model weights nor raw text.

```powershell
uv run --offline --locked --no-sync python -m computetrace.repetition_validation --losses results/repetition-validation/losses.csv --output cache/replay-validation
uv run --offline --locked --no-sync python scripts/plot_repetition_validation.py --root cache/replay-validation
```

To repeat inference, use the historical weights in `cache/controlled-main`, the tokenizer and data in `cache/controlled-data`, the [pilot and extension caches](../../docs/campaign-evidence.md#repetition-extension) and the original validation shard. The following command expects the shard in the current directory.

```powershell
$env:TOKENIZERS_PARALLELISM = 'false'
uv run --offline --locked --no-sync python -m computetrace.repetition_validation --validation-shard validation-00000-of-00001-869c898b519ad725.parquet --output cache/rescore-validation
```
