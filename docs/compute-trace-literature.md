# What eight papers contribute to ComputeTrace

ComputeTrace estimates cumulative next-token training exposure from a stored checkpoint. These papers inform the reference labels, predictors and generalization tests. The proposed comparisons are hypotheses for future experiments. Existing evidence and its scope are recorded in the [claim register](../CLAIMS.md).

## 1. Pythia defines the reference clock · high priority

Biderman et al. trained the original 70M–12B suite on standard and deduplicated Pile variants. Within each variant, sizes share data order and the batch contains 1,024 sequences of 2,048 tokens. The revised suite provides 154 checkpoint positions, including initialization, early powers of two and steps spaced by 1,000. Appendix B distinguishes the revised suite from the original release, which used a different batch for several sizes. The 14M and 31M models and the standard multiple-seed runs are later additions. Use the individual release cards to establish their provenance and training counters. [Pythia v2, §§2.2–2.4 and Appendix B](https://arxiv.org/pdf/2304.01373v2#page=4), [official release notes and seed catalog](https://github.com/EleutherAI/pythia#multiple-random-seeds), [14M deduplicated card](https://huggingface.co/EleutherAI/pythia-14m-deduped#training-procedure), [31M deduplicated card](https://huggingface.co/EleutherAI/pythia-31m-deduped#training-procedure)

For the Pythia revisions pinned in ComputeTrace, count `2,097,152 × step` token presentations. For example, `step30000` gives 62,914,560,000 positions and `step143000` gives 299,892,736,000. The deduplicated dataset has about 207 billion tokens, so presentations can include repeated source data. The local manifest audit checked the multiplier on the 44 pilot rows, 17 transition rows, 18 paired-corpus rows and 54 standard-seed rows. Some rows refer to the same underlying checkpoint across manifests. The seed audit's 54 observations come from nine training trajectories and a shared six-duration grid. Grouping by trajectory and withholding the tested duration answer two distinct questions. For future releases, retain the actual optimizer step, public checkpoint alias and token count as separate metadata fields. [Pilot manifest](../configs/checkpoints.csv), [transition manifest](../configs/pythia-31m-transition.csv), [corpus manifest](../configs/pythia-standard-corpus.csv), [standard seed manifest](../configs/pythia-standard-seeds.csv), [grid audit](checkpoint-grid.md)

```powershell
$manifests = @('configs/checkpoints.csv', 'configs/pythia-31m-transition.csv', 'configs/pythia-standard-corpus.csv', 'configs/pythia-standard-seeds.csv')
foreach ($manifest in $manifests) {
    $rows = @(Import-Csv $manifest | Where-Object { $_.family -like 'pythia*' })
    $mismatches = @($rows | Where-Object { [long]$_.train_tokens -ne (2097152L * [long]$_.step) })
    if ($mismatches.Count) { throw "Token count mismatch in $manifest" }
    "$manifest $($rows.Count) verified rows"
}
```

## 2. Chinchilla separates intended allocation from observed exposure · high priority

Hoffmann et al. study how to allocate a fixed training-compute budget between model size and the number of tokens seen. Their three methods give size exponents of 0.46–0.50 and token exponents of 0.50–0.54. The fitted loss model in §3.3 has the form `E + A/N^α + B/D^β`. Applying those relationships to a checkpoint would require assuming the training recipe and loss regime match the fitted experiments, and that the run was near the optimal allocation. In ComputeTrace the reference exposure comes from the training record, which permits nonoptimal and interrupted runs. [Chinchilla v1, §3 and Table 2](https://arxiv.org/pdf/2203.15556v1#page=6)

The paper compares a component-wise FLOP count with `6ND` in Appendix F. The ratio is 0.99–1.10 for the six evaluated configurations from 73M to 6.8B parameters. The approximation may behave differently for ComputeTrace's smaller models. The pilot uses `6 × N_total × D` as a declared proxy. For future comparisons, report this convention alongside a component count with attention and vocabulary projection and alongside `6 × N_nonembedding × D` when the count is available. A tied embedding matrix is one set of parameters, while the output projection still executes. For a grown model, an exposure-weighted compute proxy requires segment budgets and counts, `Σ 6 × N_i × D_i`. When the same fixed `N` is used on both sides, a relative error in `6ND` is exactly the relative error in `D`. [Chinchilla v1, Appendix F and Table A4](https://arxiv.org/pdf/2203.15556v1#page=28), [ComputeTrace conventions](limitations.md), [compute sensitivity analysis](transfer-diagnostics.md)

## 3. Kaplan gives a loss-based comparator and an inversion warning · high priority

Kaplan et al. report empirical power laws for language-model cross-entropy against model size, dataset size and compute. They define `N` without vocabulary or positional embeddings, and write their non-embedding compute estimate as `6NBS`, with batch exposure `B` and optimizer steps `S`. Their dataset-size `D` and total presented exposure `B × S` are distinct when training revisits the data. Their reported compute-optimal exponents for model size and data allocation, about 0.73 and 0.27, describe the regime and optimization assumptions studied there. Chinchilla gives different estimates with its own training and analysis design. [Kaplan v1, §§1.2, 2.1 and 6](https://arxiv.org/pdf/2001.08361v1#page=6), [Chinchilla v1, Table 2](https://arxiv.org/pdf/2203.15556v1#page=8)

A useful controlled baseline is a monotone loss curve fitted on calibration trajectories with the same vocabulary and evaluation stream. For the Chinchilla-shaped example above, a candidate inverse is `D = (B / (L − E − A/N^α))^(1/β)`. It requires a positive gap above the fitted floor and becomes sensitive to loss errors as that gap shrinks. Keep this as a separate size-aware baseline, record invalid inversions and report its coverage. Compare measured losses on their declared evaluation stream. TinyStories validation loss in nats per target and the public pilot's WikiText bits per byte refer to different text and measurement conventions. [Controlled-history evaluation](controlled-history.md#held-out-estimates), [Selective-prediction protocol](distribution-shift.md#selective-prediction)

The Pythia counts illustrate how much the chosen convention can matter. These are ratios of parameter budgets for the same checkpoints. A comparison of actual FLOPs requires a component count.

| Pythia model | ComputeTrace total parameters | Pythia parameters outside embedding and unembedding | Total / non-embedding |
| --- | ---: | ---: | ---: |
| 14M | 14,067,712 | 1,189,888 | 11.82× |
| 31M | 30,494,720 | 4,739,072 | 6.43× |
| 70M | 70,426,624 | 18,915,328 | 3.72× |
| 160M | 162,322,944 | 85,056,000 | 1.91× |

[ComputeTrace feature table](../results/features.csv), [Pythia model configuration](https://huggingface.co/EleutherAI/pythia-14m-deduped#pythia-14m-deduped)

## 4. Predicting accuracy from weights motivates a small, layer-aware baseline · high priority

Unterthiner et al. study prediction of CNN test accuracy. Their features include seven summaries (mean, variance and five quantiles), computed separately for kernels and biases by layer. These summaries performed strongly on their CNN collections. Their transfer comparisons report ranking, including Kendall's τ. This is evidence that certain stored weights encode information useful for predicting performance in those model populations. It leaves absolute token exposure in language models an open target. [Predicting Neural Network Accuracy from Weights v4, §§4.2–4.5 and Tables 2–4](https://arxiv.org/pdf/2002.11448v4#page=5)

Use the existing weights-only fit as the reference when evaluating a compact extension. Define a fixed aggregation over comparable roles, such as attention QKV, attention output, MLP expansion and MLP contraction. Compare the added percentiles to the same Ridge fit before increasing model capacity. Keep loss-only, combined and calibration median in view. Evaluate absolute error and coverage even when duration ranks well. A role-wise summary needs a declared mapping for fused versus separate matrices and distinct treatment for biases and normalization vectors. [Current matrix summaries and fixed panels](checkpoint-grid.md#matrix-statistics)

## 5. Neural Functional Transformers give a symmetry test · medium priority

Zhou et al. construct attention operations on weight tensors that respect simultaneous hidden-neuron permutations. Equivariant operations permute intermediate representations consistently, and invariant pooling produces an unchanged prediction. The paper evaluates tasks such as representing or editing implicit neural networks and predicting CNN generalization. Its CNN benchmark reports rank correlation, with performance depending on the competing architecture. A weight encoder for language models would have to account for the parameter groups and allowed symmetries of the target Transformer. [Neural Functional Transformers v1, §§3.1–3.3 and §5.3](https://arxiv.org/pdf/2305.13546v1#page=3)

For a cheap invariance audit, permute the intermediate MLP units by applying the same permutation to expansion rows and contraction columns, with the corresponding bias permutation if present. Elementwise activation preserves the represented function under this consistent transformation. Verify the logits numerically, then compare the features before and after the permutation. Distribution summaries within each tensor should stay stable. Adjacent-layer coordinate cosines can change under independent permutations, so their interpretation depends on coordinate alignment. Evaluate a learned weight encoder later, with trajectory and architecture holdouts and the same summary-statistic baseline. [Spectral and coordinate diagnostics](checkpoint-grid.md#matrix-statistics)

## 6. Model Zoos make the training run the unit of dataset design · high priority

Schürholt et al. release 50,360 models with recorded checkpoints and generating factors. Their zoo designs separate grids of training hyperparameters from variation in seeds, including both fixed-seed and varying-seed grids. The dataset keeps every checkpoint of a training run within a single split. This matches the shared-history unit needed for ComputeTrace. [Model Zoos v1, §§3.1–3.3 and Table 1](https://arxiv.org/pdf/2209.14764v1#page=4)

Extend the local data model around a trajectory manifest and a checkpoint table, joined to observable features through opaque IDs. Retain the initialization, architecture configuration, tokenizer, corpus/stream hash, data-order seed, optimizer and schedule, parent run if present, actual consumed positions, dtype and weight hash. Separate variable hyperparameters from other random sources. For the next small factorial design, pair matched data slices across two optimization settings, then add independent seed–slice blocks. For transfer across optimization settings, hold out whole settings as well as trajectory groups. Report both counts, and resample trajectories or paired blocks rather than snapshots. [Controlled artifacts](controlled-history.md#throughput-and-artifacts), [Trajectory uncertainty](statistical-rigor.md)

## 7. TinyStories supplies an economical controlled testbed · high priority

Eldan and Li generated short English stories with restricted vocabulary using GPT-3.5 and GPT-4. Their construction enables experiments with very small language models. Their GPT-Neo setup uses context length 512 and a reduced vocabulary. ComputeTrace trains a separate causal decoder with context length 128 and its own 1,024-token byte-level BPE. It uses pinned local shards and 15 irregular checkpoint positions per run. Its exposure is counted in its own tokenizer's target positions. The published TinyStories models and local runs therefore have different recipes and units of text coverage per token. [TinyStories v2, pp. 2 and 4, §2](https://arxiv.org/pdf/2305.07759v2#page=4), [ComputeTrace recipe and commands](controlled-history.md)

The local cohort is a controlled test of duration, seed and size under one synthetic corpus. The most direct confirmation of the Pythia grid effect would save both a shared schedule and a disjoint schedule on the same fresh training trajectories, then compare folds while matching calibration size and test checkpoints. Variation across data order should be tested separately using disjoint seed–slice blocks. Transfer to natural-text corpora needs a separate evaluation. [Grid audit](checkpoint-grid.md), [Existing preregistered seed–slice evaluation](https://github.com/thekester/computetrace/blob/69eabc34a63c8e8a8ebb5f135c6c5c17406cb00f/results/lr-replication/REPORT.md)

## 8. Tensor Programs V distinguishes scale normalization from parameterization · medium priority

Yang et al. show that width-dependent parameterization can change update scales and the transfer of hyperparameters. Table 3 distinguishes input, hidden and output weights, and specifies optimizer-specific learning-rate rules. Their Transformer formulation also changes attention-logit scaling. Multiplying checkpoint RMS by `√fan_in` compensates for an initialization variance proportional to `1/fan_in` in a matched tensor class. It measures a different quantity when the initialization standard deviation stays fixed across widths, as it does for the local decoder's linear matrices. [Tensor Programs V v2, Table 3, Definition 4.1 and Appendix B.1](https://arxiv.org/pdf/2203.03466v2#page=5), [Controlled trainer](../src/computetrace/controlled.py)

Compare raw RMS, the fan-in normalization, and `RMS(t) / RMS(0)` for each aligned matrix type. The third comparison requires the exact initial snapshot, or an explicitly marked theoretical initialization scale, so report it as a reference-aware setting. Isolate width at fixed depth, optimizer and data order before using the results to motivate a parameterization change. The pilot's fan-in normalization lowered the early-transfer error factor from 583.42× to 7.55×, while the median achieved 2.55× and the standardized RMS shift increased. The current result supports a follow-up on how matrix roles and initialization relate to transfer error. [Pilot shift and matched-size results](checkpoint-grid.md#matrix-statistics)

## Progress after the review

The [representation audit](literature-audit.md) implements the paired MLP permutation check and adds a fourth compute convention. The [paired-grid protocol](preregistration-paired-grid.md) was [published before training the reserved cohort](https://github.com/thekester/computetrace/commit/d1ce65af803c7c2e294cdba9f99ef05022ecf44c). Its original predictors and primary endpoint remain unchanged.

## Order of the follow-up work

1. Establish the exposure definition and parameter conventions per checkpoint before analyzing performance. Keep the published `6ND` proxy versioned alongside later component counts.
2. Preregister a paired regular-versus-irregular grid evaluation and the trajectory-level uncertainty method. Match the calibration sample size and source trajectories, and use each fold for loss-only, weights-only and combined estimators.
3. Use a width sweep at fixed depth and aligned matrix types to distinguish initialization scale from training drift. Run the exact-permutation audit before training a learned weight-space encoder.
