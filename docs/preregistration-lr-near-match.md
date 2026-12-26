# Preregistration of the learning-rate near-match replication

## Hypothesis and design

In the exploratory 1M screen, a model at learning rate `1.5e-4` and 122,880 target positions was close in six weight summaries to the `3e-4` control at 53,248 positions. This prospective run tests one pair at those two exposures for each of 12 fresh seed blocks. The hypothesis is that the fixed near-match criterion is met in more than 25% of seed–slice blocks under this controlled design. The threshold is a practical decision margin. It defines what counts as recurrence across blocks.

Use seeds `31001`–`31012`, in order, and disjoint contiguous snippets of the pinned TinyStories train token stream. For block index `i` starting at zero, begin at array index `1,000,000 + 147,456 × i` and read 122,881 tokens. These slices lie beyond the prefix used by the exploratory learning-rate screen. Within each block, share the slice, initialization, tokenizer and settings. The sole treatment is the constant learning rate. The reference checkpoint is at 13 optimizer steps and the low-rate checkpoint at 30 steps. The exposure ratio is 30/13. Use the existing 936,192-parameter decoder, AdamW (`weight_decay=0.01`), gradient clipping at 1.0, FP32 CPU execution, 32 sequences of 128 positions per step, Gaussian initialization standard deviation 0.02 and the fixed validation stream. The design has 24 trajectories and 12 paired units. Inference is scoped to these seeds and data slices drawn from one corpus and one model recipe.

## Primary metric, exclusions and decision

For each block, compute the maximum of the six absolute treatment-minus-control feature differences, divided featurewise by the fixed population standard deviations from the eight exploratory control checkpoints. The feature definitions and constants are part of the frozen code. The source `features.csv` and `ground_truth.csv` have SHA-256 digests `cb7aa9c94fe00d163478aadda0d21faf06580f80bc9f7ac1ee0300958b6a4398` and `3025e42fb2c44cd87141908c2d8ccf794379feff03243d0bd844627f5d5d1abc` from the archived exploratory screen. A block meets the band when its maximum is at most 0.5. This is a fixed descriptive distance criterion in six weight summaries. Validation NLL is secondary and outside the decision rule.

Include all 12 blocks. A missing run, data hash mismatch, failed or nonfinite computation, or count mismatch halts the run. Execution errors may be corrected at the original design and documented. No block replacement, exclusion, early stopping or sample extension is allowed. Report the observed proportion and a two-sided 95% Clopper–Pearson binomial interval on the 12 paired block indicators. A lower endpoint strictly above 0.25 meets the hypothesis and warrants `REPLICATED` within this design. An upper endpoint strictly below 0.25 warrants `CONTRADICTED`. All other results are `INCONCLUSIVE`. The exact interval describes block variability under an independent Bernoulli block approximation, with data slices from one corpus and a fixed training recipe.

## Public ordering and execution

Publish this document, the frozen code and its tests as a source-only commit on `research/lr-near-match-preregistration`. Record an observation of that commit at the GitHub branch tip before scheduling any runs. The next commit on the branch reports the decision, paired block outcomes, and execution receipt. Use the clean protocol commit and the locked CPU environment. The named source shards come from TinyStories revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. The runner checks the token stream and tokenizer hashes.

```powershell
$tiny = '<directory-with-pinned-parquet-shards>'
python -m computetrace.controlled_data --train "$tiny/train-00000-of-00004-2d5a1467fff1081b.parquet" --validation "$tiny/validation-00000-of-00001-869c898b519ad725.parquet" --output cache/controlled-data
python -m computetrace.lr_replication --data cache/controlled-data --receipt <publication-receipt.json>
```
