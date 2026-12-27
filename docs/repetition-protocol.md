# Prospective TinyStories repetition pilot

Exploratory design, frozen locally before collection. No confirmatory decision or public registration is claimed. [Machine-readable manifest](../configs/repetition.json). Keep this protocol separate from the paired-grid experiment.

## Question and design

At fixed presentation count, does repeating a shorter prefix change the estimated exposure? A pure presentation counter should give similar estimates for both streams. A counter tracking only distinct source positions should predict a tenfold difference at the endpoint.

Use the 1M controlled decoder (936,192 parameters), AdamW, constant learning rate 0.0003, weight decay 0.01, gradient clipping 1, initialization SD 0.02 and the historical tokenizer and validation prefix. Run six CUDA trajectories with BF16 autocast and FP32 weights, four CPU threads. Pair initializations 64101–64103 across one and ten passes. Alternate execution order by seed. The unit is a paired initialization, conditional on one corpus prefix. This small feasibility study targets the two extremes of the proposed sweep.

Each run has 2,440 steps of 32 sequences × 128 targets, or 9,994,240 presentations. This is the largest multiple of ten complete steps below 10 million targets. After one initial context token, concatenate either one copy of the first 9,994,240 targets or ten copies of the first 999,424 targets. Preserve order and use the original trainer without optimizer resets. The first context token of subsequent passes comes from the previous pass. Count distinct target offsets in the source, irrespective of repeated text or token identity. Log the actual stream digests. Save steps 61, 122, 244, 488, 732, 1220, 1708 and 2440. The first three snapshots check the shared prefix.

## Estimation and reporting

Fit StandardScaler and Ridge (alpha 1, log10 presentation target) on all 75 archived 1M checkpoints from controlled-history. Lock this calibration across all new runs. Apply the loss, original six weight statistics and combined panels to every saved snapshot. Use the same 16,384 validation positions and feature exporter as the historical panel. Report individual predictions, signed errors against both counts, and paired differences of log10 predictions (ten passes minus one). At step 2440 the two reference contrasts are 0 and −1. Report each seed and the arithmetic mean across seeds for each panel. Use earlier steps as descriptive trajectories. Retain all seeds. Halt for missing or duplicate records, mismatched inputs, schedule, identity or nonfinite measurements. Resume interrupted runs only with the same plan and environment. Document deviations.

A change may reflect repetition, less varied content, prefix selection, wrap boundaries or a different validation curve. Shared initialization does not guarantee bitwise deterministic GPU arithmetic. Three pairs on one prefix cannot establish generalization. The fixed calibration may itself misestimate the endpoint. There is no model selection, decision threshold or hypothesis test.
