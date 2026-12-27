# Fixed presentations, four prefix lengths

**Exploratory results from 20 trajectories at nominal 1M scale.** Five matched initializations saw 9,994,240 next-token targets per trajectory. The shortest prefix supplied one tenth as many distinct source positions as the longest. Combined Ridge gave a ten-pass to one-pass geometric ratio of **0.962**. The highest mean estimate occurred at five passes, where the combined prediction increased for all five seeds.

**Validation follow-up.** The five-pass increase depends on the original evaluation text. On [four additional blocks pooled](../repetition-validation/REPORT.md), the combined estimate fell for all five seeds.

![Predicted exposures for individual initializations](endpoints.png)

[Vector figure](endpoints.pdf) · [Paired log differences](pairs.csv) · [All eight steps and seed groups](summary.csv) · [All predictions](predictions.csv)

## Estimates at step 2,440

Each estimate is the geometric mean in millions of presentations. The right column divides each combined estimate by the matched one-pass estimate before geometric averaging.

| Passes | Distinct target offsets | Loss | Weights | Combined | Combined ratio |
|---|---:|---:|---:|---:|---:|
| 1 | 9,994,240 | 8.00 M | 18.18 M | 11.06 M | 1.000 |
| 2 | 4,997,120 | 8.14 M | 17.48 M | 11.12 M | 1.006 |
| 5 | 1,998,848 | 8.67 M | 15.79 M | 11.68 M | 1.056 |
| 10 | 999,424 | 7.68 M | 16.88 M | 10.64 M | 0.962 |

| Combined ratio to one pass | Seed 64101 | 64102 | 64103 | 64104 | 64105 |
|---|---:|---:|---:|---:|---:|
| 2 passes | 0.983 | 1.032 | 1.002 | 0.994 | 1.021 |
| 5 passes | 1.055 | 1.066 | 1.054 | 1.052 | 1.054 |
| 10 passes | 1.015 | 1.019 | 0.900 | 0.951 | 0.930 |

The [six pilot runs](../../docs/repetition-results.md) already exposed the extreme arms for seeds 64101–64103. The 14 new runs added all intermediate conditions and both extremes for 64104–64105. The ten-pass combined ratio was 0.976 on the three pilot seeds and 0.940 on the two fresh seeds. Weights alone changed direction, from 1.083 on the pilot seeds to 0.737 on the fresh pair. No fit used the new observations for calibration.

As secondary descriptive checks, combined Ridge gave a 1.12× geometric error factor and 19/20 hits within ±30%. Loss alone had 1.23× and 20/20 hits. Weights alone had 1.71× and 4/20 hits. Each seed contributes four correlated endpoint observations. Near-equal estimates across arms do not imply accurate absolute estimates. The design holds presentation count fixed and varies both prefix content and repetition. It cannot establish invariance or identify a unique cause of the differences. The final step lies beyond the maximum 1M calibration step of 2,287.

## Checks and reproduction

[Design and limits](../../docs/repetition-extension.md) · [Frozen manifest](../../configs/repetition-extension.json) · [Extension metadata](../repetition-extension-data/launch.json) · [Measurements](../repetition-extension-data/features.csv) · [Training histories](../repetition-extension-data/ground_truth.csv) · [Analysis record](run.json)

The exported panel contains 160 checkpoints. The seven observable features agreed in 115/115 within-seed checkpoint comparisons through the first shared prefix of each pair. A separate NumPy normal-equation calculation checked all 480 log predictions with maximum absolute discrepancy 1.42 × 10⁻¹⁴. These are arithmetic and data checks on the same observations.

For training and export see the [campaign instructions](../../docs/campaign-evidence.md#repetition-extension). For CSV-only replay, use a fresh destination from the ComputeTrace root.

```powershell
uv run --offline --locked --no-sync python -m computetrace.repetition_extension_analysis --data results/repetition-extension-data --output cache/replay-four-conditions
uv run --offline --locked --no-sync python scripts/check_repetition_extension.py --scores cache/replay-four-conditions
uv run --offline --locked --no-sync python scripts/plot_repetition_extension.py --root cache/replay-four-conditions
```
