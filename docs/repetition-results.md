# Does repeating a short prefix change estimated exposure?

**Exploratory pilot with six newly trained 1M decoders.** All runs processed 9,994,240 targets. The ten-pass arm reused the first 999,424 source positions. At the endpoint, the combined Ridge estimate was 2.4% lower in geometric mean for ten passes. The three paired estimates moved in different directions.

![Ratios by training exposure for three pairs of seeds](../results/repetition-pilot/repetition.png)

[Vector figure](../results/repetition-pilot/repetition.pdf) · [Individual predictions](../results/repetition-pilot/predictions.csv) · [Within-seed differences](../results/repetition-pilot/pairs.csv) · [Means by step](../results/repetition-pilot/summary.csv)

## Endpoint at step 2,440

Estimates are geometric means across three initializations in millions of token presentations. Differences are log₁₀ estimates for ten passes minus one pass. Under exact tracking of presentations the expected contrast is 0. Under exact tracking of distinct source offsets it is −1.

| Ridge inputs | One pass | Ten passes | Seed 64101 | Seed 64102 | Seed 64103 | Mean difference | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Loss | 8.02M | 7.67M | −0.0187 | −0.0185 | −0.0213 | −0.0195 | 0.956 |
| Weights | 15.21M | 16.47M | +0.0486 | +0.1837 | −0.1285 | +0.0346 | 1.083 |
| Loss + weights | 10.50M | 10.25M | +0.0064 | +0.0082 | −0.0459 | −0.0104 | 0.976 |

Predictions agreed across arms at all three shared-prefix checkpoints. The combined ratio fell to 0.852 at step 732 before reaching 0.976 at the endpoint. The loss-only estimate fell in every pair at the endpoint. The weights-only estimator overestimated the budget in both arms on average. A near-one contrast can therefore coexist with poor absolute calibration.

These results describe one prefix, three initialization pairs, one model size and one repetition schedule. The training streams differ in content diversity and sequence boundaries as well as repetition. Distinct positions can encode duplicate text. The archived training stream and validation set have [known short overlaps](validation-overlap.md). The last 1M calibration snapshot is at step 2,287, so the endpoint also requires modest extrapolation. These observations cannot establish invariance to data repetition or identify which quantity an arbitrary checkpoint encodes.

## What was fixed before collection?

The [protocol](repetition-protocol.md) and [manifest](../configs/repetition.json) fixed the two extremes, training recipe, seeds, checkpoints, common 75-observation calibration and endpoint before starting the pilot. Manifest SHA-256 was `86c722c9c2a3c0cc3a756e7762bf9cfe481d33b5166c9d0f198ab781d4480ed2`. This was a local freeze. The [launch record](../results/repetition-data/launch.json) and run timestamps are local provenance only. No public preregistration or confirmatory inference is claimed. The 2× and 5× arms and additional initializations remain future work.

The [subsequent extension](repetition-extension.md) adds the two intermediate arms and two new seeds in a separate collection. The original trainer uses the same baseline hyperparameters for both streams. In the exported metadata, `arm=baseline` denotes that common recipe. The trajectory name, token stream hash and manifest identify the repetition condition. All 48 weight files were checked against their recorded digests during export. The CSVs retain exact checkpoint identities, timestamps and measurements. Weights and optimizer states stay in the local cache.

[Features](../results/repetition-data/features.csv) · [Ground truth](../results/repetition-data/ground_truth.csv) · [Runtime and hardware](../results/repetition-data/run_summary.csv) · [Analysis record](../results/repetition-pilot/run.json)

## Replay from the recorded CSVs

Use fresh output directories from the repository root. This path requires no GPU or corpus downloads.

```powershell
uv run --offline --locked --no-sync python -m computetrace.repetition_analysis --data results/repetition-data --output cache/replay-repeat-scores
uv run --offline --locked --no-sync python scripts/plot_repetition.py --root cache/replay-repeat-scores
uv run --offline --locked --no-sync pytest -q
```

## Recreate training and feature export

Prepare the pinned streams with the [controlled-history instructions](controlled-history.md#reproduction). The commands assume the resulting directory is `cache/repro-controlled-data`. The two interpreters serve different purposes. Training used local Python 3.12 with CUDA PyTorch 2.4.0, NumPy, PyArrow and tokenizers. Export and analysis used the locked CPU environment. Replace the CUDA path on another host. GPU arithmetic and software versions may change measurements and hashes.

```powershell
$env:PYTHONPATH = Join-Path $PWD.Path 'src'
$cudaPython = 'D:/slm-tavenel/.venv-exp0012/Scripts/python.exe'
& $cudaPython -m computetrace.repetition --data cache/repro-controlled-data --output cache/repro-repeat
if ($LASTEXITCODE -ne 0) { throw 'Repetition training failed' }
uv run --offline --locked --no-sync python -m computetrace.repetition_analysis --export-from cache/repro-repeat --data cache/repro-repeat-data --output cache/repro-repeat-scores
uv run --offline --locked --no-sync python scripts/plot_repetition.py --root cache/repro-repeat-scores
```

The training command verifies the manifest, original trainer and source streams before running. Add `--check-only` with a separate output directory to prepare and hash streams without training. For an interrupted pilot, use `--resume` with the original directories and environment. The [reserved paired-grid design](preregistration-paired-grid.md) uses other seeds and is outside this pilot.
