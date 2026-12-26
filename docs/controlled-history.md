# Controlled training history

This experiment tests token estimation across new training trajectories and irregular checkpoint durations using models trained locally with known histories. It uses a causal decoder with tied embeddings, learned positional embeddings, LayerNorm and GELU. The nominal 1M, 5M and 10M models have 936,192, 5,020,160 and 10,209,920 parameters. Each configuration has five initialization seeds. All trajectories train on the same contiguous token prefix, in the same order, with AdamW, constant learning rate `3e-4`, weight decay `0.01` and gradient norm clipping at 1.0.

Every optimizer step processes 32 sequences of 128 positions, for 4,096 next-token targets. A run trains for 2,441 steps, 9,998,336 target positions. Its 15 checkpoint positions are drawn in advance from log-spaced intervals, with sampling weighted by the log span of each integer step and distinct positions across seeds at the same size. The last saved position varies across runs, and final token totals include the training after the last stored snapshot. The 225 checkpoints are repeated observations across 15 trajectories. All sizes use the same five seed values and share the data prefix. [Frozen plan](../configs/controlled-history.json)

The source is the first training shard and one validation shard of TinyStories at `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, available under CDLA Sharing 1.0. A 1,024-token byte-level BPE tokenizer is fitted on the first 24 parquet batches of the training shard. Training and validation use separate token streams. The preparation command captures file and token-stream SHA-256 values. [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories), [TinyStories paper](https://arxiv.org/abs/2305.07759)

## Throughput and artifacts

The first 1M benchmark processed 131,072 tokens in 13.27 seconds of timed CPU wall clock, or 11,073 tokens per measured optimizer-compute second, on four PyTorch CPU threads of an Intel Core i7-12650H. The same 1M pilot on an RTX 4060 Laptop GPU processed about 71,374 tokens per compute second. The 5M and 10M GPU pilots reached 111,498 and 108,945 tokens per compute second. The main cohort used the local GPU, BF16 autocast and FP32 weights. The confounder screen used CPU FP32. Work used a 64 GB-class host and zero paid compute or commercial APIs. [Benchmark measurements](../results/controlled-history/benchmarks.csv)

`features.csv` contains an opaque join key, validation NLL and weight summaries. The validation score comes from the same 16,384 fixed target positions for each checkpoint. The separate `ground_truth.csv` contains trajectory and seed, architecture and parameter count, initialization scale, tokenizer, corpus hashes, optimizer settings, step and token counts, revision, weight SHA-256, dtype, pre-update minibatch training loss, estimated `6ND` and measured time. The validation loss is recorded in the source manifests and published as the observable `validation_nll`. The evaluator joins internally on the opaque ID and reads only the nominated feature columns. Initial standard deviations serve as the reference for diagnostic RMS ratios in the matrix tables. Model snapshots and optimizer states are kept in the local cache. The shareable artifact is the tabular data, including the hashes needed to verify snapshot identity. [Corpus provenance](../results/controlled-history/corpus.json), [features](../results/controlled-history/features.csv), [ground truth](../results/controlled-history/ground_truth.csv), [run timings](../results/controlled-history/run_summary.csv)

The TinyStories seed-only and double holdouts use the same calibration checkpoints by design, since no same-size seed shares a test duration. The comparison with standard Pythia is descriptive because the models, corpus, tokenizer, budget and loss metric also change. The TinyStories size holdout changes width and depth together. The [prospective paired grid experiment](preregistration-paired-grid.md) will save both a shared and a disjoint schedule for the same trajectories, then compare calibration with and without each tested duration under exactly the same model and data regime.

## Held-out estimates

The [validation overlap analysis](validation-overlap.md) reuses the saved models and compares CPU validation scores under three fixed masks. The table below retains the original measurements.

The main cohort completed all 15 trajectories, with 225 measured checkpoints and 149,975,040 total target positions. Its measured training wall time summed to 1,671.31 seconds (27 minutes 51 seconds), including 1,580.22 seconds of optimizer compute. CPU feature export took 53.06 seconds and the CSV evaluation and figures took 5.11 seconds. The GPU cohort and the CPU screen ran concurrently. [Export timing](../results/controlled-history/export.json), [grid timing](../results/controlled-history/grid/run.json)

| Features | Held-out seed and duration | Error factor | Held-out size | Error factor |
|---|---:|---:|---:|---:|
| Calibration median | 31/225 | 2.82× | 29/225 | 2.82× |
| Loss | 225/225 | 1.11× | 41/225 | 1.62× |
| Weights | 94/225 | 1.49× | 76/225 | 1.72× |
| Loss + weights | 225/225 | 1.06× | 119/225 | 1.33× |

Counts tally predictions within ±30%. Error factors are checkpoint-weighted `10 ** MAE(log10(tokens))`. Same-size calibration uses 60 checkpoints from four other seeds. Held-out-size calibration uses all 150 checkpoints from the other two sizes. For the loss-only and combined panels, all 219 interpolation and all six extrapolation predictions were within ±30% in the same-size holdout. Only six observations probe the boundaries. The full range of seed and size predictions is available with trajectory-macro metrics and fold membership. [Detailed metrics](../results/controlled-history/grid/summary.csv), [predictions](../results/controlled-history/grid/predictions.csv), [fold membership](../results/controlled-history/grid/split_membership.csv)

In this regime, held-out-duration estimates were substantially better with validation loss than with weights alone. The ordering differs from the standard Pythia double holdout. Across size configurations, combining loss and weights improved the error factor while 106 of 225 predictions still fell outside ±30%. Generalization to a second corpus or a different optimization setup remains open.

![Accuracy and geometric error on TinyStories](../results/controlled-history/grid/checkpoint_grid.png)

## Confounder screen

Seven 1M runs use the same seed, data order and eight matched checkpoints, with 524,288 target positions in each run. Each treatment changes just one variable. Learning rates are `1.5e-4`, `3e-4` and `6e-4`. Weight decays are `0`, `0.01` and `0.1`. Gaussian initialization standard deviations are `0.01`, `0.02` and `0.04`. All other settings are held fixed.

The comparison screens every treatment–control pair with at least a factor of two in cumulative tokens. Each difference is standardized by the population standard deviation of that feature across the eight control checkpoints, floored at `1e-12`. A pair passes the preselected band when all six original weight statistics differ by at most 0.5 control standard deviations. This measures descriptive proximity under a specified feature representation and scale. The points share a seed and trajectory histories. Estimating an equivalence margin from replicate noise requires independent runs. Optimizer settings, quantization, a second corpus, repeated data and post-training adaptation are open confirmation experiments. [Screen pair data](../results/controlled-screen/collision_screen.csv)

One of 240 eligible pairs passed the band. With learning rate `1.5e-4` the checkpoint at 122,880 tokens was within 0.352 control standard deviations in all six weight statistics of the `3e-4` control at 53,248 tokens. The exposure ratio was 2.31×. The validation NLLs were 6.336 and 6.421 nats per target respectively, outside the weight-only criterion. No decay or initialization treatment passed the same band. Replicating both learning rates over fresh seeds and estimating same-duration variance would test whether the observed proximity is robust to seed variation. [Screen features](../results/controlled-screen/features.csv), [screen ground truth](../results/controlled-screen/ground_truth.csv)

The seven screen runs yielded 56 checkpoints and 3,670,016 positions in 1,157.87 measured wall seconds summed across trajectories. The CPU exporter took 14.62 seconds. [Screen run timings](../results/controlled-screen/run_summary.csv), [screen export metadata](../results/controlled-screen/export.json)

## Reproduction

Use the named local TinyStories Parquet files. These commands read local inputs. The CUDA interpreter was Python 3.12.3 with PyTorch 2.4.0, installed locally before this experiment. For CPU re-execution use the locked environment (Python 3.11.9 and CPU PyTorch 2.9.1 for the recorded runs) and a separate output directory. Changing precision, device or software can change checkpoint hashes and metrics.

```powershell
$tiny = 'D:/slm-tavenel/data/raw/tinystories-f54c09fd/data'
uv run --offline --locked --no-sync python -m computetrace.controlled_data --train "$tiny/train-00000-of-00004-2d5a1467fff1081b.parquet" --validation "$tiny/validation-00000-of-00001-869c898b519ad725.parquet" --output cache/repro-controlled-data
uv run --offline --locked --no-sync python -m computetrace.controlled --write-plan --plan cache/repro-plan.json
uv run --offline --locked --no-sync python -m computetrace.controlled --data cache/repro-controlled-data --plan cache/repro-plan.json --arm benchmarks --run benchmark-1m --device cpu --threads 4 --output cache/repro-controlled-benchmark-cpu

$env:PYTHONPATH = Join-Path $PWD.Path 'src'
$cudaPython = 'D:/slm-tavenel/.venv-exp0012/Scripts/python.exe'
& $cudaPython -m computetrace.controlled --data cache/repro-controlled-data --plan cache/repro-plan.json --arm benchmarks --device cuda --output cache/repro-controlled-benchmark-cuda
& $cudaPython -m computetrace.controlled --data cache/repro-controlled-data --plan cache/repro-plan.json --arm full --device cuda --output cache/repro-controlled-main
uv run --offline --locked --no-sync python -m computetrace.controlled --data cache/repro-controlled-data --plan cache/repro-plan.json --arm screen --threads 4 --device cpu --output cache/repro-controlled-screen

uv run --offline --locked --no-sync python -m computetrace.controlled_export --data cache/repro-controlled-data --runs cache/repro-controlled-main --output cache/repro-controlled-history-export --expected-runs 15 --benchmarks cache/repro-controlled-benchmark-cpu --benchmarks cache/repro-controlled-benchmark-cuda
uv run --offline --locked --no-sync python -m computetrace.controlled_export --data cache/repro-controlled-data --runs cache/repro-controlled-screen --output cache/repro-controlled-screen-export --expected-runs 7
uv run --offline --locked --no-sync python -m computetrace.grid --controlled-features cache/repro-controlled-history-export/features.csv --controlled-truth cache/repro-controlled-history-export/ground_truth.csv --output cache/repro-controlled-history-export-grid-reproduction
```

A local second corpus preparation produced the same manifest and token-stream hashes in 21.9 seconds. Run the same preparation command with a separate output directory to verify the bytes.

```powershell
uv run --offline --locked --no-sync python -m computetrace.controlled_data --train "$tiny/train-00000-of-00004-2d5a1467fff1081b.parquet" --validation "$tiny/validation-00000-of-00001-869c898b519ad725.parquet" --output cache/repro-controlled-data-reproduction
Get-FileHash cache/repro-controlled-data/corpus.json,cache/repro-controlled-data-reproduction/corpus.json -Algorithm SHA256
```
