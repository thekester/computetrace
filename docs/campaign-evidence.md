# Do sampling noise and extreme runs explain the extrapolation gap?

**Exploratory follow-up.** The gap persists after replacing the three sampled moments with all-entry statistics. With calibration through step 1,000, the weights-only estimator misses the ±30% band on 42 of 47 later checkpoints. The corresponding loss estimator misses seven. This comparison uses the [same 15 archived trajectories](controlled-history.md) throughout. It contains no observations from the prospective paired-grid campaign.

## Refit with all entries

Join the [relabeling audit](literature-audit.md) to the historical table by opaque checkpoint ID. Require a one-to-one join and check all six original statistics to absolute tolerance 10⁻¹². Use the original unpermuted weights in both conditions. Replace the sampled near-zero fraction, skew and kurtosis with the corresponding all-entry measurements on each block matrix. Keep the three RMS summaries, folds, validation losses and Ridge settings fixed. Refit the scaler and regressor on each calibration fold.

| Input panel | Early hits / 47 | Early factor | Middle-half factor | Runs above 2× / 15 | Matched late hits / 47 |
|---|---:|---:|---:|---:|---:|
| Loss | 40 | 1.28× | 1.26× | 0 | 47 |
| Weights, sampled | 3 | 5.38× | 5.77× | 13 | 43 |
| Weights, all entries | 5 | 5.00× | 4.40× | 13 | 43 |
| Loss + weights, sampled | 30 | 1.27× | 1.27× | 0 | 47 |
| Loss + weights, all entries | 36 | 1.22× | 1.19× | 0 | 47 |

The early factor exponentiates checkpoint-mean absolute log₁₀ error. For the middle-half factor, first average absolute log₁₀ error within each trajectory. Sort the 15 means, remove exactly 25% of the mass from each tail using fractional weights at the boundaries, then exponentiate the retained mean. The threshold column uses all 15 trajectory means before trimming. At a 20% origin, **all 15** weights-only trajectory factors exceed 10× under either representation. This rules out a single outlying run as the explanation on this panel. It leaves the cause of the extrapolation failure unresolved.

Adding all-entry weights to loss improves the early geometric factor and lowers tolerance accuracy relative to loss alone. At a 20% origin the combined factor worsens from 5.80× to 5.98× when switching from sampled to all-entry moments. The same change improves the 40% origin from 1.29× to 1.22×. Choosing a representation after inspecting these outcomes would require fresh evaluation.

[Individual estimates](../results/temporal-representation/predictions.csv) · [Thresholds and robust summaries](../results/temporal-representation/summary.csv) · [Temporal design](temporal-generalization.md)

```powershell
uv run --offline --locked --no-sync python -m computetrace.temporal_representation --output cache/replay-temporal-representation
```

## How the papers inform the campaigns

The [source inventory](research-sources.csv) records the 22 supplied PDF revisions, page counts and SHA-256 values. Page links use the PDF page index. All numerical results above come from ComputeTrace.

| Source | Consequence for the design |
|---|---|
| [Unterthiner et al., Predicting Neural Network Accuracy from Weights, p. 5](https://arxiv.org/pdf/2002.11448v4#page=5) | Use per-matrix summaries as a feasible representation. Their accuracy-prediction task does not validate our token estimates. |
| [Zhou et al., Neural Functional Transformers, Fig. 1](https://arxiv.org/pdf/2305.13546v1#page=3) | Hidden-unit relabeling couples adjacent matrices. Check prediction stability separately from accuracy after refitting. |
| [Schürholt et al., Model Zoos, p. 5](https://arxiv.org/pdf/2209.14764v1#page=5) | Hold out whole trajectories. Repeated checkpoints share history even when all durations differ. |
| [Yang et al., Tensor Programs V, Table 3](https://arxiv.org/pdf/2203.03466v2#page=5) | Report model-size effects separately. Post-hoc RMS normalization cannot establish how a different parameterization would train. |
| [Kaplan et al., Scaling Laws, p. 5](https://arxiv.org/pdf/2001.08361v1#page=5) | Treat training duration and dataset size as distinct quantities. Fit local loss curves without borrowing a published exponent. |
| [Muennighoff et al., Scaling Data-Constrained Language Models, Eq. 5](https://arxiv.org/pdf/2305.16264v5#page=4) | Separate actual presentations, distinct source positions and a model of effective data. [Rescore the same 20 endpoints](../results/repetition-validation/REPORT.md) to compare held-out loss with the estimated token budget. |
| [Hoffmann et al., Training Compute-Optimal Large Language Models, §3.3](https://arxiv.org/pdf/2203.15556v1#page=6) | An additive loss floor motivates comparing free and constrained asymptotes. Inverse estimation within one training history differs from optimizing the allocation of a compute budget. |
| [Biderman et al., Pythia, pp. 3–4](https://arxiv.org/pdf/2304.01373v2#page=3) | Record data order and the actual reference clock. The local decoder uses 4,096 targets per step. |
| [Eldan and Li, TinyStories, p. 2](https://arxiv.org/pdf/2305.07759v2#page=2) | The corpus is synthetic and constrained. Distinct offsets on one prefix need not give distinct stories or independent text. |
| [Bouthillier et al., Accounting for Variance, p. 3](https://arxiv.org/pdf/2103.03098v1#page=3) | Pair initializations across repetition conditions. Separate the three pilot seeds from the two fresh seeds and report the fixed data order. |
| [Agarwal et al., Statistical Precipice, §§4.2–4.3](https://arxiv.org/pdf/2108.13264v4#page=7) | Adapt the interquartile mean and threshold profile to trajectory errors. Retain the tails and the original primary score. |
| [Dehghani et al., The Benchmark Lottery, Fig. 1](https://arxiv.org/pdf/2107.07002v1#page=6) | Show comparisons across origins. The apparent benefit of all-entry combined features changes direction. |
| [Kapoor and Narayanan, Leakage, pp. 5–7](https://arxiv.org/pdf/2207.07048v1#page=5) | Fit preprocessing within each fold and keep repeated checkpoints and related training streams visible in the evaluation design. |
| [Raff, Independent Reproducibility, §2](https://arxiv.org/pdf/1909.06674v1#page=2) | Replaying this project's software checks consistency. Independent reproduction by another team remains open. |

### Eight studies relevant to AgentLineage

These studies inform the recovery contract, repeated trials and the interpretation of order effects. They supply no external training-token labels.

| Source | Application in AgentLineage |
|---|---|
| [Yao et al., τ-bench, pp. 4–5](https://arxiv.org/pdf/2406.12045v1#page=4) | Count tasks where every sampled execution meets the contract. Report one-, two- and three-trial reliability. |
| [Debenedetti et al., AgentDojo, §3](https://arxiv.org/pdf/2406.13352v3#page=5) | Check task outputs and residual environment state separately. The local contracts do not evaluate adversarial attacks. |
| [Liu et al., AgentBench, p. 4](https://arxiv.org/pdf/2308.03688v3#page=4) | Distinguish invalid responses, legal but incorrect actions and stages suppressed by intervention. |
| [Zhang et al., Who&When, p. 3](https://arxiv.org/pdf/2505.00212v3#page=3) | A step-level causal attribution requires testing a correction. Policy contrasts alone cannot identify decisive actions. |
| [Cemri et al., MAST, Fig. 1](https://arxiv.org/pdf/2503.13657v3#page=2) | Separate communication failures from verification failures. The noisy-validator experiment varies a known observation process. |
| [Wang et al., Large Language Models are not Fair Evaluators, §3.2](https://arxiv.org/pdf/2305.17926v2#page=5) | Pair opposite orders on identical inputs. A judge can average two ratings. With a single categorical action, report agreement and count errors that survive the swap. |
| [Liu et al., Lost in the Middle, Fig. 5](https://arxiv.org/pdf/2307.03172v3#page=5) and [Fig. 7](https://arxiv.org/pdf/2307.03172v3#page=7) | Track target rank and the number of examples at each rank. A short action list cannot establish how long-context retrieval varies with evidence location. |
| [Zhao et al., Calibrate Before Use, p. 5](https://arxiv.org/pdf/2102.09690v2#page=5) | Contextual calibration uses candidate probabilities on content-free inputs. The action logs retain selections only. Identifier changes can test sensitivity but cannot reconstruct those probabilities. |

The companion repository documents the verified pilot in `results/repeated-recovery-pilot/REPORT.md` and the separate prospective simulator decisions in `results/factorial-replication-r2/REPORT.md`.

## Repetition extension

[Design fixed before the 14 new runs](repetition-extension.md) · [Extension manifest](../configs/repetition-extension.json) · [Earlier six observations](repetition-results.md)

The pilot remains part of the 20-run panel. The design is exploratory. The extension adds two and five passes at the first three seeds and all four conditions for two new seeds. The paired-grid protocol retains its separate CPU runs. For reproduction use the [pilot environment](repetition-results.md#recreate-training-and-feature-export), matching TinyStories files and fresh destinations. The extension verifies the pilot files before launching.

```powershell
$env:PYTHONPATH = Join-Path $PWD.Path 'src'
$cudaPython = 'D:/slm-tavenel/.venv-exp0012/Scripts/python.exe'
& $cudaPython -m computetrace.repetition_extension --data cache/controlled-data --output cache/reproduce-extension
if ($LASTEXITCODE -ne 0) { throw 'Repetition extension failed' }
uv run --offline --locked --no-sync python -m computetrace.repetition_extension_analysis --export-from cache/reproduce-extension --data cache/reproduce-extension-tables --output cache/reproduce-extension-scores
```
