# When weight statistics fail to transfer

This follow-up asks which checkpoint signals track pretraining exposure within a training regime and which change when the calibration and test checkpoints come from different regimes. The original pilot remains available as the [v0.1.0 report](../results/report.md). These diagnostics use its recorded features and add separate Pythia experiments. Feature removal results are exploratory and call for confirmation on trajectories held out from feature selection.

## The 583× transfer error

Early Pythia calibration covers the token budgets of all 23 DataDecide checkpoints. DataDecide's block matrix RMS is **8.97–22.31 calibration standard deviations** above the Pythia mean. In the fitted Ridge model, RMS contributes **+1.04 to +2.59** to predicted log₁₀ tokens across these checkpoints. Each prediction reconstructs as `intercept + Σ(coefficient × standardized value)`.

| Ridge features | Pythia size holdout factor | Pythia MAPE | Early Pythia → DataDecide factor |
|---|---:|---:|---:|
| Loss + weights | 2.73× | 1,344.7% | 583.42× |
| Without RMS | 3.16× | 2,942.8% | 10.13× |
| Without skewness | 2.46× | 972.3% | 615.57× |
| Without kurtosis | 1.79× | 73.0% | 713.86× |
| Without RMS and kurtosis | 1.93× | 80.1% | 12.90× |
| Loss only | 4.62× | 281.4% | 5.68× |
| Calibration median | 4.93× | 399.2% | 2.55× |

Removing RMS reduces the transfer error factor by about 57.6× and worsens the Pythia size holdout. Removing kurtosis improves the Pythia size holdout and worsens both DataDecide size holdouts and transfer. The individual ablations refit the scaler and model on the original calibration fold. The coefficient decomposition describes the fitted model and attributes part of its output to feature shift. It does not isolate a causal effect of architecture on the weights.

[Distribution shift by fold](../results/diagnostics/feature_distribution_shift.csv), [feature ablations with and without size](../results/diagnostics/feature_ablation.csv), [calibration z-scores](../results/diagnostics/calibration_z_scores.csv), [held-out checkpoint contributions](../results/diagnostics/ridge_contributions.csv), [errors of at least a factor of ten](../results/diagnostics/outlier_checkpoints.csv).

## Robustness and abstention

| Loss + weights estimator | Early Pythia → DataDecide factor |
|---|---:|
| Ridge with standard scaling | 583.42× |
| Ridge with robust scaling | 45.12× |
| Huber | 8,388.37× |
| Theil–Sen | 35,822.63× |
| Bayesian Ridge | 4,594.38× |
| Ridge with asinh transformation | 21.32× |
| Ridge clipped to calibration ranges | 10.92× |

The transformation applies `asinh` after standardizing on calibration data, then rescales the transformed features. Clipping uses only the calibration minimum and maximum of each feature. Bayesian Ridge reports conditional 95% predictive intervals under its model assumptions. The combined-feature intervals covered 0 of 23 early-transfer references in this pilot.

For abstention, the maximum absolute z-score, nearest calibration neighbor in standardized Euclidean distance, and shrinkage Mahalanobis distance use calibration checkpoints only. Thresholds come from distances computed by holding out calibration trajectories in turn. The CSV publishes the 80th, 90th, 95th and 100th percentile policies, plus the full-coverage baseline. Calibration with a single trajectory supports the baseline only. At the 95th percentile, every method retains 23 of 24 Pythia predictions and zero of 23 early-transfer predictions. Avoiding all 23 large transfer errors therefore provides zero coverage. The per-checkpoint export leaves `reported_tokens` blank when a rule abstains and retains the diagnostic point estimate for evaluating its errors.

[Robust estimators and interval coverage](../results/diagnostics/robustness.csv), [coverage and retained error](../results/diagnostics/abstention.csv), [per-checkpoint decisions](../results/diagnostics/abstention_predictions.csv).

## Pythia 31M transition

The Pythia size-holdout model predicts **268.83×** the recorded tokens at step 30,000. The sampled kurtosis lies **7.63 calibration standard deviations** above the mean and contributes **+2.625 log₁₀ tokens** to that prediction.

Across the 17 inspected checkpoints, mean exact excess kurtosis rises from **1.63 at step 15,000** to **4.09 at 20,000**, **10.66 at 25,000**, **16.78 at 30,000** and **22.87 at 50,000**. The increase is progressive. At step 30,000, exact kurtosis averages **6.13 for attention matrices** and **27.42 for MLP matrices**. The strongest matrix is the MLP expansion projection in the last transformer block, with excess kurtosis **307.50**. Weights at least ten matrix standard deviations from the mean account for **99.4%** of that matrix's fourth central moment.

The kurtosis rises even when computed from every weight. Sampling still matters. At step 30,000, the ten samples of up to 8,192 weights per matrix give mean kurtosis values from **8.09 to 22.97**. At the final checkpoint, the original sample gives **10.36** and the exact value is **20.55**. The exact calculations stream float64 central moments in bounded chunks. Each figure value averages matrix kurtoses with equal weight per matrix, matching the pilot convention.

[Transition figure](../results/pythia-31m-transition/kurtosis_transition.png), [summaries by block and matrix type](../results/pythia-31m-transition/transition_groups.csv), [exact moments and ten samples per matrix](../results/pythia-31m-transition/matrix_moments.csv).

## Independent trajectories and matched corpora

The standard Pythia panel uses seeds 1, 2 and 3 at 14M, 31M and 70M. Each trajectory has the same six checkpoints. Seed holdouts fit on the two other seeds at the same size, while size holdouts fit on all seeds of the other sizes. Checkpoints from the original deduplicated pilot stay outside both calibration protocols. The seed can affect multiple sources of randomness during training. [EleutherAI seed release](https://github.com/EleutherAI/pythia#multiple-random-seeds).

A separate comparison pairs the standard and deduplicated Pythia releases at seed 1234, the same size and the same six steps. It fits on one data regime and evaluates on the other in both directions. The three pairs support descriptive comparisons of the data regime, with one trajectory per size and regime. [EleutherAI training protocol](https://github.com/EleutherAI/pythia#using-pythia).

| Held-out protocol | Predictions | Loss factor | Loss + weights factor | Loss + weights within ±30% |
|---|---:|---:|---:|---:|
| Other seed, same size | 54 | 2.52× | 1.42× | 35/54 |
| Other size, standard corpus | 54 | 4.92× | 2.20× | 15/54 |
| Standard ↔ deduplicated corpus, same size and seed | 36 | 2.41× | 2.42× | 14/36 |

Within size, loss alone reaches ±30% on 12 of 54 seed holdouts. Combining loss and weights helps substantially on those trajectories. The matched corpus estimates are directional. At 31M, the combined model has a 4.84× error factor from standard to deduplicated and a 1.92× factor in reverse. Removing RMS in the corpus comparison reduces the pooled factor to 1.96×. This provides a concrete example of transfer degradation at fixed architecture, with one paired seed per size.

[Multi-seed results](../results/pythia-standard-seeds/report.md), [matched corpus results](../results/pythia-standard-corpus/report.md), [matched corpus metrics by direction and size](../results/pythia-standard-corpus/feature_ablation.csv).

## Three compute conventions

The [new audit](literature-audit.md) adds a fourth convention excluding both vocabulary matrices. The archived compute export keeps the reference count of token positions separate from three theoretical FLOP estimates. All use the recorded token positions `D` when the training trajectory has a fixed model size.

1. **All unique parameters.** `6ND` under the original convention.
2. **Without input embeddings.** Subtract the learned input embedding table from `N`. A separate output head stays in the count. The shared table of a tied head counts once in the original `N`.
3. **Causal matrix operations.** Count forward and backward matrix multiplications in the attention and MLP projections and vocabulary head, including reuse of tied weights in the output head. For full sequences of length `L`, add `6 × hidden_width × blocks × (L + 1)` per token for the two causal attention matrix operations, counting only unmasked pairs. This uses `L(L+1)/2` pairs per sequence and three times the forward matmul cost for training. Pointwise operations, input lookups, optimizer work, padding and kernel overhead are outside this calculation.

For a fixed checkpoint and convention, reference FLOPs and inferred FLOPs are the same coefficient times the recorded and estimated tokens respectively. Their relative error is therefore the relative token error. The grown SLM-Tavenel 25M keeps the FLOP fields blank because a single fixed-size coefficient cannot describe both training stages. The three proxies are useful for convention sensitivity. They do not measure accelerator FLOPs or run time. [Chinchilla compute methodology](https://arxiv.org/abs/2203.15556), [checkpoint compute references](../results/compute_references.csv).

## Reproduce the follow-up

The optional extraction commands use local caches. Analysis below uses the archived CSVs to reproduce the original inputs.

```powershell
uv run --offline --locked --no-sync computetrace analyze --personal-features results/slm-tavenel/features.csv --output cache/repro-diagnostics --abstention-policy max_abs_z
uv run --offline --locked --no-sync computetrace transition
uv run --offline --locked --no-sync computetrace extract --manifest configs/pythia-standard-seeds.csv --output cache/repro-seeds-features
uv run --offline --locked --no-sync computetrace analyze --features results/pythia-standard-seeds/features.csv --output cache/repro-seeds-analysis
uv run --offline --locked --no-sync computetrace extract --manifest configs/pythia-standard-corpus.csv --output cache/repro-corpus-features
uv run --offline --locked --no-sync computetrace analyze --comparison-features results/pythia-standard-corpus/features.csv --protocol paired_corpus_transfer --output cache/repro-corpus-analysis
uv run --offline --locked --no-sync computetrace compute --additional-features results/slm-tavenel/features.csv --additional-features results/pythia-standard-seeds/features.csv --additional-features results/pythia-standard-corpus/features.csv
```

The standard multi-seed revisions provide PyTorch weight files. They are pinned to the original EleutherAI revisions and loaded with `weights_only=True`. The other public Pythia revisions in these experiments use Safetensors. The weight cache and per-checkpoint resume state stay outside the results exports.
