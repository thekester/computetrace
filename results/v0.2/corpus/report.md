# ComputeTrace v0.2 analysis

Training-token estimates use checkpoint weights and fixed evaluation texts. The reference compute proxy is `6 × parameter count × training tokens`.

| Family | Role | Checkpoints |
|---|---|---:|
| pythia | primary | 18 |
| pythia-standard-paired | primary | 18 |

## Held-out predictions

Factor is `10^MAE(log10 tokens)`. Lower is better for MAE, factor and MAPE. The ±30% column gives the percentage of predictions within 30% of reference tokens. Scores summarize checkpoints with correlated errors within trajectories.

| Evaluation | Support | Estimator | Signals | n | log MAE | Factor | Token MAPE | Within ±30% |
|---|---|---|---|---:|---:|---:|---:|---:|
| Matched standard and deduplicated Pythia corpus transfer | all | median | none | 36 | 0.693 | 4.93× | 399.2% | 0.0% |
| Matched standard and deduplicated Pythia corpus transfer | all | ridge | size | 36 | 0.693 | 4.93× | 352.9% | 0.0% |
| Matched standard and deduplicated Pythia corpus transfer | all | ridge | loss | 36 | 0.382 | 2.41× | 110.0% | 25.0% |
| Matched standard and deduplicated Pythia corpus transfer | all | ridge | weights | 36 | 0.464 | 2.91× | 401.2% | 30.6% |
| Matched standard and deduplicated Pythia corpus transfer | all | ridge | loss+weights | 36 | 0.384 | 2.42× | 245.2% | 38.9% |
| Matched standard and deduplicated Pythia corpus transfer | all | ridge | size+loss | 36 | 0.382 | 2.41× | 110.0% | 25.0% |
| Matched standard and deduplicated Pythia corpus transfer | all | ridge | size+weights | 36 | 0.464 | 2.91× | 401.2% | 30.6% |
| Matched standard and deduplicated Pythia corpus transfer | all | ridge | size+loss+weights | 36 | 0.384 | 2.42× | 245.2% | 38.9% |

`summary.csv` weights checkpoints equally. `trajectory_metrics.csv` reports each trajectory separately. `trajectory_summary.csv` gives each trajectory equal weight. Out-of-range token representations are blank and finite log residuals remain in `predictions.csv`.
