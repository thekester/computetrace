# ComputeTrace v0.2 analysis

Training-token estimates use checkpoint weights and fixed evaluation texts. The reference compute proxy is `6 × parameter count × training tokens`.

| Family | Role | Checkpoints |
|---|---|---:|
| pythia-standard | primary | 54 |

## Held-out predictions

Factor is `10^MAE(log10 tokens)`. Lower is better for MAE, factor and MAPE. The ±30% column gives the percentage of predictions within 30% of reference tokens. Scores summarize checkpoints with correlated errors within trajectories.

| Evaluation | Support | Estimator | Signals | n | log MAE | Factor | Token MAPE | Within ±30% |
|---|---|---|---|---:|---:|---:|---:|---:|
| Standard Pythia seed holdout within size | all | median | none | 54 | 0.693 | 4.93× | 399.2% | 0.0% |
| Standard Pythia seed holdout within size | all | ridge | size | 54 | 0.693 | 4.93× | 352.9% | 0.0% |
| Standard Pythia seed holdout within size | all | ridge | loss | 54 | 0.402 | 2.52× | 115.4% | 22.2% |
| Standard Pythia seed holdout within size | all | ridge | weights | 54 | 0.207 | 1.61× | 66.3% | 50.0% |
| Standard Pythia seed holdout within size | all | ridge | loss+weights | 54 | 0.151 | 1.42× | 50.1% | 64.8% |
| Standard Pythia seed holdout within size | all | ridge | size+loss | 54 | 0.402 | 2.52× | 115.4% | 22.2% |
| Standard Pythia seed holdout within size | all | ridge | size+weights | 54 | 0.207 | 1.61× | 66.3% | 50.0% |
| Standard Pythia seed holdout within size | all | ridge | size+loss+weights | 54 | 0.151 | 1.42× | 50.1% | 64.8% |
| Standard Pythia size holdout across seeds | all | median | none | 54 | 0.693 | 4.93× | 399.2% | 0.0% |
| Standard Pythia size holdout across seeds | all | ridge | size | 54 | 0.693 | 4.93× | 352.9% | 0.0% |
| Standard Pythia size holdout across seeds | all | ridge | loss | 54 | 0.692 | 4.92× | 318.9% | 13.0% |
| Standard Pythia size holdout across seeds | all | ridge | weights | 54 | 0.595 | 3.94× | 766.4% | 11.1% |
| Standard Pythia size holdout across seeds | all | ridge | loss+weights | 54 | 0.342 | 2.20× | 185.2% | 27.8% |
| Standard Pythia size holdout across seeds | all | ridge | size+loss | 54 | 0.423 | 2.65× | 105.0% | 22.2% |
| Standard Pythia size holdout across seeds | all | ridge | size+weights | 54 | 0.503 | 3.18× | 372.4% | 14.8% |
| Standard Pythia size holdout across seeds | all | ridge | size+loss+weights | 54 | 0.343 | 2.21× | 177.2% | 31.5% |

`summary.csv` weights checkpoints equally. `trajectory_metrics.csv` reports each trajectory separately. `trajectory_summary.csv` gives each trajectory equal weight. Out-of-range token representations are blank and finite log residuals remain in `predictions.csv`.
