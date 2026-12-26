# ComputeTrace v0.2 analysis

Training-token estimates use checkpoint weights and fixed evaluation texts. The reference compute proxy is `6 × parameter count × training tokens`.

| Family | Role | Checkpoints |
|---|---|---:|
| datadecide | primary | 23 |
| pythia | early | 20 |
| pythia | primary | 24 |
| slm-tavenel | grown | 1 |
| slm-tavenel | personal | 3 |

## Held-out predictions

Factor is `10^MAE(log10 tokens)`. Lower is better for MAE, factor and MAPE. The ±30% column gives the percentage of predictions within 30% of reference tokens. Scores summarize checkpoints with correlated errors within trajectories.

| Evaluation | Support | Estimator | Signals | n | log MAE | Factor | Token MAPE | Within ±30% |
|---|---|---|---|---:|---:|---:|---:|---:|
| Pythia size holdout | all | median | none | 24 | 0.693 | 4.93× | 399.2% | 0.0% |
| Pythia size holdout | all | ridge | size | 24 | 0.693 | 4.93× | 352.9% | 0.0% |
| Pythia size holdout | all | ridge | loss | 24 | 0.664 | 4.62× | 281.4% | 12.5% |
| Pythia size holdout | all | ridge | weights | 24 | 0.979 | 9.52× | 91509.4% | 8.3% |
| Pythia size holdout | all | ridge | loss+weights | 24 | 0.436 | 2.73× | 1344.7% | 33.3% |
| Pythia size holdout | all | ridge | size+loss | 24 | 0.438 | 2.74× | 113.5% | 8.3% |
| Pythia size holdout | all | ridge | size+weights | 24 | 0.471 | 2.96× | 2451.3% | 25.0% |
| Pythia size holdout | all | ridge | size+loss+weights | 24 | 0.416 | 2.61× | 1182.6% | 37.5% |
| DataDecide size holdout | all | median | none | 23 | 0.483 | 3.04× | 140.3% | 8.7% |
| DataDecide size holdout | all | ridge | size | 23 | 0.337 | 2.17× | 104.7% | 17.4% |
| DataDecide size holdout | all | ridge | loss | 23 | 0.289 | 1.94× | 63.1% | 34.8% |
| DataDecide size holdout | all | ridge | weights | 23 | 0.621 | 4.18× | 414.1% | 30.4% |
| DataDecide size holdout | all | ridge | loss+weights | 23 | 0.401 | 2.52× | 92.1% | 13.0% |
| DataDecide size holdout | all | ridge | size+loss | 23 | 0.259 | 1.82× | 48.7% | 34.8% |
| DataDecide size holdout | all | ridge | size+weights | 23 | 0.458 | 2.87× | 139.9% | 8.7% |
| DataDecide size holdout | all | ridge | size+loss+weights | 23 | 0.384 | 2.42× | 85.3% | 13.0% |
| Pythia → DataDecide, primary checkpoints | all | median | none | 23 | 1.832 | 67.98× | 11614.9% | 0.0% |
| Pythia → DataDecide, primary checkpoints | out of range | median | none | 21 | 1.923 | 83.68× | 12656.3% | 0.0% |
| Pythia → DataDecide, primary checkpoints | in range | median | none | 2 | 0.885 | 7.67× | 680.0% | 0.0% |
| Pythia → DataDecide, primary checkpoints | all | ridge | size | 23 | 1.779 | 60.08× | 10254.0% | 0.0% |
| Pythia → DataDecide, primary checkpoints | all | ridge | loss | 23 | 1.517 | 32.86× | 3765.5% | 0.0% |
| Pythia → DataDecide, primary checkpoints | out of range | ridge | loss | 21 | 1.554 | 35.78× | 4005.2% | 0.0% |
| Pythia → DataDecide, primary checkpoints | in range | ridge | loss | 2 | 1.128 | 13.43× | 1249.0% | 0.0% |
| Pythia → DataDecide, primary checkpoints | all | ridge | weights | 23 | 3.658 | 4555.09× | 1925877.2% | 0.0% |
| Pythia → DataDecide, primary checkpoints | all | ridge | loss+weights | 23 | 5.965 | 922534.65× | 1059855443.4% | 0.0% |
| Pythia → DataDecide, primary checkpoints | out of range | ridge | loss+weights | 21 | 6.168 | 1470623.64× | 1160708100.1% | 0.0% |
| Pythia → DataDecide, primary checkpoints | in range | ridge | loss+weights | 2 | 3.839 | 6895.01× | 902547.8% | 0.0% |
| Pythia → DataDecide, primary checkpoints | all | ridge | size+loss | 23 | 1.676 | 47.44× | 5325.7% | 0.0% |
| Pythia → DataDecide, primary checkpoints | all | ridge | size+weights | 23 | 7.176 | 15010417.06× | 38116983399.2% | 0.0% |
| Pythia → DataDecide, primary checkpoints | all | ridge | size+loss+weights | 23 | 6.412 | 2584066.15× | 3908378788.9% | 0.0% |
| Pythia → DataDecide, early calibration | all | median | none | 23 | 0.406 | 2.55× | 124.6% | 13.0% |
| Pythia → DataDecide, early calibration | in range | median | none | 23 | 0.406 | 2.55× | 124.6% | 13.0% |
| Pythia → DataDecide, early calibration | all | ridge | size | 23 | 0.407 | 2.55× | 131.4% | 13.0% |
| Pythia → DataDecide, early calibration | all | ridge | loss | 23 | 0.754 | 5.68× | 638.4% | 4.3% |
| Pythia → DataDecide, early calibration | in range | ridge | loss | 23 | 0.754 | 5.68× | 638.4% | 4.3% |
| Pythia → DataDecide, early calibration | all | ridge | weights | 23 | 1.860 | 72.37× | 7097.6% | 0.0% |
| Pythia → DataDecide, early calibration | all | ridge | loss+weights | 23 | 2.766 | 583.42× | 130358.3% | 0.0% |
| Pythia → DataDecide, early calibration | in range | ridge | loss+weights | 23 | 2.766 | 583.42× | 130358.3% | 0.0% |
| Pythia → DataDecide, early calibration | all | ridge | size+loss | 23 | 0.910 | 8.13× | 1043.7% | 4.3% |
| Pythia → DataDecide, early calibration | all | ridge | size+weights | 23 | 1.344 | 22.10× | 16034.7% | 4.3% |
| Pythia → DataDecide, early calibration | all | ridge | size+loss+weights | 23 | 2.367 | 232.68× | 45933.2% | 0.0% |

## SLM-Tavenel exploratory cases

These cases were held out. The grown 25M checkpoint includes token positions from the parent 10M stage and the growth continuation. Its compute fields are blank.

| Checkpoint | Signals | Reference tokens | Estimated tokens | In train range |
|---|---|---:|---:|---|
| slm-tavenel-1m | loss | 15,990,784 | 174,820,041 | False |
| slm-tavenel-10m | loss | 491,520,000 | 1,675,839,277 | True |
| slm-tavenel-25m | loss | 983,040,000 | 1,948,170,727 | True |
| slm-tavenel-124m | loss | 983,040,000 | 6,798,860,854 | True |
| slm-tavenel-1m | loss+weights | 15,990,784 | 343,995,564 | False |
| slm-tavenel-10m | loss+weights | 491,520,000 | 7,101,626,917 | True |
| slm-tavenel-25m | loss+weights | 983,040,000 | 9,439,761,930 | True |
| slm-tavenel-124m | loss+weights | 983,040,000 | 29,299,641,109 | True |

`summary.csv` weights checkpoints equally. `trajectory_metrics.csv` reports each trajectory separately. `trajectory_summary.csv` gives each trajectory equal weight. Out-of-range token representations are blank and finite log residuals remain in `predictions.csv`.
