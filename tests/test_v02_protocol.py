from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from computetrace.analysis import BASE_SIGNALS, SIGNALS, Fold, estimate, make_folds, metrics, predictions_for
from computetrace.diagnostics import RidgeDiagnostics, support_distances
from computetrace.estimators import ROBUST_METHODS
from computetrace.study import read_csv


def test_each_ridge_panel_has_every_single_feature_removal():
    from computetrace.analysis import ABLATIONS

    for parent in BASE_SIGNALS:
        singles = {removed[0]: SIGNALS[name] for name, (base, removed) in ABLATIONS.items()
                   if base == parent and len(removed) == 1}
        assert singles == {column: tuple(other for other in SIGNALS[parent] if other != column)
                           for column in SIGNALS[parent]}


def test_analyze_protects_the_published_results_directory():
    from computetrace.cli import analyze

    with pytest.raises(ValueError, match="published v0.1"):
        analyze(SimpleNamespace(output=Path("results")))


def test_same_trajectory_cannot_enter_calibration_and_evaluation():
    row = {"family": "pythia", "trajectory": "run1", "train_tokens": 100, "step": 1}
    with pytest.raises(ValueError, match="trajectory"):
        Fold("test", "leaky", [row], [row | {"step": 2}])
    Fold("test", "same name in different families", [row], [row | {"family": "datadecide"}])


@pytest.mark.parametrize("method", ("ridge", *ROBUST_METHODS))
def test_final_labels_and_other_test_points_do_not_change_a_prediction(method):
    feature = SIGNALS["loss"][0]
    train = [{"trajectory": "calibration", feature: float(i), "train_tokens": 1000 * (i + 1)} for i in range(8)]
    test = {"trajectory": "heldout", feature: 2.5, "train_tokens": 100}
    changed = test | {"train_tokens": 9999, "ref": "unused", "revision": "unused"}
    extreme = {"trajectory": "heldout", feature: 1e4, "train_tokens": 100}
    alone = estimate(Fold("test", "eval", train, [test]), method, "loss")[0]
    together = estimate(Fold("test", "eval", train, [changed, extreme]), method, "loss")[0]
    assert alone == pytest.approx(together, rel=1e-12)


def test_prediction_beyond_float_range_keeps_a_log_residual():
    feature = SIGNALS["loss"][0]
    all_columns = {name: 0.1 for name in SIGNALS["size+loss+weights"]}
    identity = {"family": "toy", "ref": "step1", "step": 1, "role": "primary", "parameters": 1,
                "reference_flops": 600}
    train = [identity | all_columns | {"trajectory": "train", feature: float(i), "train_tokens": 10**(i + 2)}
             for i in range(6)]
    test = identity | all_columns | {"trajectory": "test", feature: 10**8, "train_tokens": 100}
    rows = predictions_for(Fold("toy", "outer", train, [test]))
    row = next(item for item in rows if item["method"] == "ridge" and item["signals"] == "loss")
    score = metrics([row])
    assert row["predicted_tokens"] is None
    assert row["log10_residual"] > 300
    assert score["log10_mae"] == row["log10_residual"]
    assert score["mape_percent"] is None
    assert score["within_30_percent"] == 0


def test_trajectory_macro_weights_trajectories_equally():
    from computetrace.analysis import trajectory_macro_metrics

    row = {"family": "pythia", "trajectory": "same-name", "tokens": 100, "predicted_tokens": 100,
           "absolute_relative_compute_error": None}
    rows = [row] * 4 + [row | {"family": "datadecide", "predicted_tokens": 10000}]
    assert metrics(rows)["log10_mae"] == pytest.approx(.4)
    grouped = trajectory_macro_metrics(rows)
    assert grouped["trajectories"] == 2
    assert grouped["macro_log10_mae"] == pytest.approx(1)
    assert grouped["macro_geometric_error_factor"] == pytest.approx(10)
    assert grouped["macro_within_30_percent"] == pytest.approx(50)


def test_support_distances_are_finite_for_constant_and_collinear_calibration():
    train = np.array([[1., 1., 5.], [2., 2., 5.], [3., 3., 5.]])
    scored = support_distances(train, np.array([[2., 2., 5.], [2., 2., 5.1]]))
    assert all(np.isfinite(values).all() for values in scored.values())
    assert all(values[0] == pytest.approx(0) and values[1] > 0 for values in scored.values())


def test_coverage_figure_handles_zero_retained_predictions(tmp_path):
    from computetrace.publication import coverage_figure

    rows = [
        {"protocol": "transfer_early", "policy": "none", "coverage_percent": 100, "accepted": 23,
         "geometric_error_factor": 583.42},
        {"protocol": "transfer_early", "policy": "max_abs_z", "coverage_percent": 0, "accepted": 0},
    ]
    coverage_figure(tmp_path, rows)
    assert (tmp_path / "coverage_error.pdf").read_bytes().startswith(b"%PDF")


def test_early_transfer_ranges_are_training_standardized_and_residuals_reconstruct():
    fold = next(fold for fold in make_folds(read_csv(Path("results/features.csv")))
                if fold.protocol == "transfer_early")
    diagnostics = RidgeDiagnostics()
    predictions = list(predictions_for(fold, diagnostics))
    shift = next(row for row in diagnostics.distributions
                 if row["signals"] == "loss+weights" and row["feature"] == "weight_rms")
    assert shift["calibration_min_z"] < 0 < shift["calibration_max_z"] < shift["test_min_z"]
    prediction = next(row for row in predictions if row["method"] == "ridge" and row["signals"] == "loss+weights")
    contributions = [row for row in diagnostics.contributions if row["signals"] == "loss+weights"
                     and row["trajectory"] == prediction["trajectory"] and row["ref"] == prediction["ref"]]
    assert contributions[0]["ridge_intercept"] + sum(row["log10_contribution"] for row in contributions) == pytest.approx(
        prediction["predicted_log10_tokens"])
    assert prediction["log10_residual"] == pytest.approx(np.log10(prediction["predicted_tokens"] / prediction["tokens"]))
