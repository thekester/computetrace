from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from computetrace.analysis import Fold, fit_predict, make_folds
from computetrace.grid import join_candidate_profiles
from computetrace.study import read_csv


@pytest.mark.parametrize("column", ["train_tokens", "step", "seed", "training_loss", "weight_decay", "weights_hash"])
def test_custom_panels_cannot_use_labels_or_training_metadata(column):
    rows = [dict(trajectory=str(i), train_tokens=10**i) | {column: i} for i in range(1, 4)]
    with pytest.raises(ValueError, match="observable"):
        fit_predict(Fold("fixture", "case", rows[:2], rows[2:]), "ridge", "bad", feature_panels={"bad": (column,)})


def test_disallow_different_measurements_on_same_revision():
    features = read_csv(Path("results/pythia-standard-seeds/features.csv"))
    profiles = read_csv(Path("results/checkpoint-grid-evaluation-profiles/checkpoint_profiles.csv"))
    profiles[0]["weight_skew"] = "99.0"
    with pytest.raises(ValueError, match="profile"):
        join_candidate_profiles(features, profiles)


def test_size_grouping_checks_independent_parameter_counts():
    rows = read_csv(Path("results/pythia-standard-seeds/features.csv"))
    rows[0]["parameters"] = "1234"
    with pytest.raises(ValueError, match="parameter"):
        list(make_folds(rows))


def test_fixed_schedules_fit_once_for_every_held_out_trajectory():
    from computetrace.fixed_calibration import fixed_folds
    rows = read_csv(Path("results/pythia-standard-seeds/features.csv"))
    cases = list(fixed_folds(rows))
    assert Counter(len(fold.train) for _, fold in cases) == {6: 180, 10: 54, 12: 9}
    for schedule, fold in cases:
        assert len(fold.test) == 6
        assert {int(r["step"]) for r in fold.train} == set(schedule)
        assert Counter(r["trajectory"] for r in fold.train).most_common()[0][1] == len(schedule)
        assert len({r["parameters"] for r in fold.train + fold.test}) == 1
        assert not {r["trajectory"] for r in fold.train} & {r["trajectory"] for r in fold.test}
    with pytest.raises(ValueError):
        list(fixed_folds(rows[1:]))


def test_monotone_predictor_has_no_access_to_test_labels():
    from computetrace.fixed_calibration import predict_batch
    rows = read_csv(Path("results/pythia-standard-seeds/features.csv"))
    train = rows[6:18]
    features = {k: v for k, v in rows[0].items() if k.startswith("weight_") or k == "wiki_bits_per_byte"}
    results = predict_batch(train, [features])
    control = predict_batch(train, [rows[0] | {"train_tokens": 1, "step": 1}, rows[2]])
    for method, logs in results.items():
        assert logs[0] == pytest.approx(control[method][0], abs=1e-12)
    logs = predict_batch(train, [features | {"wiki_bits_per_byte": v} for v in (0, 1, 2, 3, 100)])["isotonic_loss"]
    assert np.all(np.diff(logs) <= 0)
    assert logs[0] <= np.log10(max(int(r["train_tokens"]) for r in train))
    assert logs[-1] >= np.log10(min(int(r["train_tokens"]) for r in train))


def test_fixed_schedules_reproduce_the_archive_and_count_dependent_alternatives_once():
    from computetrace.fixed_calibration import evaluate, verify_archive
    from computetrace.grid_reporting import score_group
    rows, _ = evaluate(read_csv(Path("results/pythia-standard-seeds/features.csv")))
    assert verify_archive(rows)["verified_predictions"] == 1512
    unseen = [r for r in rows if r["signals"] == "loss+weights" and r["region"] != "shared"
              and r["calibration_steps"] == 3]
    score = score_group(unseen)
    assert (score["prediction_rows"], score["checkpoints"], score["trajectories"]) == (540, 54, 9)
    all_miss = score_group([r | {"above_2x": True} for r in unseen])
    assert 0.999999999999 <= all_miss["above_2x_fraction"] <= 1
