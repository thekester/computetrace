from pathlib import Path

import numpy as np
import pytest

from computetrace.analysis import Fold
from computetrace.study import read_csv


def test_removing_a_seed_drops_its_history_from_both_sides_and_retrains():
    from computetrace.refit import delete_block, score_folds
    rows = read_csv(Path("results/pythia-standard-seeds/features.csv"))
    base = Fold("standard_seed_holdout", "a", rows[6:18], rows[:6])
    subset = delete_block([base], "seed", "2")
    assert len(subset) == 1
    assert subset[0].train == rows[12:18]
    assert subset[0].test == rows[:6]
    with pytest.raises(ValueError, match="every test"):
        delete_block([base], "seed", "1")
    result = score_folds(subset)
    predictions = [p["predicted_log10_tokens"] for p in result if p["signals"] == "loss"]
    x, y = [np.array([float(r[k]) for r in rows[12:18]]) for k in ("wiki_bits_per_byte", "train_tokens")]
    z = (x - x.mean()) / x.std()
    queries = np.array([float(r["wiki_bits_per_byte"]) for r in rows[:6]])
    expected = np.log10(y).mean() + (queries - x.mean()) / x.std() * (z @ np.log10(y)) / (z @ z + 1)
    np.testing.assert_allclose(predictions, expected, rtol=0, atol=1e-12)


def test_refit_requires_a_nonempty_calibration_and_identical_targets():
    from computetrace.refit import delete_block, compare
    fold = Fold("case", "a", [{"trajectory": "one"}], [{"trajectory": "two"}])
    with pytest.raises(ValueError, match="calibration"):
        delete_block([fold], "trajectory", "one")
    rows = read_csv(Path("results/pythia-standard-seeds/features.csv"))
    from computetrace.refit import score_folds
    scored = score_folds([Fold("standard_seed_holdout", "a", rows[6:18], rows[:6])])
    with pytest.raises(ValueError, match="paired"):
        compare(scored, scored[1:])
    with pytest.raises(ValueError, match="paired"):
        compare(scored, [scored[0] | {"tokens": 1}, *scored[1:]])


def test_transfer_same_tests_and_same_median_when_removing_a_pythia_size():
    from computetrace.refit import delete_block, score_folds, compare, contrasts
    from computetrace.analysis import make_folds
    base = [f for f in make_folds(read_csv(Path("results/features.csv"))) if f.protocol == "transfer_early"]
    subset = delete_block(base, "trajectory", "pythia-14m")
    assert len(subset[0].train) == 21 and subset[0].test == base[0].test
    rows = compare(score_folds(base), score_folds(subset))
    median = next(r for r in rows if r["signals"] == "none")
    assert median["refit_factor"] == pytest.approx(median["fixed_factor"])
    assert median["checkpoints"] == 23 and median["trajectories"] == 4
    assert median["affected_checkpoints"] == 23
    gain = next(r for r in contrasts(rows) if r["baseline"] == "loss")
    combined, = [r for r in rows if r["signals"] == "loss+weights"]
    loss, = [r for r in rows if r["signals"] == "loss"]
    assert gain["refit_log10_mae_gain"] == pytest.approx(np.log10(loss["refit_factor"] / combined["refit_factor"]))
    assert gain["refit_within_30_fraction_gain"] == combined["refit_within_30_fraction"] - loss["refit_within_30_fraction"]


def test_archive_rejects_duplicate_and_nonfinite_reference_predictions():
    from computetrace.refit import check_archive, score_folds
    rows = read_csv(Path("results/pythia-standard-seeds/features.csv"))
    base = score_folds([Fold("seed_holdout", "a", rows[6:18], rows[:6])])
    assert check_archive(base, "seed_holdout", base) == 0
    for archive in ([*base, base[0]], [base[0] | {"predicted_log10_tokens": "nan"}, *base[1:]]):
        with pytest.raises(ValueError, match="archived|Archived"):
            check_archive(archive, "seed_holdout", base)
