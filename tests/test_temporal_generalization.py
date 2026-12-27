from collections import Counter, defaultdict
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from computetrace import learning_curves
from computetrace.estimators import feature_matrix
from computetrace.learning_curves import fit_power, invert_power
from computetrace.study import read_csv
from computetrace.temporal_planning import proximity, simulate_power
from computetrace.temporal_generalization import PANELS, archive, predict, splits
from computetrace.temporal_reporting import paired, ratio_bin, score


@pytest.fixture(scope="module")
def folds():
    return list(splits(archive()))


def test_temporal_integrity(folds):
    groups = defaultdict(dict)
    rolling = []
    for fold, audit in folds:
        if fold is None:
            assert audit["status"] == "empty_test"
            continue
        assert {r["trajectory"] for r in fold.test} == {fold.target}
        assert fold.target not in {r["trajectory"] for r in fold.train}
        assert len({r["size"] for r in fold.train + fold.test}) == 1
        groups[fold.target, fold.protocol][fold.schedule] = fold
        if fold.schedule != "restricted":
            continue
        calibration = [r["train_tokens"] for r in fold.train]
        test = [r["train_tokens"] for r in fold.test]
        if fold.protocol == "reverse60":
            assert max(test) <= 2441 * 4096 * .4 < min(calibration)
        else:
            assert max(calibration) <= fold.cutoff < min(test)
        if fold.protocol.startswith("rolling"):
            assert max(test) <= fold.upper
            rolling.extend(r["checkpoint_id"] for r in fold.test)
        if fold.protocol == "forward40":
            assert fold.cutoff == 2441 * 4096 * 40 // 100
    assert len(rolling) == len(set(rolling)) == 87
    assert len([r for r in archive() if r["train_tokens"] > .8 * 2441 * 4096]) == 11
    for (_, protocol), arms in groups.items():
        control = arms["late" if protocol == "diagnostic" else "spread"]
        early = arms["restricted"]
        assert control.test == early.test
        counts = Counter(r["trajectory"] for r in early.train)
        assert Counter(r["trajectory"] for r in control.train) == counts
        if protocol == "diagnostic":
            assert len(arms["full"].train) == 60
            for source, n in counts.items():
                all_steps = [r["step"] for r in arms["full"].train if r["trajectory"] == source]
                assert [r["step"] for r in control.train if r["trajectory"] == source] == sorted(all_steps)[-n:]


def test_refuse_leakage_and_invalid_time(folds):
    first = folds[0][0]
    with pytest.raises(ValueError, match="leakage"):
        replace(first, train=first.train + first.test)
    with pytest.raises(ValueError, match="Temporal"):
        replace(first, cutoff=first.upper)


def test_diagnostic_and_calibration_only_scaling(folds):
    hits = Counter()
    for fold, _ in folds:
        if fold is None or fold.protocol != "diagnostic":
            continue
        for panel, names in PANELS.items():
            # Independent normal equations on calibration features only.
            x = feature_matrix(fold.train, names)
            q = feature_matrix(fold.test, names)
            z = (x - x.mean(axis=0)) / x.std(axis=0)
            y = np.log10([r["train_tokens"] for r in fold.train])
            beta = np.linalg.solve(z.T @ z + np.eye(x.shape[1]), z.T @ (y - y.mean()))
            expected = y.mean() + ((q - x.mean(axis=0)) / x.std(axis=0)) @ beta
            queries = [{k: r[k] for k in names} for r in fold.test]
            _, estimates = predict(fold.train, queries, "ridge", panel)
            np.testing.assert_allclose([v for v, _ in estimates], expected, atol=1e-11, rtol=0)
            for (p, _), row in zip(estimates, fold.test, strict=True):
                hits[fold.schedule, panel] += int(.7 <= 10**p / row["train_tokens"] <= 1.3)
    assert [hits["full", p] for p in PANELS] == [47, 32, 47]
    assert [hits["restricted", p] for p in PANELS] == [40, 3, 30]
    assert [hits["late", p] for p in PANELS] == [47, 43, 47]


@pytest.mark.parametrize("constrained", [False, True])
def test_inverse_curve_and_failures(constrained, monkeypatch):
    x = np.geomspace(1e4, 1e6, 40)
    y = 1.3 + 24 * x ** -.25
    fit = fit_power(x, y, constrained)
    assert fit["fit_status"] == "ok"
    assert fit["alpha"] == pytest.approx(.25, abs=1e-6)
    assert invert_power(fit, 1.3 + 24 * 10**-1.75)[0] == pytest.approx(7)
    assert invert_power(fit, fit["floor"]) == (None, "impossible_inversion")
    assert fit_power(x, np.ones_like(y), constrained)["fit_status"] == "unidentifiable"
    assert fit_power(x[:2], y[:2], constrained)["fit_status"] == "unidentifiable"
    monkeypatch.setattr(learning_curves, "minimize_scalar", lambda *a, **k: SimpleNamespace(success=False))
    assert fit_power(x, y, constrained)["fit_status"] == "fit_failed"


def test_power_fit_invariant_to_held_out_losses(folds):
    fold = folds[0][0]
    for method in ("power", "power_constrained"):
        fit, _ = predict(fold.train, fold.test, method, "loss")
        changed, _ = predict(fold.train, [{"validation_nll": .001}], method, "loss")
        assert fit == changed


def test_coverage_and_paired_trajectory_weighting():
    assert [ratio_bin(r) for r in (1.25, 1.5, 2, 3, 3.01)] == [
        "(1,1.25]", "(1.25,1.5]", "(1.5,2]", "(2,3]", ">3"]
    missing = {"status": "unidentifiable", "target": "z"}
    assert score([missing])["conditional_log10_mae"] is None
    rows = []
    for i, target in enumerate(["a", "a", "a", "b"]):
        for schedule in ("restricted", "late"):
            rows.append(dict(target=target, protocol="diagnostic", schedule=schedule, step=i,
                             tokens=i + 1, size="1m", method="ridge", signals="loss", checkpoint_id=i,
                             signed_log10_error=float(target == "a" and schedule == "restricted"),
                             within_30=1, status="ok"))
    assert paired(rows)[0]["estimate"] == .5
    assert score([missing, rows[0]])["coverage"] == .5


def test_observed_gap_support_and_planning_units():
    rows = archive()
    targets, gaps = proximity(rows)
    assert len(targets) == 225 * 3
    by_id = {r["checkpoint_id"]: r for r in rows}
    for r in targets:
        closest = by_id[r["nearest_id"]]
        assert closest["trajectory"] != r["trajectory"]
        assert closest["size"] == by_id[r["checkpoint_id"]]["size"]
    assert [r["n"] for r in gaps if r["signals"] == "loss"] == [0, 98, 98, 23, 6, 0, 0]
    blocks, power = simulate_power(read_csv(Path("results/temporal-generalization/predictions.csv")))
    assert len(blocks) == 5
    assert all(r["test_trajectories"] == 3 * r["seed_blocks"] for r in power)
    assert all(.015 < r["probability_positive_lower_bound"] < .035
               for r in power if r["assumed_gain"] == 0)
