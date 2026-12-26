from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import kurtosis

from computetrace.analysis import Fold, SIGNALS, estimate, fit_predict, make_folds
from computetrace.compute import architecture_counts, flop_conventions
from computetrace.diagnostics import RidgeDiagnostics, abstention_for_fold
from computetrace.study import load_manifest, read_csv
from computetrace.transition import streaming_moments


def test_published_transfer_and_outlier_are_reproduced():
    rows = read_csv(Path("results/features.csv"))
    folds = list(make_folds(rows))
    transfer = next(fold for fold in folds if fold.protocol == "transfer_early")
    observed = np.array([int(row["train_tokens"]) for row in transfer.test])
    for signals, expected in (("loss+weights", 583.424167), ("loss+weights:without_rms", 10.12959)):
        fitted = estimate(transfer, "ridge", signals)
        assert 10**np.mean(np.abs(np.log10(fitted / observed))) == pytest.approx(expected, rel=1e-4)

    heldout = next(fold for fold in folds if fold.name == "pythia-31m")
    diagnostics = RidgeDiagnostics()
    fit_predict(heldout, "ridge", "loss+weights", diagnostics)
    outlier = next(row for row in diagnostics.outliers if row["ref"] == "step30000")
    assert outlier["predicted_over_reference"] == pytest.approx(268.82838)
    assert outlier["largest_contribution_feature"] == "weight_kurtosis"
    assert outlier["largest_log10_contribution"] == pytest.approx(2.6251227)
    rms_calibration = [row for row in diagnostics.calibration if row["feature"] == "weight_rms"]
    assert len(rms_calibration) == len(heldout.train)
    assert np.mean([row["z_score"] for row in rms_calibration]) == pytest.approx(0, abs=1e-12)


def test_clipping_and_abstention_use_calibration_support():
    name = SIGNALS["loss"][0]
    train = [{"trajectory": f"t{i // 3}", "train_tokens": 10**(i + 1), name: x}
             for i, x in enumerate(np.linspace(-1, 1, 9))]
    test = [{"trajectory": "heldout", "train_tokens": 100, name: x} for x in (0, 1, 100)]
    fold = Fold("toy", "heldout", train, test)
    clipped = estimate(fold, "ridge_clipped", "loss")
    assert clipped[1] == pytest.approx(clipped[2])

    def selected(target):
        predictions = [{"predicted_tokens": 100, "tokens": target} for _ in test]
        return [row for row in abstention_for_fold(fold, (name,), predictions, .95, "max_abs_z")
                if row["selected"]]

    original, alternate = selected(100), selected(10**9)
    assert [row["accepted"] for row in original] == [True, True, False]
    assert [row["threshold"] for row in original] == [row["threshold"] for row in alternate]
    assert original[-1]["reported_tokens"] is None


def test_streaming_moments_match_population_kurtosis():
    values = torch.tensor([100000.0, 100001.0, 100002.0, 100000.0, 100045.0], dtype=torch.float64)
    moments = streaming_moments(values, chunk_size=2)
    assert moments["exact_mean"] == pytest.approx(float(values.mean()))
    assert moments["exact_variance"] == pytest.approx(float(values.var(correction=0)))
    assert moments["exact_kurtosis"] == pytest.approx(kurtosis(values.numpy()))
    assert streaming_moments(torch.ones(7), chunk_size=2)["exact_kurtosis"] == 0


def test_standard_seed_folds_keep_size_and_trajectory_separate():
    records = [vars(row) for row in load_manifest(Path("configs/pythia-standard-seeds.csv"))]
    folds = list(make_folds(records))
    seed_folds = [fold for fold in folds if fold.protocol == "standard_seed_holdout"]
    size_folds = [fold for fold in folds if fold.protocol == "standard_size_holdout"]
    assert len(seed_folds) == 9 and len(size_folds) == 3
    for fold in folds:
        assert {row["trajectory"] for row in fold.train}.isdisjoint(row["trajectory"] for row in fold.test)
    for fold in seed_folds:
        assert len(fold.train) == 12 and len(fold.test) == 6
        assert {row["trajectory"].rsplit("-seed", 1)[0] for row in fold.train + fold.test} == {
            fold.name.rsplit("-seed", 1)[0]
        }


def test_causal_compute_counts_tied_head_as_projection():
    config = {"d_model": 4, "n_layers": 1, "max_position_embeddings": 8, "tie_word_embeddings": True}
    arch = architecture_counts("slm-tavenel", config, {"embed.weight": (16, 4), "blocks.0.attn.q.weight": (4, 4)})
    results = flop_conventions(100, 10, arch)
    assert results["flops_6nd_all"] == 6000
    assert results["flops_6nd_without_input_embeddings"] == 2160
    assert results["flops_causal_matmul"] == 6960
    assert flop_conventions(100, None, arch)["flops_causal_matmul"] is None
