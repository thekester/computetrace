import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from computetrace.analysis import SIGNALS, Fold, estimate, make_folds, metrics
from computetrace.corpora import Corpus
from computetrace.features import score_corpus, token_windows, weight_features
from computetrace.study import load_manifest


@pytest.mark.parametrize("count", [1, 255, 256, 257, 447, 448, 1000])
def test_overlapping_windows_score_each_token_once(count):
    tokens = list(range(1, count + 1))
    windows = list(token_windows(tokens, start_id=0))
    assert [token for ids, skipped in windows for token in ids[skipped + 1 :]] == tokens


def test_score_sums_nll_per_byte_and_scores_first_token():
    class Tokenizer:
        bos_token_id = 0
        eos_token_id = 0

        def __call__(self, documents, **kwargs):
            return SimpleNamespace(input_ids=[[1] * len(doc) for doc in documents])

    class UniformModel:
        def __call__(self, input_ids, **kwargs):
            return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 4))

    score = score_corpus(UniformModel(), Tokenizer(), Corpus("toy", ("x" * 513, "é"), "test"))
    assert score["tokens"] == 514
    assert score["utf8_bytes"] == 515
    assert score["cross_entropy"] == pytest.approx(math.log(4))
    assert score["bits_per_byte"] == pytest.approx(2 * 514 / 515)


def test_statistics_ignore_embeddings_and_preserve_original_dtype(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({
        "model.embed_tokens.weight": torch.full((2, 2), 500.0),
        "model.layers.0.proj.weight": torch.full((2, 2), 2.0, dtype=torch.bfloat16),
        "model.layers.1.proj.weight": torch.full((2, 2), 4.0, dtype=torch.bfloat16),
        "model.layers.1.norm.weight": torch.full((2,), 10.0),
    }, path)
    features, layers = weight_features(path)
    assert features["weight_rms"] == pytest.approx(3)
    assert features["weight_last_first_rms"] == pytest.approx(2)
    assert features["block_matrix_dtypes"] == "bfloat16"
    assert [row["frobenius"] for row in layers] == [4.0, 8.0]


def test_manifest_and_folds_keep_entire_trajectories_out():
    manifest = load_manifest(Path("configs/checkpoints.csv"))
    assert len(manifest) == 67
    assert all(row.train_tokens == 2097152 * row.step for row in manifest if row.family == "pythia")
    rows = [vars(row) for row in manifest]
    folds = list(make_folds(rows))
    for fold in folds:
        train = {(row["family"], row["trajectory"]) for row in fold.train}
        test = {(row["family"], row["trajectory"]) for row in fold.test}
        assert not train & test
    transfer = next(fold for fold in folds if fold.protocol == "transfer_early")
    assert len(transfer.train) == 28 and len(transfer.test) == 23
    assert min(row["train_tokens"] for row in transfer.train) < min(row["train_tokens"] for row in transfer.test)
    assert max(row["train_tokens"] for row in transfer.train) > max(row["train_tokens"] for row in transfer.test)


def test_estimator_cannot_use_held_out_labels_or_revision():
    batch = [dict(train_tokens=10**i, trajectory="train", wiki_bits_per_byte=8 - i) for i in range(1, 5)]
    sample = dict(wiki_bits_per_byte=5.5, trajectory="test", train_tokens=10, ref="step1")
    modified = sample | {"train_tokens": 10**10, "ref": "step143000", "step": 143000}
    before = estimate(Fold("test", "test", batch, [sample]), "ridge", "loss")
    after = estimate(Fold("test", "test", batch, [modified]), "ridge", "loss")
    np.testing.assert_array_equal(before, after)
    assert not {"ref", "revision", "train_tokens", "step", "trajectory", "family"} & set(sum(SIGNALS.values(), ()))


def test_metric_handles_constant_baselines():
    result = metrics([
        dict(tokens=100, predicted_tokens=100, trajectory="a", absolute_relative_compute_error=0.0),
        dict(tokens=200, predicted_tokens=100, trajectory="b", absolute_relative_compute_error=0.5),
    ])
    assert result["spearman"] is None
    assert result["mape_percent"] == result["compute_mape_percent"] == 25.0
    assert result["within_30_percent"] == 50.0


def test_within_30_percent_includes_the_boundaries():
    result = metrics([
        dict(tokens=100, predicted_tokens=70, trajectory="a", absolute_relative_compute_error=0.30),
        dict(tokens=100, predicted_tokens=130, trajectory="b", absolute_relative_compute_error=0.30),
    ])
    assert result["within_30_percent"] == 100.0
    assert result["log10_r2"] is None
