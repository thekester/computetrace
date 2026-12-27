from pathlib import Path

import numpy as np
import pytest

from computetrace.repetition_validation import (
    EXT, STEPS, TARGETS, analyze, archive, blocks, load_panel, reference_fraction, validated_index,
)
from computetrace.study import read_csv

RESULT = Path("results/repetition-validation")


def test_block_starts_skip_partial_stories():
    ids = np.tile([0, 1, 2, 0, 3], 5)
    chunks = list(blocks(ids, 0, length=4))
    assert [s for _, s, _ in chunks] == [0, 5, 10, 15, 20]
    with pytest.raises(ValueError, match="Incomplete"):
        list(blocks(ids[:-2], 0, length=4))


def test_external_data_term():
    assert reference_fraction(1) == 1
    for k in (2, 5, 10):
        assert 1 / k < reference_fraction(k) < reference_fraction(k - 1)


def test_incomplete_or_inconsistent_rescoring():
    rows = [{"checkpoint_id": key, "validation_nll": 4} for key in "ab"]
    scores = [dict(checkpoint_id=k, archived=4, block=b, start=b * (TARGETS + 2),
                   retained=128, full=4, exclude_windows=4.5) for k in "ab" for b in range(5)]
    validated_index(rows, scores)
    for invalid in [scores[1:], scores + scores[:1], scores[:-1] + [scores[-1] | {"retained": 256}],
                    scores[:-1] + [scores[-1] | {"full": "nan"}]]:
        with pytest.raises(ValueError):
            validated_index(rows, invalid)


def test_replay_and_weighted_pairing(tmp_path):
    train = [r for r in archive() if r["size"] == "1m"]
    test = [r for r in load_panel(EXT) if r["step"] == STEPS[-1]]
    losses = read_csv(RESULT / "losses.csv")
    assert len(losses) == 475
    analyze(train, test, losses, tmp_path)
    pairs = read_csv(tmp_path / "pairs.csv")
    assert len(pairs) == 180
    ids = {(r["seed"], r["passes"]): r["checkpoint_id"] for r in test}

    def pooled(cid):
        subset = [r for r in losses if r["checkpoint_id"] == cid and r["block"] != "0"]
        return np.average([float(r["exclude_windows"]) for r in subset],
                          weights=[int(r["retained"]) for r in subset])

    for row in pairs:
        if row["sample"] == "additional" and row["mask"] == "exclude_windows":
            seed = int(row["seed"])
            expected = pooled(ids[seed, int(row["passes"])]) - pooled(ids[seed, 1])
            assert float(row["nll_delta"]) == pytest.approx(expected, abs=1e-12)

    expected = read_csv(RESULT / "summary.csv")
    assert len(expected) == 36
    for a, b in zip(read_csv(tmp_path / "summary.csv"), expected, strict=True):
        assert (a["sample"], a["mask"], a["passes"]) == (b["sample"], b["mask"], b["passes"])
        for key in ("targets", "mean_nll_delta", "loss_ratio", "combined_ratio", "lower_nll", "higher_combined"):
            assert float(a[key]) == pytest.approx(float(b[key]), rel=1e-10, abs=1e-12)
