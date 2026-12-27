import json
from pathlib import Path

import numpy as np
import pytest

from computetrace.repetition import frozen_plan, repeat_targets
from computetrace.repetition_analysis import score_pilot, verified_rows
from computetrace.study import read_csv, write_csv

DATA = Path("results/repetition-data")


def test_fixed_presentations_and_repeated_targets():
    ids = np.arange(13)
    np.testing.assert_array_equal(repeat_targets(ids, 12, 1), ids)
    np.testing.assert_array_equal(repeat_targets(ids, 4, 3), [0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        repeat_targets(ids, 13, 1)
    runs = frozen_plan()["schedules"]
    assert {r["max_steps"] * 4096 for r in runs} == {9994240}
    assert {r["source_positions"] * r["passes"] for r in runs} == {9994240}
    reserved = json.loads(Path("configs/paired-irregular-grid.json").read_bytes())
    seeds = {r["seed"] for r in runs}
    assert not seeds.intersection(r["seed"] for r in reserved["full"])
    assert len(seeds) == 3
    for seed in seeds:
        assert sorted(r["passes"] for r in runs if r["seed"] == seed) == [1, 10]


def test_repetition_archive_and_replay(tmp_path):
    score_pilot(DATA, tmp_path)
    predictions = read_csv(tmp_path / "predictions.csv")
    assert len(predictions) == 144
    for r in predictions:
        assert int(r["source_positions"]) == min(int(r["train_tokens"]), 9994240 // int(r["passes"]))
    pairs = read_csv(tmp_path / "pairs.csv")
    assert len(pairs) == 72
    for r in pairs:
        if int(r["step"]) <= 244:
            assert float(r["log10_difference"]) == pytest.approx(0, abs=1e-10)
    with pytest.raises(ValueError, match="fresh"):
        score_pilot(DATA, tmp_path)


def test_wrong_actual_stream_is_rejected(tmp_path):
    for name in ("features.csv", "launch.json"):
        (tmp_path / name).write_bytes((DATA / name).read_bytes())
    truth = read_csv(DATA / "ground_truth.csv")
    truth[0]["token_stream_sha256"] = truth[-1]["token_stream_sha256"]
    write_csv(tmp_path / "ground_truth.csv", truth)
    with pytest.raises(ValueError, match="token_stream"):
        verified_rows(tmp_path, frozen_plan())
