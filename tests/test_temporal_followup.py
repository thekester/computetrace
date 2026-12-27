from pathlib import Path

import pytest

from computetrace.repetition import frozen_plan
from computetrace.repetition_extension import PLAN, DIGEST
from computetrace.repetition_extension_analysis import contrasts, SEEDS, PASSES
from computetrace.study import read_csv
from computetrace.temporal_generalization import archive
from computetrace.temporal_representation import OBSERVATIONS, compare, replace_statistics, trimmed_mean


def test_disjoint_extension_and_balanced_budget():
    plan = frozen_plan(PLAN, DIGEST)
    pilot = frozen_plan()
    assert plan["reuse"] == [r["run_id"] for r in pilot["schedules"]]
    cells = plan["schedules"] + pilot["schedules"]
    assert len(cells) == 20
    assert {(r["seed"], r["passes"]) for r in cells} == {(s, p) for s in SEEDS for p in PASSES}
    for r in cells:
        assert r["passes"] * r["source_positions"] == 4096 * r["max_steps"] == 9994240
        assert r["checkpoint_steps"] == pilot["schedules"][0]["checkpoint_steps"]


def test_repetition_contrasts_by_seed_and_collection():
    rows = [dict(seed=s, passes=k, step=2440, signals="loss", predicted_log10_tokens=7 - (k == 10))
            for s in SEEDS for k in PASSES]
    pairs, summaries = contrasts(rows)
    assert len(pairs) == 15
    assert {r["cohort"]: r["pairs"] for r in summaries} == {"all": 5, "fresh_seeds": 2, "pilot_seeds": 3}
    assert all(r["geometric_ratio"] == .1 and r["source_contrast"] == -1 for r in summaries if r["passes"] == 10)
    with pytest.raises(ValueError):
        contrasts(rows[:-1])
    with pytest.raises(ValueError):
        contrasts(rows + [rows[-1]])


def test_trimmed_mean_and_alignment():
    assert trimmed_mean([1000, 1, 2, 0]) == 1.5
    assert trimmed_mean([1, 2, 3, 5, 6]) == pytest.approx((.75 * 2 + 3 + .75 * 5) / 2.5)
    rows, measured = archive(), read_csv(OBSERVATIONS)
    with pytest.raises(ValueError):
        replace_statistics(rows, measured[:-1])
    moved = [dict(r) for r in measured]
    moved[0]["original_sampled_weight_rms"] = "0"
    with pytest.raises(ValueError):
        replace_statistics(rows, moved)
    estimates = compare(rows, measured)
    base = {(r["protocol"], r["schedule"], r["signals"], r["checkpoint_id"]): float(r["predicted_log10_tokens"])
            for r in read_csv(Path("results/temporal-generalization/predictions.csv")) if r["method"] == "ridge"}
    assert len(estimates) == 5 * (3 * 47 + 87 + 50)
    for r in estimates:
        if r["statistics"] != "all_entries":
            key = r["protocol"], r["schedule"], r["signals"], r["checkpoint_id"]
            assert r["predicted_log10_tokens"] == pytest.approx(base[key], abs=1e-10)
