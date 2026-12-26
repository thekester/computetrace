import unittest
from pathlib import Path
from statistics import mean
import csv
import pytest

from computetrace.trajectory_uncertainty import CheckpointDelta, interval, load_grid_deltas


@pytest.mark.parametrize("damage", ["control", "checkpoint", "tokens"])
def test_grid_rejects_relabelled_replicates_with_unchanged_counts(tmp_path, damage):
    with Path('results/checkpoint-grid/predictions.csv').open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["comparison"] == "standard_pythia_same_size"
                and r["method"] == "ridge" and r["signals"] == "loss+weights"]
    if damage == "control":
        controls = [r for r in rows if r["protocol"] == "matched_step_control" and r["ref"] == "step1000"
                    and r["trajectory"] == "pythia-14m-seed1"]
        controls[0]["control_removed_tokens"] = controls[1]["control_removed_tokens"]
    else:
        for r in rows:
            if r["ref"] == "step1000":
                r.update({"ref": "step999"} if damage == "checkpoint" else {"tokens": "123"})
    path = tmp_path / "predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        load_grid_deltas(path)


class TrajectoryUncertaintyTests(unittest.TestCase):
    def test_trajectory_bootstrap_keeps_repeated_checkpoints_together(self):
        rows = (CheckpointDelta("p", "small", 1, "a", 0, 0), CheckpointDelta("p", "small", 1, "a", 0, 0),
                CheckpointDelta("p", "small", 2, "b", 10, 1), CheckpointDelta("p", "small", 2, "b", 10, 1))
        result = interval(rows, "log_mae_gain", "trajectory_within_size", 200)
        self.assertEqual((result["checkpoints"], result["blocks"], result["estimate"]), (4, 2, 5))
        self.assertEqual((result["ci_low"], result["ci_high"]), (0, 10))

    def test_seed_block_spans_sizes(self):
        rows = (CheckpointDelta("p", "small", 1, "a", 0, 0), CheckpointDelta("p", "large", 1, "b", 2, 0),
                CheckpointDelta("p", "small", 2, "c", 8, 1), CheckpointDelta("p", "large", 2, "d", 10, 1))
        result = interval(rows, "log_mae_gain", "seed_across_sizes", 200)
        self.assertEqual((result["blocks"], result["estimate"]), (2, 5))
        self.assertEqual((result["ci_low"], result["ci_high"]), (1, 9))

    def test_matched_controls_contribute_one_mean_per_test_checkpoint(self):
        rows = load_grid_deltas(Path('results/checkpoint-grid/predictions.csv'))
        matched = [row for row in rows if row.protocol == 'matched_control_vs_double_holdout']
        self.assertEqual(len(matched), 54)
        self.assertEqual(len({(row.trajectory, row.checkpoint) for row in matched}), 54)
        self.assertAlmostEqual(mean(row.within_30_gain for row in matched), 174 / 270 - 14 / 54)
