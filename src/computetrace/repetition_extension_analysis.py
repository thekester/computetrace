"""Paired one/two/five/ten-pass estimates from the pilot and a disjoint extension."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from threadpoolctl import threadpool_limits

from .repetition import frozen_plan, sha
from .repetition_analysis import export_pilot, verified_rows
from .repetition_extension import PLAN, DIGEST
from .study import require_fresh_output, write_csv, write_json
from .temporal_generalization import PANELS, archive, predict

PILOT = Path("results/repetition-data")
PASSES = (1, 2, 5, 10)
SEEDS = tuple(range(64101, 64106))
STEPS = (61, 122, 244, 488, 732, 1220, 1708, 2440)


def load_panel(data):
    extension = frozen_plan(PLAN, DIGEST)
    pilot = verified_rows(PILOT, frozen_plan())
    extra = verified_rows(data, extension, digest=DIGEST)
    if {r["trajectory"] for r in pilot} != set(extension["reuse"]):
        raise ValueError("Unexpected pilot trajectories")
    first = json.loads((PILOT / "launch.json").read_bytes())["streams"]
    second = json.loads((data / "launch.json").read_bytes())["streams"]
    if len(set(second.values())) != 4 or any(second[k] != v for k, v in first.items()):
        raise ValueError("Wrong or repeated streams")
    rows = [r | {"collection": batch} for batch, group in (("pilot", pilot), ("extension", extra)) for r in group]
    expected = {(seed, k, step) for seed in SEEDS for k in PASSES for step in STEPS}
    if (len(rows) != len(expected) or len({r["checkpoint_id"] for r in rows}) != len(rows)
            or {(r["seed"], r["passes"], r["step"]) for r in rows} != expected
            or any(r["source_positions"] != min(r["train_tokens"], 9994240 // r["passes"]) for r in rows)):
        raise ValueError("Missing or repeated schedule positions")
    return rows


def contrasts(predictions):
    groups = defaultdict(dict)
    for r in predictions:
        key = r["signals"], r["seed"], r["step"]
        if r["passes"] in groups[key]:
            raise ValueError("Duplicate prediction")
        groups[key][r["passes"]] = r["predicted_log10_tokens"]
    pairs, summaries = [], []
    pooled = defaultdict(list)
    for (panel, seed, step), values in sorted(groups.items()):
        if set(values) != set(PASSES):
            raise ValueError("Expected complete within-seed groups")
        cohort = "pilot_seeds" if seed <= 64103 else "fresh_seeds"
        for k in PASSES[1:]:
            delta = values[k] - values[1]
            pairs.append({"signals": panel, "step": step, "seed": seed, "cohort": cohort, "passes": k,
                          "log10_difference": delta, "ratio": 10**delta})
            for label in ("all", cohort):
                pooled[panel, step, k, label].append(delta)
    for (panel, step, k, label), deltas in sorted(pooled.items()):
        summaries.append({"signals": panel, "step": step, "passes": k, "cohort": label, "pairs": len(deltas),
                          "mean_log10_difference": mean(deltas), "geometric_ratio": 10**mean(deltas),
                          "presentation_contrast": 0., "source_contrast": math.log10(min(1., 2440 / (k * step)))})
    return pairs, summaries


def score(data, output):
    require_fresh_output(output)
    rows = load_panel(data)
    train = [r for r in archive() if r["size"] == "1m"]
    predictions = []
    for panel in PANELS:
        _, estimates = predict(train, rows, "ridge", panel)
        for r, (p, status) in zip(rows, estimates, strict=True):
            if status != "ok":
                raise ValueError("Incomplete Ridge estimates")
            keys = ("collection", "checkpoint_id", "trajectory", "seed", "passes", "step", "train_tokens",
                    "source_positions")
            predictions.append({key: r[key] for key in keys} | {
                "signals": panel, "predicted_log10_tokens": p, "predicted_tokens": 10**p,
                "presentation_error": p - math.log10(r["train_tokens"]),
                "source_error": p - math.log10(r["source_positions"])})
    pairs, summary = contrasts(predictions)
    for name, table in (("predictions", predictions), ("pairs", pairs), ("summary", summary)):
        write_csv(output / f"{name}.csv", table)
    write_json(output / "run.json", {"status": "exploratory", "manifest": DIGEST, "pilot_runs": 6,
                                    "new_runs": 14, "checkpoints": len(rows), "calibration_n": len(train),
                                    "extension_inputs": {f: sha(data / f) for f in
                                                         ("features.csv", "ground_truth.csv", "launch.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-from", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_fresh_output(args.output)
    with threadpool_limits(limits=1):
        if args.export_from:
            require_fresh_output(args.data)
            export_pilot(args.export_from, args.data, plan=frozen_plan(PLAN, DIGEST), digest=DIGEST)
        score(args.data, args.output)
