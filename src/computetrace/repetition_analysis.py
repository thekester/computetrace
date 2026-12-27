"""Verify, export and score the exploratory fixed-budget repetition pilot."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .grid import controlled_rows
from .numerics import from_log10
from .repetition import ARCHIVE, DIGEST, frozen_plan, sha
from .study import require_fresh_output, write_csv, write_json
from .temporal_generalization import PANELS, archive, predict


def export_pilot(root, output, *, plan=None, digest=DIGEST):
    import torch
    from .controlled_export import export

    plan = frozen_plan() if plan is None else plan
    launch = json.loads((root / "launch.json").read_bytes())
    if launch["manifest"] != digest:
        raise ValueError("Unexpected launch manifest")
    for passes, digest in launch["streams"].items():
        if sha(root / "streams" / passes / "train.npy") != digest:
            raise ValueError("Training stream mismatch")
    torch.set_num_threads(1)
    export(root / "runs", output, len(plan["schedules"]))
    write_json(output / "launch.json", launch)


def verified_rows(data, plan, *, digest=DIGEST):
    launch = json.loads((data / "launch.json").read_bytes())
    corpus = json.loads((ARCHIVE / "corpus.json").read_bytes())
    expected_streams = {str(r["passes"]) for r in plan["schedules"]}
    if launch["manifest"] != digest or set(launch["streams"]) != expected_streams:
        raise ValueError("Unexpected launch metadata")
    schedules = {r["run_id"]: r for r in plan["schedules"]}
    expected = {(name, step) for name, run in schedules.items() for step in run["checkpoint_steps"]}
    rows = controlled_rows(data / "features.csv", data / "ground_truth.csv", require_primary=True)
    observed = {(row["trajectory"], int(row["step"])) for row in rows}
    if expected != observed or len(rows) != len(expected):
        raise ValueError("Incomplete repetition panel")
    for row in rows:
        run = schedules[row["trajectory"]]
        step = int(row["step"])
        tokens = step * plan["tokens_per_step"]
        identity = f"{run['run_id']}:{step}:{row['weights_hash']}"
        checks = {
            "checkpoint_id": hashlib.sha256(identity.encode()).hexdigest()[:20],
            "revision": row["weights_hash"], "seed": run["seed"], "size": run["size"],
            "width": run["width"], "blocks": run["blocks"], "completed_steps": run["max_steps"],
            "parameters": 936192, "tokens_seen": tokens, "optimizer_steps": step, "train_tokens": tokens,
            "token_stream_sha256": launch["streams"][str(run["passes"])],
            "validation_token_stream_sha256": corpus["validation_sha256"],
            "tokenizer_sha256": corpus["tokenizer_sha256"], "corpus_sha256": corpus["train_shard_sha256"],
            "source_sha256": plan["input_sha256"]["src/computetrace/controlled.py"],
            "learning_rate": run["lr"], "weight_decay": run["weight_decay"], "initialization_std": run["init_std"],
            "optimizer": plan["optimizer"], "gradient_clipping": plan["gradient_clipping"],
            "context": 128, "batch_size": 32, "tokens_per_optimizer_step": plan["tokens_per_step"],
            "device": plan["device"], "precision": plan["precision"], "cpu_threads": plan["cpu_threads"],
        }
        for field, value in checks.items():
            if row[field] != str(value):
                raise ValueError(f"{identity} has unexpected {field}")
        if not (datetime.fromisoformat(launch["created_utc"]) <= datetime.fromisoformat(row["started_utc"])
                < datetime.fromisoformat(row["finished_utc"])):
            raise ValueError("Inconsistent timestamps")
        if not math.isfinite(float(row["training_loss"])):
            raise ValueError("Nonfinite training loss")
        row.update(seed=run["seed"], passes=run["passes"], step=step, train_tokens=tokens,
                   source_positions=min(tokens, run["source_positions"]))
    return rows


def score_pilot(data, output):
    require_fresh_output(output)
    rows = verified_rows(data, frozen_plan())
    train = [r for r in archive() if r["size"] == "1m"]
    predictions, pairs, means = [], [], []
    for panel in PANELS:
        _, estimates = predict(train, rows, "ridge", panel)
        blocks = defaultdict(dict)
        for row, (logp, status) in zip(rows, estimates, strict=True):
            if status != "ok":
                raise ValueError("Failed repetition prediction")
            fields = ("checkpoint_id", "trajectory", "seed", "passes", "step", "train_tokens", "source_positions")
            predictions.append({k: row[k] for k in fields} | {
                "signals": panel, "predicted_log10_tokens": logp, "predicted_tokens": from_log10(logp),
                "presentation_error": logp - math.log10(row["train_tokens"]),
                "source_error": logp - math.log10(row["source_positions"]),
            })
            blocks[row["step"], row["seed"]][row["passes"]] = logp
        deltas = defaultdict(list)
        for (step, seed), values in sorted(blocks.items()):
            delta = values[10] - values[1]
            pairs.append({"signals": panel, "step": step, "seed": seed, "log10_difference": delta})
            deltas[step].append(delta)
        for step, values in deltas.items():
            means.append({"signals": panel, "step": step, "pairs": len(values),
                          "mean_log10_difference": np.mean(values), "geometric_ratio": from_log10(np.mean(values)),
                          "source_contrast": math.log10(min(1, 244 / step)), "presentation_contrast": 0.})
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "pairs.csv", pairs)
    write_csv(output / "summary.csv", means)
    write_json(output / "run.json", {"status": "exploratory", "manifest": DIGEST, "calibration_n": len(train),
                                     "inputs": {name: sha(data / name) for name in
                                                ("features.csv", "ground_truth.csv", "launch.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-from", type=Path, help="Local repetition directory with saved weights")
    parser.add_argument("--data", type=Path, required=True, help="New export directory or existing tabular inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_fresh_output(args.output)
    with threadpool_limits(limits=1):
        if args.export_from:
            require_fresh_output(args.data)
            export_pilot(args.export_from, args.data)
        score_pilot(args.data, args.output)
