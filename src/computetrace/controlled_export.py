"""Publish separate controlled-history feature and label tables from completed local runs."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import features, matrix_profile, transition
from .analysis import WEIGHTS
from .controlled_data import sha256_file
from .study import require_fresh_output, write_csv, write_json

COLLISION_TOKEN_RATIO = 2.0
COLLISION_MAX_ABS_Z = 0.5


def export_provenance(data: Path, benchmark_roots: list[Path], output: Path) -> None:
    corpus = json.loads((data / "corpus.json").read_text(encoding="utf-8"))
    write_json(output / "corpus.json", corpus)
    rows = []
    for root in benchmark_roots:
        for path in sorted(root.glob("*/ground_truth.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            if run["plan"]["arm"] != "benchmark" or run["training"]["token_stream_sha256"] != corpus["train_sha256"]:
                raise ValueError(f"Benchmark does not match the recorded corpus: {path}")
            fields = ("device", "hardware", "cpu_threads", "precision", "torch", "tokens_seen",
                      "tokens_per_compute_second", "training_compute_seconds", "wall_clock_seconds", "source_sha256")
            rows.append({"benchmark": run["plan"]["run_id"], "parameters": run["model"]["parameter_count"]}
                        | {name: run[name] for name in fields})
    if benchmark_roots:
        write_csv(output / "benchmarks.csv", rows)


def collisions(features, truth):
    lookup = {row["checkpoint_id"]: row for row in features}
    reference = [row for row in truth if row["arm"] == "control"]
    if not reference:
        return []
    scale = np.std([[lookup[row["checkpoint_id"]][name] for name in WEIGHTS] for row in reference], axis=0)
    # A feature that is effectively constant in the control gets a fixed numerical floor.
    scale = np.maximum(scale, 1e-12)
    result = []
    for changed in truth:
        if changed["arm"] in {"control", "baseline", "benchmark"}:
            continue
        for control in reference:
            a, b = int(changed["train_tokens"]), int(control["train_tokens"])
            ratio = max(a, b) / min(a, b)
            if ratio < COLLISION_TOKEN_RATIO:
                continue
            shifts = {name: (lookup[changed["checkpoint_id"]][name] - lookup[control["checkpoint_id"]][name]) / divisor
                      for name, divisor in zip(WEIGHTS, scale, strict=True)}
            max_abs = max(abs(value) for value in shifts.values())
            result.append({"arm": changed["arm"], "treatment_checkpoint": changed["checkpoint_id"],
                           "control_checkpoint": control["checkpoint_id"], "treatment_tokens": a, "control_tokens": b,
                           "token_ratio": ratio, "max_abs_control_standardized_difference": max_abs,
                           "within_prespecified_band": max_abs <= COLLISION_MAX_ABS_Z,
                           **{f"delta_z_{name}": value for name, value in shifts.items()}})
    return result


def source_fingerprint() -> str:
    inputs = (Path(__file__), Path(features.__file__), Path(matrix_profile.__file__), Path(transition.__file__))
    return hashlib.sha256("".join(sha256_file(path) for path in inputs).encode()).hexdigest()


def export(runs: Path, output: Path, expected: int | None, corpus_path: Path | None = None) -> None:
    require_fresh_output(output, resume_work=True)
    start = time.perf_counter()
    manifests = sorted(runs.glob("*/ground_truth.json"))
    if not manifests or (expected is not None and len(manifests) != expected):
        raise ValueError(f"Expected {expected if expected is not None else 'completed'} runs in {runs}, found {len(manifests)}")
    fingerprint = source_fingerprint()
    corpus = json.loads((corpus_path / "corpus.json").read_text(encoding="utf-8")) if corpus_path else None
    tables = defaultdict(list)
    seen = set()
    for path in manifests:
        data = json.loads(path.read_text(encoding="utf-8"))
        model, training, plan = data["model"], data["training"], data["plan"]
        if corpus and (model["tokenizer_sha256"] != corpus["tokenizer_sha256"]
                       or training["token_stream_sha256"] != corpus["train_sha256"]
                       or training["validation_token_stream_sha256"] != corpus["validation_sha256"]
                       or training["corpus_sha256"] != corpus["train_shard_sha256"]):
            raise ValueError(f"Run and export corpus differ for {plan['run_id']}")
        checkpoints = data["checkpoints"]
        if data["completed_steps"] != plan["max_steps"] or [r["optimizer_steps"] for r in checkpoints] != plan["checkpoint_steps"]:
            raise ValueError(f"Run did not reach its declared schedule: {path.parent.name}")
        print(f"Exporting {plan['run_id']} ({len(checkpoints)} checkpoints)", flush=True)
        tables["run_summary"].append({
            "trajectory": plan["run_id"], "size": plan["size"], "arm": plan["arm"], "seed": model["seed"],
            "parameters": model["parameter_count"], "device": data["device"], "hardware": data["hardware"],
            "torch": data["torch"], "precision": data["precision"], "tokens_seen": data["tokens_seen"],
            "optimizer_steps": data["completed_steps"], "checkpoints": len(checkpoints),
            "learning_rate": training["learning_rate"], "weight_decay": training["weight_decay"],
            "initialization_std": model["initialization_std"], "batch_size": training["batch_size"],
            "wall_clock_seconds": data["wall_clock_seconds"], "training_compute_seconds": data["training_compute_seconds"],
            "tokens_per_compute_second": data["tokens_per_compute_second"],
            "source_sha256": data["source_sha256"], "cpu_threads": data["cpu_threads"],
        })
        for saved in checkpoints:
            if saved["checkpoint_id"] in seen or saved["revision"] != saved["weights_hash"]:
                raise ValueError("Duplicate checkpoint or inconsistent revision")
            seen.add(saved["checkpoint_id"])
            tokens, step = saved["tokens_seen"], saved["optimizer_steps"]
            if tokens != step * training["tokens_per_optimizer_step"]:
                raise ValueError(f"Unexpected token accounting in {plan['run_id']} step {step}")
            identifier = {"checkpoint_id": saved["checkpoint_id"]}
            weights = path.parent / saved["file"]
            if sha256_file(weights) != saved["weights_hash"]:
                raise ValueError(f"Checkpoint checksum mismatch: {weights}")
            cache_path = output / "work" / fingerprint / f"{saved['weights_hash']}-{model['initialization_std']}.json"
            if cache_path.is_file():
                profile, matrices, layers, matrix_groups = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                profile, matrices, layers, matrix_groups = matrix_profile.inspect_profile(weights, model["initialization_std"])
                write_json(cache_path, [profile, matrices, layers, matrix_groups])
            tables["features"].append(identifier | {"validation_nll": saved["validation_loss"]} | profile)
            tables["ground_truth"].append(identifier | {
                "family": "controlled", "trajectory": plan["run_id"], "size": plan["size"], "arm": plan["arm"],
                "role": "primary" if plan["arm"] == "baseline" else plan["arm"], "ref": f"step{step}",
                "step": step, "train_tokens": tokens, "parameters": model["parameter_count"],
                "reference_flops": saved["estimated_flops"], **model, **training,
                "width": plan["width"], "blocks": plan["blocks"],
                **{name: data.get(name) for name in ("device", "precision", "cpu_threads", "completed_steps",
                                                     "started_utc", "finished_utc", "source_sha256", "torch")},
                **{name: value for name, value in saved.items() if name not in {"checkpoint_id", "file", "validation_loss"}},
            })
            tables["matrix_profiles"].extend(identifier | row for row in matrices)
            tables["layer_profiles"].extend(identifier | row for row in layers)
            tables["matrix_groups"].extend(identifier | row for row in matrix_groups)
    for name, data in tables.items():
        write_csv(output / f"{name}.csv", data)
    screened = collisions(tables["features"], tables["ground_truth"])
    if screened:
        write_csv(output / "collision_screen.csv", screened)
    write_json(output / "export.json", {"complete_runs": len(manifests), "checkpoints": len(tables["features"]),
                                        "collision_pairs": len(screened), "token_ratio_min": COLLISION_TOKEN_RATIO,
                                        "max_abs_z_band": COLLISION_MAX_ABS_Z,
                                        "elapsed_seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("cache/controlled-main"))
    parser.add_argument("--output", type=Path, default=Path("cache/controlled-export-reproduction"))
    parser.add_argument("--expected-runs", type=int)
    parser.add_argument("--data", type=Path, default=Path("cache/controlled-data"))
    parser.add_argument("--benchmarks", type=Path, action="append", default=[])
    args = parser.parse_args()
    published = Path("results").resolve()
    if args.output.resolve() in {published, published / "v0.2"}:
        parser.error("Choose a separate output directory from the published results")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        export(args.runs, args.output, args.expected_runs, args.data)
        export_provenance(args.data, args.benchmarks, args.output)
