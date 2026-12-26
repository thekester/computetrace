"""Run the frozen prospective replication of a learning-rate weight-profile near-match."""

import argparse
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from .controlled import configuration, run_training
from .controlled_data import sha256_file
from .features import weight_features
from .study import write_csv, write_json

BRANCH = "research/lr-near-match-preregistration"
SEEDS = tuple(range(31001, 31013))
ARMS = (("control", 13, 3e-4), ("lr-low", 30, 1.5e-4))
SCALES = {
    "weight_rms": 9.449750432224849e-05,
    "weight_layer_rms_cv": 0.0003654041085906544,
    "weight_last_first_rms": 0.0013935005261810382,
    "weight_near_zero": 0.00013684811070747876,
    "weight_skew": 0.0005749134919172943,
    "weight_kurtosis": 0.002682546183956589,
}
PARENT_HASHES = {
    "train.npy": "d6ace8c103cf25c36e8be88e2332887f3dab170c495b922cd3e3dd91c5d0a2e7",
    "validation.npy": "323b66cf2994cca2252c6fa4b4ebc3f6a8a1c0debf81ebf4085456ef287ef0a4",
    "tokenizer.json": "18fa0da190f577fece7d8afff45e817add5343f5416e98859974dcbd61d5685e",
}


def decision(matches: int, n: int) -> dict:
    interval = binomtest(matches, n).proportion_ci(confidence_level=0.95, method="exact")
    classification = "INCONCLUSIVE"
    if interval.low > .25:
        classification = "REPLICATED"
    if interval.high < .25:
        classification = "CONTRADICTED"
    return {"successes": matches, "seed_blocks": n, "proportion": matches / n,
            "ci_low": interval.low, "ci_high": interval.high, "threshold": .25,
            "classification": classification}


def protocol_receipt(path: Path) -> dict:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if (status or receipt["commit"] != head or receipt["branch"] != BRANCH
            or receipt["repository"] != "thekester/computetrace"):
        raise ValueError("Run the observation receipt's published protocol commit in a clean checkout")
    observed = datetime.fromisoformat(receipt["remote_observed_at_utc"])
    if observed.tzinfo is None or observed > datetime.now(timezone.utc):
        raise ValueError("The publication receipt must give an earlier observation time with a timezone")
    return receipt


def run(data: Path, cache: Path, output: Path, receipt: dict) -> None:
    if output.exists():
        raise ValueError(f"Use a fresh results directory: {output}")
    for name, digest in PARENT_HASHES.items():
        if sha256_file(data / name) != digest:
            raise ValueError(f"The pinned input differs: {name}")
    started = datetime.now(timezone.utc).isoformat()
    timer = time.perf_counter()
    corpus = json.loads((data / "corpus.json").read_text(encoding="utf-8"))
    parent = np.load(data / "train.npy", mmap_mode="r", allow_pickle=False)
    validation = np.load(data / "validation.npy", allow_pickle=False)
    pairs = []
    for index, seed in enumerate(SEEDS):
        offset = 1_000_000 + 147_456 * index
        seed_data = cache / "data" / str(seed)
        seed_data.mkdir(parents=True, exist_ok=True)
        np.save(seed_data / "train.npy", parent[offset:offset + 122_881], allow_pickle=False)
        np.save(seed_data / "validation.npy", validation, allow_pickle=False)
        slice_hash = sha256_file(seed_data / "train.npy")
        write_json(seed_data / "corpus.json", corpus | {
            "train_sha256": slice_hash, "tokenizer_sha256": PARENT_HASHES["tokenizer.json"],
            "validation_sha256": PARENT_HASHES["validation.npy"], "vocab_size": 1024,
        })
        measured, snapshots = {}, {}
        for arm, step, rate in ARMS:
            run_id = f"lr-replication-{seed}-{arm}"
            runs = cache / "training"
            run_training(configuration(run_id, "1m", seed, step, [step], arm, lr=rate), seed_data, runs, "cpu", 4)
            manifest = json.loads((runs / run_id / "ground_truth.json").read_text(encoding="utf-8"))
            snapshot, = manifest["checkpoints"]
            path = runs / run_id / snapshot["file"]
            if snapshot["tokens_seen"] != step * 4096 or sha256_file(path) != snapshot["weights_hash"]:
                raise ValueError(f"Unexpected training output for {run_id}")
            measured[arm], _ = weight_features(path)
            snapshots[arm] = snapshot
        shifts = {name: (measured["lr-low"][name] - measured["control"][name]) / scale for name, scale in SCALES.items()}
        if not all(math.isfinite(value) for value in shifts.values()):
            raise ValueError(f"Nonfinite feature difference for {seed}")
        maximum = max(map(abs, shifts.values()))
        pairs.append({"seed": seed, "input_offset": offset, "train_slice_sha256": slice_hash,
                      "control_tokens": snapshots["control"]["tokens_seen"], "low_lr_tokens": snapshots["lr-low"]["tokens_seen"],
                      "control_weights_sha256": snapshots["control"]["weights_hash"], "low_lr_weights_sha256": snapshots["lr-low"]["weights_hash"],
                      "control_validation_nll": snapshots["control"]["validation_loss"], "low_lr_validation_nll": snapshots["lr-low"]["validation_loss"],
                      "max_abs_delta_z": maximum, "within_band": maximum <= .5}
                     | {f"delta_z_{name}": value for name, value in shifts.items()})
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "paired_seeds.csv", pairs)
    write_json(output / "decision.json", decision(sum(row["within_band"] for row in pairs), len(pairs)))
    write_json(output / "run.json", {"protocol_commit": receipt["commit"], "publication_receipt": receipt,
                                    "started_at_utc": started, "elapsed_seconds": round(time.perf_counter() - timer, 3),
                                    "excluded_pairs": 0, "pytorch": str(torch.__version__), "input_sha256": PARENT_HASHES})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache/lr-replication"))
    parser.add_argument("--output", type=Path, default=Path("results/lr-replication"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, protocol_receipt(args.receipt))


if __name__ == "__main__":
    main()
