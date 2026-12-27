"""Re-evaluate historical local decoders on common validation masks with CPU FP32 inference."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from .analysis import WEIGHTS, make_grid_folds, predictions_for
from .controlled import BATCH, CONTEXT, Decoder
from .controlled_data import sha256_file
from .grid import controlled_rows
from .grid_reporting import checkpoint_key, error_columns, paired_row, paired_summary, score_group
from .study import read_csv, write_csv, write_json

ROOT = Path("results/controlled-history")
DATA = Path("cache/controlled-data")
PANELS = {"loss": ("validation_nll",), "loss+weights": ("validation_nll", *WEIGHTS)}


def validation_masks(spans, length, context=CONTEXT):
    """The same masks apply to every observation, independent of its training duration."""
    matched = np.zeros(length, dtype=bool)
    for row in spans:
        start, size = int(row["validation_start"]), int(row["length"])
        if start < 0 or size < 16 or start + size > length:
            raise ValueError("Invalid overlap span")
        matched[start:start+size] = True
    targets = matched[1:]
    windows = (targets | matched[:-1]).reshape(-1, context).any(axis=1)
    return {"full": np.ones_like(targets), "exclude_targets": ~targets,
            "exclude_windows": ~np.repeat(windows, context)}


@torch.inference_mode()
def measure(rows, masks, ids, *, roots=None):
    results = []
    x = torch.tensor(ids[:-1].astype(np.int64)).reshape(-1, CONTEXT)
    y = torch.tensor(ids[1:].astype(np.int64)).reshape(-1, CONTEXT)
    for index, row in enumerate(rows):
        root = Path("cache/controlled-main") if roots is None else roots[row["trajectory"]]
        path = root / row["trajectory"] / f"step{int(row['step']):05d}.pt"
        if sha256_file(path) != row["weights_hash"]:
            raise ValueError(f"Unverified checkpoint {path}")
        state = torch.load(path, weights_only=True, map_location="cpu")
        vocab, width = state["embedding.weight"].shape
        model = Decoder(vocab, width, sum(name.endswith(".mlp_in.weight") for name in state), .02).eval()
        model.load_state_dict(state)
        losses = torch.cat([F.cross_entropy(model(a).flatten(0, 1), b.flatten(), reduction="none")
                            for a, b in zip(x.split(BATCH), y.split(BATCH), strict=True)]).double().numpy()
        if not np.isfinite(losses).all():
            raise ValueError(f"Nonfinite loss for {path}")
        results.append({"checkpoint_id": row["checkpoint_id"], "archived": row["validation_nll"],
                        **{name: float(losses[mask].mean()) for name, mask in masks.items()}})
        if (index + 1) % 15 == 0:
            print(f"Scored {index+1}/{len(rows)} checkpoints", flush=True)
    return results


def compare(rows, losses, out):
    lookup = {r["checkpoint_id"]: r for r in losses}
    if len(lookup) != len(losses) or set(lookup) != {r["checkpoint_id"] for r in rows}:
        raise ValueError("Incomplete rescoring")
    if any(float(lookup[r["checkpoint_id"]]["archived"]) != float(r["validation_nll"]) for r in rows):
        raise ValueError("Archived losses disagree with the original features")
    predictions, pairs, groups = [], [], defaultdict(list)
    for name in ("archived", "full", "exclude_targets", "exclude_windows"):
        measurements = [r | {"validation_nll": lookup[r["checkpoint_id"]][name]} for r in rows]
        for case in make_grid_folds(measurements):
            fold = case.fold
            if fold.protocol not in {"irregular_grid_holdout", "size_holdout"}:
                continue
            targets = {checkpoint_key(r): r for r in fold.test}
            for p in predictions_for(fold, variants=[("ridge", signal) for signal in PANELS], feature_panels=PANELS):
                r = targets[checkpoint_key(p)]
                observation = p | {"mask": name, "size": r["size"], "step": int(r["step"])} | error_columns(p["log10_residual"])
                predictions.append(observation)
                groups[fold.protocol, p["signals"], name].append(observation)
    for (protocol, signal, name), group in groups.items():
        if len(group) != len(rows) or len({checkpoint_key(r) for r in group}) != len(rows):
            raise ValueError("Missing or repeated test cases")
        if name in {"archived", "full"}:
            continue
        for before, after in zip(groups[protocol, signal, "full"], group, strict=True):
            pairs.append(paired_row(before, after) | {"protocol": protocol, "comparison": signal,
                         "baseline": "full", "candidate": name, "paired_prediction_rows": 1})
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "summary.csv", [{"protocol": protocol, "signals": signal, "mask": name, **score_group(group)}
                                    for (protocol, signal, name), group in groups.items()])
    write_csv(out / "paired_summary.csv", list(paired_summary(pairs, 20_000)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--overlap", type=Path, help="Score local weights using the overlap audit")
    mode.add_argument("--losses", type=Path, help="Replay the paired fits from previously scored losses")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    if args.losses:
        paths = (ROOT / "features.csv", ROOT / "ground_truth.csv", args.losses)
        args.output.mkdir(parents=True, exist_ok=False)
        with threadpool_limits(limits=1):
            compare(controlled_rows(*paths[:2]), read_csv(args.losses), args.output)
        write_json(args.output / "run.json", {"status": "EXPLORATORY", "mode": "CSV replay",
                   "inputs": {p.as_posix(): sha256_file(p) for p in paths},
                   "seconds": round(time.perf_counter() - start, 3)})
        return
    torch.set_num_threads(4)
    report = json.loads((args.overlap / "report.json").read_text(encoding="utf-8"))
    paths = (ROOT / "features.csv", ROOT / "ground_truth.csv", DATA / "validation.npy", args.overlap / "spans.csv")
    if any(sha256_file(Path(p)) != digest for p, digest in report["inputs"].items()):
        raise ValueError("Overlap inputs have changed")
    rows = controlled_rows(*paths[:2])
    ids = np.load(paths[2], allow_pickle=False)
    masks = validation_masks(read_csv(paths[3]), len(ids))
    if not all(m.any() for m in masks.values()) or (~masks["exclude_targets"]).sum() != report["coverage"][0]["covered_targets"]:
        raise ValueError("Invalid validation masks")
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1, user_api="blas"):
        losses = measure(rows, masks, ids)
        write_csv(args.output / "losses.csv", losses)
        compare(rows, losses, args.output)
    write_json(args.output / "run.json", {"status": "EXPLORATORY", "torch": str(torch.__version__), "threads": 4,
               "device": "cpu", "dtype": "float32", "targets": {k: int(v.sum()) for k, v in masks.items()},
               "inputs": {p.as_posix(): sha256_file(p) for p in paths},
               "seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    main()
