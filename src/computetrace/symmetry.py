"""Exploratory hidden-unit relabeling audit on archived local decoder checkpoints."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from .analysis import WEIGHTS, Fold, fit_predict, make_grid_folds
from .controlled import Decoder
from .controlled_data import sha256_file
from .features import NEAR_ZERO, tensor_statistics
from .grid import controlled_rows
from .grid_reporting import checkpoint_key, error_columns, paired_summary, score_group
from .study import read_csv, write_csv, write_json
from .transition import streaming_moments

SEED = 817
PANELS = {"weights": WEIGHTS, "loss+weights": ("validation_nll", *WEIGHTS)}


@torch.no_grad()
def permute_mlp(model, seed):
    generator = torch.Generator().manual_seed(seed)
    for block in model.blocks:
        order = torch.randperm(block.mlp_in.out_features, generator=generator)
        block.mlp_in.weight.copy_(block.mlp_in.weight[order])
        block.mlp_out.weight.copy_(block.mlp_out.weight[:, order])


def summaries(model):
    rng = np.random.default_rng(433)
    layer_rms = defaultdict(list)
    sample, exact = [], []
    for name, tensor in sorted(model.named_parameters()):
        if not name.startswith("blocks.") or tensor.ndim != 2:
            continue
        flat = tensor.detach().reshape(-1)
        stats = tensor_statistics(flat, rng)
        moments = streaming_moments(flat)
        layer_rms[int(name.split(".")[1])].append(stats["rms"])
        sample.append([stats[key] for key in ("near_zero", "skew", "kurtosis")])
        exact.append([np.mean(np.abs(flat.double().numpy()) < NEAR_ZERO),
                      moments["exact_skew"], moments["exact_kurtosis"]])
    rms = [np.mean(layer_rms[i]) for i in sorted(layer_rms)]
    overall = np.mean([value for group in layer_rms.values() for value in group])
    common = [overall, np.std(rms) / overall if overall else 0., rms[-1] / rms[0] if rms[0] else 0.]
    return {kind: dict(zip(WEIGHTS, [*common, *np.mean(values, axis=0)], strict=True))
            for kind, values in (("sampled", sample), ("exact", exact))}


@torch.inference_mode()
def measure(rows, runs, inputs):
    results = []
    for index, row in enumerate(rows):
        path = runs / row["trajectory"] / f"step{int(row['step']):05d}.pt"
        if sha256_file(path) != row["weights_hash"]:
            raise ValueError(f"Unverified checkpoint {path}")
        state = torch.load(path, weights_only=True, map_location="cpu")
        vocab, width = state["embedding.weight"].shape
        depth = sum(name.endswith(".mlp_in.weight") for name in state)
        model = Decoder(vocab, width, depth, .02).eval()
        model.load_state_dict(state)
        original = summaries(model)
        np.testing.assert_allclose(list(original["sampled"].values()), [float(row[k]) for k in WEIGHTS],
                                   rtol=0, atol=1e-12)
        logits = model.double()(inputs)
        permute_mlp(model, SEED + index)
        delta = (model(inputs) - logits).abs().max().item()
        if not delta <= 1e-10:
            raise ValueError(f"Logits changed for {path}")
        moved = summaries(model.float())
        np.testing.assert_allclose(list(original["exact"].values()), list(moved["exact"].values()),
                                   rtol=0, atol=1e-12)
        results.append({"checkpoint_id": row["checkpoint_id"], "permutation_seed": SEED + index,
                        "max_abs_logit_change": delta,
                        **{f"{position}_{kind}_{name}": value
                           for position, panel in (("original", original), ("permuted", moved))
                           for kind, values in panel.items() for name, value in values.items()}})
    return results


def predict(rows, measurements):
    lookup = {r["checkpoint_id"]: r for r in measurements}

    def enrich(row, position, kind):
        data = lookup[row["checkpoint_id"]]
        return row | {name: data[f"{position}_{kind}_{name}"] for name in WEIGHTS}

    for case in make_grid_folds(rows):
        base = case.fold
        if base.protocol != "irregular_grid_holdout":
            continue
        for kind in ("sampled", "exact"):
            train = [enrich(row, "original", kind) for row in base.train]
            test = [enrich(row, pos, kind) for pos in ("original", "permuted") for row in base.test]
            fold = Fold(base.protocol, base.name, train, test)
            for panel in PANELS:
                logs, _ = fit_predict(fold, "ridge", panel, feature_panels=PANELS)
                original, moved = np.split(logs, 2)
                for target, before, after in zip(base.test, original, moved, strict=True):
                    residual = before - np.log10(int(target["train_tokens"]))
                    yield {key: target[key] for key in ("checkpoint_id", "family", "trajectory", "size", "ref", "train_tokens")} | {
                        "protocol": base.protocol, "signals": panel, "statistics": kind,
                        "original_log10_prediction": before, "permuted_log10_prediction": after,
                        "absolute_log10_change": abs(after - before), "prediction_change_factor": 10 ** abs(after - before),
                        "absolute_log10_residual": abs(residual), **error_columns(residual)}


def report(predictions, output):
    groups, pairs = defaultdict(list), {}
    for row in predictions:
        groups[row["signals"], row["statistics"]].append(row)
        pairs.setdefault((row["signals"], checkpoint_key(row)), {})[row["statistics"]] = row
    summaries = []
    for (signals, kind), group in groups.items():
        changes = [r["prediction_change_factor"] for r in group]
        summaries.append({"signals": signals, "statistics": kind, "median_change_factor": np.median(changes),
                          "max_change_factor": max(changes), "changes_over_10_percent_factor": sum(c > 1.1 for c in changes),
                          **score_group(group)})
    contrasts = []
    for (panel, _), group in pairs.items():
        a, b = group["sampled"], group["exact"]
        contrasts.append({key: a[key] for key in ("family", "trajectory", "size")} | {
            "comparison": panel, "protocol": a["protocol"], "baseline": "sampled", "candidate": "exact",
            "paired_prediction_rows": 1,
            "absolute_log10_error_reduction": a["absolute_log10_residual"] - b["absolute_log10_residual"],
            "within_30_gain": int(b["within_30"]) - int(a["within_30"]),
            "above_2x_reduction": int(a["above_2x"]) - int(b["above_2x"]),
            "above_10x_reduction": int(a["above_10x"]) - int(b["above_10x"])})
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "paired_summary.csv", list(paired_summary(contrasts, 20_000)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    torch.set_num_threads(1)
    root = Path("results/controlled-history")
    paths = [root / "features.csv", root / "ground_truth.csv", Path("cache/controlled-data/validation.npy")]
    rows = controlled_rows(*paths[:2])
    if len(rows) != 225 or {r["validation_token_stream_sha256"] for r in rows} != {sha256_file(paths[2])}:
        raise ValueError("Expected the archived TinyStories cohort and validation stream")
    inputs = torch.tensor(np.load(paths[2])[:128].astype(np.int64)).unsqueeze(0)
    with threadpool_limits(limits=1):
        observations = measure(rows, Path("cache/controlled-main"), inputs)
        write_csv(args.output / "observables.csv", observations)
        predictions = list(predict(rows, observations))
        archive = Path("results/checkpoint-grid-evaluation-irregular/predictions.csv")
        archived = {(checkpoint_key(r), r["signals"]): float(r["predicted_log10_tokens"]) for r in read_csv(archive)
                    if r["protocol"] == "irregular_grid_holdout" and r["signals"] in PANELS}
        if len(predictions) != len(rows) * 4 or len(archived) != len(rows) * 2:
            raise ValueError("Incomplete irregular cohort")
        for r in predictions:
            if r["statistics"] == "sampled":
                np.testing.assert_allclose(r["original_log10_prediction"], archived[checkpoint_key(r), r["signals"]],
                                           rtol=0, atol=1e-10)
        report(predictions, args.output)
    write_json(args.output / "run.json", {"status": "EXPLORATORY", "device": "cpu", "threads": 1,
               "input_sha256": {p.as_posix(): sha256_file(p) for p in [*paths, archive, Path(__file__)]},
               "torch": str(torch.__version__), "checkpoints": len(rows),
               "max_abs_logit_change": max(r["max_abs_logit_change"] for r in observations),
               "wall_seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    main()
