"""Fan-in and matrix-type profiles from cached weights, with an optional leading spectrum."""

import argparse
import json
import math
import time
from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from threadpoolctl import threadpool_limits

from .analysis import EXACT_WEIGHTS, LOSS, SIGNALS, WEIGHTS, make_folds, metrics, predictions_for, summarize, trajectory_macro_metrics
from .features import LAYER_PREFIX, NEAR_ZERO, SAMPLE_PER_TENSOR, open_weights, tensor_statistics
from .study import load_manifest, read_csv, write_csv, write_json
from .transition import streaming_moments


def matrix_kind(name: str) -> str:
    rules = (
        ("attention_qkv", ("query_key_value", ".qkv.", "att_proj", ".q_proj.", ".k_proj.", ".v_proj.")),
        ("attention_output", ("attention.dense", "attention_out", "attn_out", ".attn.o_proj.")),
        ("mlp_expansion", ("dense_h_to_4h", "mlp_in", "ff_proj", ".mlp.up_proj.", ".mlp.gate_proj.")),
        ("mlp_contraction", ("dense_4h_to_h", "mlp_out", ".ff_out.", ".mlp.down_proj.")),
    )
    return next((kind for kind, patterns in rules if any(token in name for token in patterns)), "other")


def leading_spectrum(tensor: torch.Tensor, seed: int = 433, rank: int = 12) -> dict:
    weights = tensor.float()
    count = min(rank, *weights.shape)
    columns = min(count + 4, *weights.shape)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    space = weights @ torch.randn(weights.shape[1], columns, generator=rng)
    for _ in range(2):
        q = torch.linalg.qr(space, mode="reduced").Q
        space = weights @ (weights.T @ q)
    q = torch.linalg.qr(space, mode="reduced").Q
    singulars = torch.linalg.svdvals(q.T @ weights)[:count].double().numpy()
    energy = singulars**2
    if energy.sum():
        p = energy[energy > 0] / energy.sum()
        entropy = float(-np.sum(p * np.log(p)))
        stable_rank = float(tensor.double().square().sum()) / energy[0]
    else:
        entropy = stable_rank = 0.0
    return {"approx_spectral_norm": float(singulars[0]), "approx_stable_rank": stable_rank,
            "leading_singular_values": json.dumps(singulars.tolist(), separators=(",", ":")),
            "leading_spectral_entropy_nats": entropy, "spectrum_rank": count}


def inspect_profile(path: Path, theoretical_std: float | None = None, spectral: bool = False):
    if theoretical_std is not None and theoretical_std <= 0:
        raise ValueError("Theoretical initialization standard deviation must be positive")
    rng, quantile_rng = np.random.default_rng(433), np.random.default_rng(611)
    matrices, by_layer, pooled = [], defaultdict(list), defaultdict(list)
    previous = {}
    with open_weights(path) as (names, read):
        for name in sorted(names):
            match = LAYER_PREFIX.search(name)
            if not match:
                continue
            tensor = read(name)
            if tensor.ndim != 2 or not tensor.is_floating_point():
                continue
            layer = int(match[2])
            kind = matrix_kind(name)
            stats = tensor_statistics(tensor, rng)
            flat = tensor.reshape(-1)
            fan_in = tensor.shape[1]
            sample_indices = quantile_rng.choice(flat.numel(), min(flat.numel(), SAMPLE_PER_TENSOR), replace=False)
            pooled[layer].append(flat[sample_indices].float().numpy())
            result = {
                "matrix": name, "layer": layer, "matrix_type": kind, "submodule": kind.split("_", 1)[0],
                "fan_in": fan_in, "fan_out": tensor.shape[0], "dtype": str(tensor.dtype).removeprefix("torch."),
                "exact_near_zero": float(np.mean(np.abs(flat.double().numpy()) < NEAR_ZERO)),
                "rms_times_sqrt_fan_in": stats["rms"] * math.sqrt(fan_in),
                "declared_theoretical_init_std": theoretical_std,
                "rms_over_theoretical_init": None if theoretical_std is None else stats["rms"] / theoretical_std,
            } | stats | streaming_moments(flat)
            if spectral:
                key = name[match.end():]
                parent = previous.get(key)
                similarity = None
                if parent and parent[0] == layer - 1 and parent[1].shape == tensor.shape:
                    similarity = float(torch.nn.functional.cosine_similarity(parent[1].float().flatten(), flat.float(), dim=0))
                previous[key] = (layer, tensor)
                result.update(leading_spectrum(tensor), previous_layer_cosine=similarity)
            matrices.append(result)
            by_layer[layer].append(result)
    if not matrices:
        raise ValueError(f"No floating-point block matrices in {path}")
    layers = []
    for layer, members in sorted(by_layer.items()):
        combined = np.concatenate(pooled[layer])
        q05, q50, q95 = np.quantile(combined, [0.05, 0.50, 0.95])
        layers.append({"layer": layer, "matrices": len(members), "quantile_sample_n": len(combined),
                       "pooled_sample_q05": q05, "pooled_sample_q50": q50, "pooled_sample_q95": q95,
                       **{name: float(np.mean([row[name] for row in members])) for name in
                          ("rms", "rms_times_sqrt_fan_in", "exact_kurtosis", "kurtosis")}})
    profiles = {f"weight_{name}": float(np.mean([row[name] for row in matrices])) for name in
                ("rms", "near_zero", "skew", "kurtosis", "exact_kurtosis", "exact_near_zero", "exact_skew",
                 "rms_times_sqrt_fan_in")}
    profiles["weight_layer_rms_cv"] = float(np.std([row["rms"] for row in layers])) / profiles["weight_rms"] if profiles["weight_rms"] else 0.0
    profiles["weight_last_first_rms"] = layers[-1]["rms"] / layers[0]["rms"] if layers[0]["rms"] else 0.0
    profiles.update({f"weight_layer_{name}": float(np.mean([row[f"pooled_sample_{name}"] for row in layers]))
                     for name in ("q05", "q50", "q95")})
    if spectral:
        profiles["weight_approx_stable_rank"] = float(np.mean([row["approx_stable_rank"] for row in matrices]))
    groups = defaultdict(list)
    for row in matrices:
        groups[("type", row["matrix_type"])].append(row)
        if row["submodule"] in {"attention", "mlp"}:
            groups[("submodule", row["submodule"])].append(row)
    types = []
    for (level, name), members in groups.items():
        values = {key: float(np.mean([row[key] for row in members])) for key in
                  ("rms", "rms_times_sqrt_fan_in", "exact_kurtosis", "kurtosis")}
        types.append({"level": level, "matrix_group": name, "matrices": len(members)} | values)
        profiles[f"weight_rms_{name}"] = values["rms"]
    return profiles, matrices, layers, types


def matched_size_shifts(rows):
    primary = [row for row in rows if row["role"] == "primary"]
    groups = defaultdict(list)
    sizes = defaultdict(set)
    for row in primary:
        sizes[row["family"]].add(int(row["parameters"]))
        groups[(row["family"], int(row["train_tokens"]))].append(row)
    for (family, tokens), group in sorted(groups.items()):
        parameters = {int(row["parameters"]) for row in group}
        if len(parameters) < 3 or parameters != sizes[family] or len(group) != len(parameters):
            continue
        x = np.log10([int(row["parameters"]) for row in group])
        x -= x.mean()
        for feature in ("weight_rms", "weight_rms_times_sqrt_fan_in"):
            y = np.log10([float(row[feature]) for row in group])
            yield {"family": family, "tokens": tokens, "feature": feature, "sizes": len(parameters),
                   "log_rms_on_log_parameters_slope": float(np.dot(x, y - y.mean()) / np.dot(x, x)),
                   "max_min_rms_ratio": float(10 ** (y.max() - y.min()))}


def compare_profiles(features: list[dict], profiles: list[dict], output: Path):
    def key(row):
        return row["family"], row["trajectory"], row["ref"]

    recorded = {key(row): row for row in features}
    if (len(recorded) != len(features) or len(profiles) != len(features)
            or {key(row) for row in profiles} != recorded.keys()):
        raise ValueError("Profiles must match exactly one record per checkpoint")
    rows = []
    for row in profiles:
        original = recorded[key(row)]
        if original["revision"] != row["revision"] or int(original["step"]) != int(row["step"]):
            raise ValueError("Profile revision or step differs from archived features")
        np.testing.assert_allclose([float(original[name]) for name in WEIGHTS], [float(row[name]) for name in WEIGHTS],
                                   atol=1e-12, rtol=0)
        rows.append(original | {name: value for name, value in row.items() if name not in original})
    panels = SIGNALS | {
        "replace_rms_with_fan_in": LOSS + tuple("weight_rms_times_sqrt_fan_in" if k == "weight_rms" else k for k in WEIGHTS),
        "replace_rms_with_matrix_groups": LOSS + ("weight_rms_attention", "weight_rms_mlp") + WEIGHTS[1:],
        "replace_sampled_kurtosis": LOSS + tuple("weight_exact_kurtosis" if k == "weight_kurtosis" else k for k in WEIGHTS),
        "exact_weights": EXACT_WEIGHTS, "loss+exact_weights": LOSS + EXACT_WEIGHTS,
    }
    variants = [("median", "none"), *(("ridge", name) for name in (
        "loss", "weights", "loss+weights", "exact_weights", "loss+exact_weights", "replace_rms_with_fan_in",
        "replace_rms_with_matrix_groups", "replace_sampled_kurtosis"))]
    predictions, shift = [], []
    for fold in make_folds(rows):
        predictions.extend(predictions_for(fold, variants=variants, feature_panels=panels))
        if fold.protocol == "transfer_early":
            for name in ("weight_rms", "weight_rms_times_sqrt_fan_in", "weight_rms_attention", "weight_rms_mlp"):
                source = np.array([float(row[name]) for row in fold.train])
                targets = np.array([float(row[name]) for row in fold.test])
                std = source.std()
                scores = (targets - source.mean()) / (std or 1)
                shift.append({"feature": name, "train_mean": source.mean(), "train_std": std,
                              "test_min_z": scores.min(), "test_max_z": scores.max()})
    if predictions:
        write_csv(output / "predictions.csv", predictions)
        write_csv(output / "feature_comparison.csv", summarize(predictions, "scope"))
        write_csv(output / "feature_comparison_macro.csv", summarize(predictions, "scope", trajectory_macro_metrics))
    if shift:
        write_csv(output / "feature_shift.csv", shift)
    size_shifts = list(matched_size_shifts(rows))
    if size_shifts:
        write_csv(output / "matched_size_shift.csv", size_shifts)


def public_profiles(manifest, cache, output, selectors, spectral, compare):
    start = time.perf_counter()
    published = Path("results").resolve()
    if output.resolve() == published or output.resolve().is_relative_to(published / "v0.2") or (
            output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("Choose an empty output directory outside the published results")
    if compare and selectors:
        raise ValueError("Use a complete manifest to compare predictive features")
    collections = defaultdict(list)
    for checkpoint in load_manifest(manifest):
        if selectors and not any(fnmatchcase(checkpoint.label, pattern) for pattern in selectors):
            continue
        filename = "pytorch_model.bin" if checkpoint.family == "pythia-standard" else "model.safetensors"
        path = hf_hub_download(checkpoint.repo, filename, revision=checkpoint.revision,
                               cache_dir=cache / "hub", local_files_only=True, token=False)
        print(f"Profiling cached {checkpoint.label}", flush=True)
        profile, matrices, layers, types = inspect_profile(path, spectral=spectral)
        identity = {"family": checkpoint.family, "trajectory": checkpoint.trajectory, "ref": checkpoint.ref,
                    "step": checkpoint.step, "revision": checkpoint.revision}
        for name, items in (("checkpoint_profiles", [profile]), ("matrix_profiles", matrices),
                            ("layer_profiles", layers), ("matrix_groups", types)):
            collections[name].extend(identity | row for row in items)
    if not collections:
        raise ValueError("No cached checkpoint selection matched the manifest")
    for name, rows in collections.items():
        write_csv(output / f"{name}.csv", rows)
    if compare:
        compare_profiles(read_csv(compare), collections["checkpoint_profiles"], output)
    write_json(output / "run.json", {"cached_checkpoints": len(collections["checkpoint_profiles"]), "spectral": spectral,
                                    "elapsed_seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/checkpoints.csv"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results/weight-profile-reproduction"))
    parser.add_argument("--select", action="append")
    parser.add_argument("--spectral", action="store_true")
    parser.add_argument("--compare", type=Path, help="Use the full manifest to compare against existing evaluation loss")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        public_profiles(args.manifest, args.cache, args.output, args.select, args.spectral, args.compare)
