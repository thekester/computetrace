"""Streaming moments and sampling checks around a Pythia weight transition."""

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .features import LAYER_PREFIX, SAMPLE_PER_TENSOR, open_weights
from .study import load_manifest, write_csv

SAMPLE_SEEDS = tuple(range(433, 443))


def streaming_moments(flat: torch.Tensor, chunk_size: int = 65536) -> dict:
    chunks = flat.split(chunk_size)
    count = flat.numel()
    mean = sum(float(chunk.sum(dtype=torch.float64)) for chunk in chunks) / count
    second = third = fourth = max_deviation = 0.0
    for chunk in chunks:
        delta = chunk.to(torch.float64).numpy() - mean
        squared = delta**2
        second += float(squared.sum())
        third += float((squared * delta).sum())
        fourth += float((squared**2).sum())
        max_deviation = max(max_deviation, float(np.abs(delta).max()))
    variance = second / count
    std = np.sqrt(variance)
    tails = {threshold: 0 for threshold in (5, 10, 20)}
    tail_fourth = 0.0
    if std:
        for chunk in chunks:
            delta = np.abs(chunk.to(torch.float64).numpy() - mean)
            for threshold in tails:
                tails[threshold] += int(np.count_nonzero(delta >= threshold * std))
            tail_fourth += float(np.sum(delta[delta >= 10 * std] ** 4))
    return {
        "elements": count, "exact_mean": mean, "exact_variance": variance,
        "exact_skew": third / count / std**3 if std else 0.0,
        "exact_kurtosis": fourth / count / variance**2 - 3 if variance else 0.0,
        "max_abs_centered_z": max_deviation / std if std else 0.0,
        "elements_ge_5sigma": tails[5], "elements_ge_10sigma": tails[10], "elements_ge_20sigma": tails[20],
        "fraction_fourth_moment_ge_10sigma": tail_fourth / fourth if fourth else 0.0,
    }


def sampled_kurtosis(flat: torch.Tensor, rng: np.random.Generator) -> float:
    if flat.numel() > SAMPLE_PER_TENSOR:
        indices = torch.from_numpy(rng.choice(flat.numel(), SAMPLE_PER_TENSOR, replace=False))
        values = flat[indices].to(torch.float64).numpy()
    else:
        values = flat.to(torch.float64).numpy()
    centered = values - values.mean()
    std = np.sqrt(np.mean(centered**2))
    return float(np.mean((centered / std)**4) - 3) if std else 0.0


def inspect_matrices(path: Path) -> list[dict]:
    generators = {seed: np.random.default_rng(seed) for seed in SAMPLE_SEEDS}
    matrices = []
    with open_weights(path) as (names, read):
        for name in sorted(names):
            match = LAYER_PREFIX.search(name)
            if not match:
                continue
            tensor = read(name)
            if tensor.ndim != 2 or not tensor.is_floating_point():
                continue
            flat = tensor.reshape(-1)
            group = "attention" if ".attention." in name else "mlp" if ".mlp." in name else "other"
            estimates = {f"sample_kurtosis_{seed}": sampled_kurtosis(flat, rng) for seed, rng in generators.items()}
            matrices.append({"matrix": name, "layer": int(match[2]), "group": group}
                            | streaming_moments(flat) | estimates)
    if not matrices:
        raise ValueError(f"No block matrices found in {path}")
    return matrices


def summarize_matrices(matrices: list[dict]):
    scopes = defaultdict(list)
    last_layer = max(row["layer"] for row in matrices)
    for row in matrices:
        scopes[("all", "all")].append(row)
        scopes[("all", row["group"])].append(row)
        layer = str(row["layer"])
        scopes[(layer, "all")].append(row)
        scopes[(layer, row["group"])].append(row)
        for label, index in (("first", 0), ("last", last_layer)):
            if row["layer"] == index:
                scopes[(label, "all")].append(row)
                scopes[(label, row["group"])].append(row)
    for (layer, group), members in scopes.items():
        means = [float(np.mean([row[f"sample_kurtosis_{seed}"] for row in members])) for seed in SAMPLE_SEEDS]
        count = sum(row["elements"] for row in members)
        yield {"layer": layer, "group": group, "matrices": len(members), "elements": count,
               "mean_exact_kurtosis": float(np.mean([row["exact_kurtosis"] for row in members])),
               "mean_pilot_sample_kurtosis": means[0], "sample_min": min(means),
               "sample_max": max(means), "sample_mean": float(np.mean(means)),
               "sample_std": float(np.std(means, ddof=1)),
               "max_abs_centered_z": max(row["max_abs_centered_z"] for row in members),
               **{f"elements_ge_{z}sigma": sum(row[f"elements_ge_{z}sigma"] for row in members) for z in (5, 10, 20)}}


def transition_study(manifest: Path, cache: Path, output: Path, offline: bool) -> None:
    from .plots import transition_plot

    matrices = []
    groups = []
    for checkpoint in load_manifest(manifest):
        path = hf_hub_download(checkpoint.repo, "model.safetensors", revision=checkpoint.revision,
                               cache_dir=cache / "hub", local_files_only=offline, token=False)
        print(f"Inspecting {checkpoint.label}", flush=True)
        rows = inspect_matrices(path)
        identity = asdict(checkpoint)
        matrices.extend(identity | row for row in rows)
        groups.extend(identity | row for row in summarize_matrices(rows))
    write_csv(output / "matrix_moments.csv", matrices)
    write_csv(output / "transition_groups.csv", groups)
    transition_plot(output, groups)
