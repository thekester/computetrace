"""Theoretical FLOP conventions for fixed-size training trajectories."""

import json
import math
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from .features import LAYER_PREFIX, open_weights
from .study import read_csv, write_csv

EMBEDDINGS = {
    "pythia": ("gpt_neox.embed_in.weight", "embed_out.weight"),
    "pythia-standard": ("gpt_neox.embed_in.weight", "embed_out.weight"),
    "pythia-standard-paired": ("gpt_neox.embed_in.weight", "embed_out.weight"),
    "datadecide": ("model.transformer.wte.weight", "model.transformer.ff_out.weight"),
    "slm-tavenel": ("embed.weight", "lm_head.weight"),
}


def architecture_counts(family: str, config: dict, shapes: dict) -> dict:
    input_name, output_name = EMBEDDINGS[family]
    input_parameters = math.prod(shapes[input_name])
    tied = config.get("weight_tying", config.get("tie_word_embeddings", False))
    head_parameters = input_parameters if tied else math.prod(shapes[output_name])
    projected_parameters = sum(math.prod(shape) for name, shape in shapes.items()
                               if len(shape) == 2 and LAYER_PREFIX.search(name))
    hidden = config.get("hidden_size", config.get("d_model"))
    layers = config.get("num_hidden_layers", config.get("n_layers"))
    context = config.get("max_position_embeddings", config.get("max_sequence_length"))
    if not all((hidden, layers, context, projected_parameters)):
        raise ValueError(f"Missing architecture quantities for {family}")
    return {"input_embedding_parameters": input_parameters, "output_head_parameters": head_parameters,
            "block_projection_parameters": projected_parameters, "hidden_size": hidden,
            "blocks": layers, "context_length": context, "tied_head": tied}


def flop_conventions(parameters, tokens, arch):
    dense = 6 * (arch["block_projection_parameters"] + arch["output_head_parameters"])
    attention = 6 * arch["hidden_size"] * arch["blocks"] * (arch["context_length"] + 1)
    non_embedding = parameters - arch["input_embedding_parameters"]
    # A tied output projection executes, but its parameters have already been subtracted.
    without_vocab = non_embedding - (0 if arch["tied_head"] else arch["output_head_parameters"])
    if without_vocab < 0:
        raise ValueError("Vocabulary parameters exceed the model parameter count")
    return {
        "parameters_without_input_embeddings": non_embedding,
        "parameters_without_vocabulary": without_vocab,
        "flops_6nd_without_vocabulary": 6 * without_vocab * tokens if tokens is not None else None,
        "projection_flops_per_token": dense, "attention_flops_per_token": attention,
        "flops_6nd_all": 6 * parameters * tokens if tokens is not None else None,
        "flops_6nd_without_input_embeddings": 6 * non_embedding * tokens if tokens is not None else None,
        "flops_causal_matmul": (dense + attention) * tokens if tokens is not None else None,
    }


def read_architecture(row, cache, offline):
    options = dict(revision=row["revision"], cache_dir=cache / "hub", local_files_only=offline, token=False)
    config = json.loads(Path(hf_hub_download(row["repo"], "config.json", **options)).read_text(encoding="utf-8"))
    if row["family"] == "pythia-standard":
        path = hf_hub_download(row["repo"], "pytorch_model.bin", **options)
        with open_weights(path) as (names, read):
            shapes = {name: tuple(read(name).shape) for name in names}
    else:
        path = hf_hub_download(row["repo"], "model.safetensors", **options)
        with safe_open(path, framework="pt", device="cpu") as state:
            shapes = {name: state.get_slice(name).get_shape() for name in state.keys()}
    return architecture_counts(row["family"], config, shapes)


def compute_study(paths: list[Path], cache: Path, output: Path, offline: bool) -> None:
    shapes = {}
    results = []
    for file in paths:
        for row in read_csv(file):
            identity = {k: row[k] for k in ("family", "trajectory", "ref", "revision", "train_tokens", "role")}
            parameters = int(row["parameters"])
            key = row["repo"], parameters
            if key not in shapes:
                shapes[key] = (read_architecture(row, cache, offline), row["revision"])
            arch, inspected_revision = shapes[key]
            tokens = int(row["train_tokens"]) if row["role"] != "grown" else None
            results.append(identity | {"parameters": parameters, "architecture_revision": inspected_revision}
                           | arch | flop_conventions(parameters, tokens, arch))
    write_csv(output / "compute_references.csv", results)
