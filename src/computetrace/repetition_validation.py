"""Recheck the fixed-budget endpoints on disjoint TinyStories validation blocks."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer
import torch

from .controlled_data import encode_prefix, sha256_file
from .overlap import matches
from .repetition_extension_analysis import PASSES, SEEDS, STEPS, load_panel
from .rescore import DATA, ROOT, measure, validation_masks
from .study import read_csv, write_csv, write_json
from .temporal_generalization import archive, predict

EXT = Path("results/repetition-extension-data")
BLOCKS = range(5)
TARGETS = 16384
MASKS = ("full", "exclude_windows")


def blocks(ids, eos, length=TARGETS + 1):
    """Skip the unfinished story at the end of each block."""
    start = 0
    for block in BLOCKS:
        if start + length > len(ids) or ids[start] != eos:
            raise ValueError("Incomplete block or invalid story boundary")
        yield block, start, ids[start:start + length]
        start += length
        while start < len(ids) and ids[start] != eos:
            start += 1


def verified_inputs(shard):
    corpus = json.loads((ROOT / "corpus.json").read_bytes())
    streams = json.loads((EXT / "launch.json").read_bytes())["streams"]
    paths = {DATA / "tokenizer.json": corpus["tokenizer_sha256"], shard: corpus["validation_shard_sha256"],
             DATA / "train.npy": corpus["train_sha256"], DATA / "validation.npy": corpus["validation_sha256"]}
    repeated = {k: Path("cache/repetition-extension/streams") / str(k) / "train.npy" for k in PASSES}
    paths.update({p: streams[str(k)] for k, p in repeated.items()})
    for path, digest in paths.items():
        if sha256_file(path) != digest:
            raise ValueError(f"Unverified input {path}")
    tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    ids, _ = encode_prefix(shard, tokenizer, 120000)
    if not np.array_equal(ids[:TARGETS + 1], np.load(DATA / "validation.npy")):
        raise ValueError("Cannot reproduce original validation block")
    training = [np.load(p, mmap_mode="r") for p in (DATA / "train.npy", *repeated.values())]
    return blocks(ids, tokenizer.token_to_id("<eos>")), training


def collect(shard, train, test):
    samples, streams = verified_inputs(shard)
    roots = {r["trajectory"]: Path("cache/controlled-main") for r in train}
    roots.update({r["trajectory"]: Path("cache") / ("repetition-" + r["collection"]) / "runs" for r in test})
    streams[0] = streams[0][:max(r["train_tokens"] for r in train) + 1]
    losses = []
    for block, start, ids in samples:
        print(f"Validation block {block} at {start}", flush=True)
        spans = (s for stream in streams for s in matches(stream, ids))
        masks = validation_masks(spans, len(ids))
        selected = {name: masks[name] for name in MASKS}
        retained = int(selected["exclude_windows"].sum())
        if not retained:
            raise ValueError("Empty overlap mask")
        for r in measure(train + test, selected, ids, roots=roots):
            losses.append(dict(block=block, start=start, retained=retained, **r))
    return losses


def reference_fraction(passes):
    """Muennighoff et al. v5, Eq. 5 and p. 23. External data term only."""
    scale = 15.387756
    return (1 - scale * math.expm1(-(passes - 1) / scale)) / passes


def validated_index(rows, losses):
    original = {r["checkpoint_id"]: float(r["validation_nll"]) for r in rows}
    expected = {(b, cid) for cid in original for b in BLOCKS}
    index = {(int(r["block"]), r["checkpoint_id"]): r for r in losses}
    if len(original) != len(rows) or len(index) != len(losses) or set(index) != expected:
        raise ValueError("Missing or repeated checkpoint or block")
    layout = {}
    for (block, cid), row in index.items():
        if float(row["archived"]) != original[cid] or any(
                not math.isfinite(float(row[k])) or float(row[k]) <= 0 for k in MASKS):
            raise ValueError("Invalid measurement")
        start, retained = int(row["start"]), int(row["retained"])
        if (not 0 < retained <= TARGETS or retained % 128
                or layout.setdefault(block, (start, retained)) != (start, retained)):
            raise ValueError("Inconsistent block or mask")
    if layout[0][0] != 0 or any(layout[b][0] <= layout[b-1][0] + TARGETS for b in BLOCKS if b):
        raise ValueError("Overlapping or misplaced validation blocks")
    return index, layout


def paired_results(train, test, label, mask, targets):
    estimates = {}
    for panel in ("loss", "loss+weights"):
        _, values = predict(train, test, "ridge", panel)
        if any(status != "ok" or not math.isfinite(value) for value, status in values):
            raise ValueError("Invalid Ridge estimate")
        estimates[panel] = [value for value, _ in values]
    keyed = {(r["seed"], r["passes"]): i for i, r in enumerate(test)}
    for k in PASSES[1:]:
        for seed in SEEDS:
            i, j = keyed[seed, k], keyed[seed, 1]
            yield dict(sample=label, mask=mask, targets=targets, passes=k, seed=seed,
                       nll_delta=test[i]["validation_nll"] - test[j]["validation_nll"],
                       loss_log10_delta=estimates["loss"][i] - estimates["loss"][j],
                       combined_log10_delta=estimates["loss+weights"][i] - estimates["loss+weights"][j])


def analyze(train, test, losses, output):
    index, layout = validated_index(train + test, losses)
    pairs, summary = [], []
    samples = {f"block_{b}": [b] for b in BLOCKS}
    samples["additional"] = list(BLOCKS)[1:]
    for label, group in samples.items():
        for mask in MASKS:
            weights = {b: TARGETS if mask == "full" else layout[b][1] for b in group}
            total = sum(weights.values())
            rescored = []
            for row in train + test:
                loss = sum(n * float(index[b, row["checkpoint_id"]][mask]) for b, n in weights.items()) / total
                rescored.append(row | {"validation_nll": loss})
            split = len(train)
            current = list(paired_results(rescored[:split], rescored[split:], label, mask, total))
            pairs.extend(current)
            for k in PASSES[1:]:
                subset = [p for p in current if p["passes"] == k]
                summary.append(dict(sample=label, mask=mask, targets=total, passes=k,
                                    source_fraction=1 / k, external_data_fraction=reference_fraction(k),
                                    mean_nll_delta=mean(p["nll_delta"] for p in subset),
                                    lower_nll=sum(p["nll_delta"] < 0 for p in subset),
                                    loss_ratio=10**mean(p["loss_log10_delta"] for p in subset),
                                    combined_ratio=10**mean(p["combined_log10_delta"] for p in subset),
                                    higher_combined=sum(p["combined_log10_delta"] > 0 for p in subset)))
    write_csv(output / "pairs.csv", pairs)
    write_csv(output / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--validation-shard", type=Path)
    source.add_argument("--losses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train = [r for r in archive() if r["size"] == "1m"]
    test = [r for r in load_panel(EXT) if r["step"] == STEPS[-1]]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        losses = read_csv(args.losses) if args.losses else collect(args.validation_shard, train, test)
        write_csv(args.output / "losses.csv", losses)
        analyze(train, test, losses, args.output)
    write_json(args.output / "run.json", {
        "status": "EXPLORATORY", "mode": "replay" if args.losses else "CPU FP32",
        "torch": str(torch.__version__), "threads": 2, "calibration": len(train), "endpoints": len(test),
        "losses_sha256": sha256_file(args.output / "losses.csv"),
        "validation_shard_sha256": json.loads((ROOT / "corpus.json").read_bytes())["validation_shard_sha256"],
    })


if __name__ == "__main__":
    main()
