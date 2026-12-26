"""Exact contiguous token overlap between the historical TinyStories train and validation prefixes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from .controlled_data import sha256_file
from .study import read_csv, write_csv, write_json

MIN_SPAN = 16


def candidate_buckets(ids, width):
    """Cheap filter for equality. Every candidate is checked token by token."""
    size = len(ids) - width + 1
    codes = np.zeros(size, dtype=np.uint32)
    for offset in range(width):
        codes *= 1031
        codes += ids[offset:offset + size]
    return codes % (1 << 22)


def matches(train, validation, width=MIN_SPAN, chunk_size=250_000):
    """Yield maximal exact matches, including ones across chunk or context boundaries."""
    if width <= 0 or chunk_size <= 0 or min(len(train), len(validation)) < width:
        raise ValueError("Invalid comparison window")
    lookup = defaultdict(list)
    possible = np.zeros(1 << 22, dtype=bool)
    for pos, bucket in enumerate(candidate_buckets(validation, width)):
        possible[bucket] = True
        lookup[bucket].append(pos)
    for offset in range(0, len(train) - width + 1, chunk_size):
        block = candidate_buckets(train[offset:offset + chunk_size + width - 1], width)
        for index in np.flatnonzero(possible[block]):
            i = offset + int(index)
            for j in lookup[block[index]]:
                if i and j and train[i - 1] == validation[j - 1]:
                    continue
                if not np.array_equal(train[i:i + width], validation[j:j + width]):
                    continue
                length = width
                while (i + length < len(train) and j + length < len(validation)
                       and train[i + length] == validation[j + length]):
                    length += 1
                yield {"train_start": i, "validation_start": j, "length": length}


def coverage(spans, train_length, validation_length, threshold):
    """Restrict matches to an actually consumed prefix and count each validation target once."""
    covered = np.zeros(validation_length, dtype=bool)
    windows = np.zeros(validation_length - threshold + 1, dtype=bool)
    for span in spans:
        n = min(train_length - span["train_start"], span["length"])
        if n >= threshold:
            j = span["validation_start"]
            covered[j:j+n] = True
            windows[j:j+n-threshold+1] = True
    return {"minimum_tokens": threshold, "matched_validation_windows": int(windows.sum()),
            "validation_windows": len(windows), "covered_targets": int(covered[1:].sum()),
            "validation_targets": validation_length - 1}


def story_summary(spans, train, validation, eos, thresholds):
    """Split aligned matches on document separators. Exclude the last possibly truncated story."""
    def complete(stream):
        boundaries = np.flatnonzero(stream == eos)
        return [stream[i+1:j].tobytes() for i, j in zip(boundaries, boundaries[1:]) if j > i + 1]

    documents = complete(validation)
    training = set(complete(train))
    fragments = []
    for row in spans:
        j, n = row["validation_start"], row["length"]
        left = 0
        for right in [*np.flatnonzero(validation[j:j+n] == eos).tolist(), n]:
            if right - left >= MIN_SPAN:
                fragments.append(dict(train_start=row["train_start"]+left, validation_start=j+left, length=right-left))
            left = right + 1
    return {"complete_validation_stories": len(documents),
            "identical_complete_stories": sum(d in training for d in documents),
            "longest_match_at_least_16": max((r["length"] for r in fragments), default=None),
            "coverage": [coverage(fragments, len(train), len(validation), n) for n in thresholds]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("cache/controlled-data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    root = Path("results/controlled-history")
    corpus = json.loads((root / "corpus.json").read_text(encoding="utf-8"))
    truth = read_csv(root / "ground_truth.csv")
    runs = read_csv(root / "run_summary.csv")
    paths = (args.data / "train.npy", args.data / "validation.npy")
    for path in paths:
        digest = sha256_file(path)
        key = "token_stream_sha256" if path.stem == "train" else "validation_token_stream_sha256"
        if digest != corpus[f"{path.stem}_sha256"] or {row[key] for row in truth} != {digest}:
            raise ValueError("Token stream differs from the archived measurement")
    train, validation = [np.load(p, allow_pickle=False, mmap_mode="r") for p in paths]
    totals = {int(r["tokens_seen"]) for r in runs}
    if len(totals) != 1 or len(truth) != 225 or len(runs) != 15:
        raise ValueError("Expected the complete historical cohort with a common training prefix")
    limit = totals.pop() + 1
    if len(train) < limit or len(validation) != 16385 or max(int(r["tokens_seen"]) for r in truth) >= limit:
        raise ValueError("Inconsistent historical token lengths")
    spans = list(matches(train[:limit], validation))
    thresholds = (16, 32, 64, 128)
    scores = [coverage(spans, limit, len(validation), n) for n in thresholds]
    tokenizer = args.data / "tokenizer.json"
    if sha256_file(tokenizer) != corpus["tokenizer_sha256"]:
        raise ValueError("Unexpected tokenizer")
    eos = Tokenizer.from_file(str(tokenizer)).token_to_id("<eos>")
    by_story = story_summary(spans, train[:limit], validation, eos, thresholds)
    checkpoints = [{key: r[key] for key in ("trajectory", "ref", "tokens_seen")}
                   | coverage(spans, int(r["tokens_seen"]) + 1, len(validation), n)
                   for r in truth for n in thresholds]
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "spans.csv", spans, ["train_start", "validation_start", "length"])
    write_csv(args.output / "checkpoints.csv", checkpoints)
    write_json(args.output / "report.json", {"status": "EXPLORATORY", "training_stream_positions": limit,
               "maximal_match_pairs": len(spans), "longest_match_at_least_16": max((s["length"] for s in spans), default=None),
               "coverage": scores, "within_story": by_story, "inputs": {p.as_posix(): sha256_file(p) for p in (
                   *paths, tokenizer, root / "corpus.json", root / "ground_truth.csv", root / "run_summary.csv")},
               "seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    main()
