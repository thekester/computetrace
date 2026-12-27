"""Launch the isolated one-versus-ten-pass TinyStories pilot."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .study import require_fresh_output, write_json

PLAN = Path("configs/repetition.json")
DIGEST = "86c722c9c2a3c0cc3a756e7762bf9cfe481d33b5166c9d0f198ab781d4480ed2"
ARCHIVE = Path("results/controlled-history")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_plan(path=PLAN, digest=DIGEST):
    if sha(path) != digest:
        raise ValueError("Repetition manifest changed")
    plan = json.loads(path.read_bytes())
    for name, digest in plan["input_sha256"].items():
        if sha(Path(name)) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    return plan


def repeat_targets(ids, positions, passes):
    if ids.ndim != 1 or positions < 1 or passes < 1 or len(ids) <= positions:
        raise ValueError("Invalid source prefix or pass count")
    return np.concatenate((ids[:1], np.tile(ids[1:positions + 1], passes)))


def prepare(data, root, plan, *, resume=False):
    corpus = json.loads((ARCHIVE / "corpus.json").read_bytes())
    for name, field in (("train.npy", "train_sha256"), ("validation.npy", "validation_sha256"),
                        ("tokenizer.json", "tokenizer_sha256")):
        if sha(data / name) != corpus[field]:
            raise ValueError(f"Wrong TinyStories input: {name}")
    ids = np.load(data / "train.npy", allow_pickle=False)
    streams = {}
    for run in plan["schedules"]:
        passes = run["passes"]
        if passes in streams:
            continue
        path = root / "streams" / str(passes)
        stream = repeat_targets(ids, run["source_positions"], passes)
        if stream.size != run["max_steps"] * plan["tokens_per_step"] + 1:
            raise ValueError("Unequal presentation budget")
        if resume:
            saved = np.load(path / "train.npy", allow_pickle=False)
            if not np.array_equal(saved, stream) or saved.dtype != stream.dtype:
                raise ValueError("Saved repetition targets changed")
            for name in ("validation.npy", "tokenizer.json"):
                if sha(path / name) != sha(data / name):
                    raise ValueError(f"Saved input changed: {name}")
        else:
            path.mkdir(parents=True)
            np.save(path / "train.npy", stream, allow_pickle=False)
            for name in ("validation.npy", "tokenizer.json"):
                (path / name).write_bytes((data / name).read_bytes())
        streams[passes] = sha(path / "train.npy")
        metadata = corpus | {
            "train_sha256": streams[passes], "training_token_stream_length": int(stream.size),
            "source_train_sha256": corpus["train_sha256"], "passes": passes,
            "source_positions": run["source_positions"],
        }
        if resume:
            if json.loads((path / "corpus.json").read_bytes()) != metadata:
                raise ValueError("Saved stream metadata changed")
        else:
            write_json(path / "corpus.json", metadata)
    return streams


def main(path=PLAN, digest=DIGEST):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("cache/controlled-data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    plan = frozen_plan(path, digest)
    root = args.output
    if not args.resume:
        require_fresh_output(root)
    record = root / "launch.json"
    if args.resume and json.loads(record.read_bytes())["manifest"] != digest:
        raise ValueError("Unrecognized run directory")
    streams = prepare(args.data, root, plan, resume=args.resume)
    if args.resume:
        if json.loads(record.read_bytes())["streams"] != {str(k): v for k, v in streams.items()}:
            raise ValueError("Saved input digests changed")
    else:
        write_json(record, {"manifest": digest, "streams": streams, "created_utc": datetime.now(timezone.utc).isoformat()})
    if args.check_only:
        print(streams)
        return
    import torch
    from .controlled import run_training

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("This pilot requires BF16 CUDA")
    torch.set_num_threads(plan["cpu_threads"])
    for run in plan["schedules"]:
        path = root / "streams" / str(run["passes"])
        run_training(run, path, root / "runs", plan["device"], plan["cpu_threads"])


if __name__ == "__main__":
    main()
