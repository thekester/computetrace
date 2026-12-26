"""Frozen TinyStories design for a paired shared-versus-irregular calibration grid."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

from .analysis import Fold, GridFold, uses_shared_step_scale
from .controlled_data import TINY_STORIES_REVISION, TRAIN_SHARD, VALIDATION_SHARD
from .study import write_json

PLAN_PATH = Path("configs/paired-irregular-grid.json")
PROTOCOLS = ("paired_shared_grid", "paired_irregular_grid")
BOOTSTRAP_REPLICATES = 20_000
PRACTICAL_MARGIN = .02
STEPS = (48, 64, 80, 112, 144, 176, 208, 240, 272, 320, 416, 480)
TEST_STEPS = (80, 144, 208, 272, 320, 416)
TOKEN_STREAM_SHA256 = "d6ace8c103cf25c36e8be88e2332887f3dab170c495b922cd3e3dd91c5d0a2e7"
TOKENIZER_SHA256 = "18fa0da190f577fece7d8afff45e817add5343f5416e98859974dcbd61d5685e"
VALIDATION_SHA256 = "323b66cf2994cca2252c6fa4b4ebc3f6a8a1c0debf81ebf4085456ef287ef0a4"


def make_plan():
    # Keep the offsets deterministic and distinct across the eight trajectories of each size.
    entries = []
    for size, width, blocks, first_seed in (("1m", 128, 4, 53001), ("5m", 256, 6, 53009)):
        for index in range(8):
            seed = first_seed + index
            offset = index // 2 + 1
            irregular = [step + offset * (-1 if (index + slot) % 2 else 1) for slot, step in enumerate(STEPS)]
            entries.append({"run_id": f"paired-grid-{size}-seed{seed}", "size": size, "seed": seed,
                            "arm": "baseline", "width": width, "blocks": blocks, "max_steps": 512,
                            "checkpoint_steps": sorted([*STEPS, *irregular]), "irregular_steps": irregular,
                            "lr": .0003, "weight_decay": .01, "init_std": .02})
    return {"experiment": "paired_irregular_grid", "tokens_per_step": 4096, "context": 128, "batch_size": 32,
            "shared_steps": list(STEPS), "test_steps": list(TEST_STEPS), "full": entries,
            "optimizer": "AdamW", "gradient_clipping": 1.0, "learning_rate_schedule": "constant",
            "token_stream_sha256": TOKEN_STREAM_SHA256, "tokenizer_sha256": TOKENIZER_SHA256,
            "validation_sha256": VALIDATION_SHA256,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "practical_margin_log10_mae": PRACTICAL_MARGIN}


def paired_schedule_folds(rows, plan):
    if plan != make_plan():
        raise ValueError("The paired-grid input plan differs from the frozen design")
    members = defaultdict(dict)
    identities, snapshots = set(), set()
    provenance = set()
    for row in rows:
        step = int(row["step"])
        if not row.get("checkpoint_id") or row["checkpoint_id"] in identities:
            raise ValueError("Missing or repeated paired-grid checkpoint identity")
        digest = row.get("weights_hash")
        if not re.fullmatch("[0-9a-f]{64}", digest or "") or digest in snapshots or digest != row.get("revision"):
            raise ValueError("Missing, repeated or inconsistent paired-grid weight hash")
        # Independently reconstruct the opaque key used by the controlled trainer.
        key = sha256(f"{row['trajectory']}:{step}:{digest}".encode()).hexdigest()[:20]
        if row["checkpoint_id"] != key:
            raise ValueError("Checkpoint key does not bind this trajectory, step and weight hash")
        source, version = row.get("source_sha256"), row.get("torch")
        if not re.fullmatch("[0-9a-f]{64}", source or "") or not (version or "").strip():
            raise ValueError("Missing trainer provenance")
        provenance.add((source, version))
        if len(provenance) != 1:
            raise ValueError("Inconsistent trainer source or PyTorch version across the cohort")
        identities.add(row["checkpoint_id"])
        snapshots.add(digest)
        if step in members[row["trajectory"]]:
            raise ValueError("Duplicate optimizer step in a paired-grid trajectory")
        members[row["trajectory"]][step] = row
    entries = {item["run_id"]: item for item in plan["full"]}
    if entries.keys() != members.keys():
        raise ValueError("The paired-grid cohort differs from the frozen trajectories")
    by_size = defaultdict(list)
    for name, run in entries.items():
        checkpoints = members[name]
        if sorted(checkpoints) != run["checkpoint_steps"]:
            raise ValueError(f"Checkpoint schedule differs from the frozen plan for {name}")
        expected = {"size": run["size"], "family": "controlled", "role": "primary", "seed": run["seed"],
                    "parameter_count": {"1m": 936192, "5m": 5020160}[run["size"]],
                    "architecture": "controlled-decoder-v1", "batch_size": plan["batch_size"], "context": plan["context"],
                    "learning_rate": run["lr"], "weight_decay": run["weight_decay"], "initialization_std": run["init_std"],
                    "optimizer": plan["optimizer"], "learning_rate_schedule": plan["learning_rate_schedule"],
                    "gradient_clipping": plan["gradient_clipping"], "tokenizer_sha256": plan["tokenizer_sha256"],
                    "token_stream_sha256": plan["token_stream_sha256"], "validation_token_stream_sha256": plan["validation_sha256"],
                    "dtype": "float32", "device": "cpu", "precision": "float32", "cpu_threads": 4,
                    "arm": run["arm"], "width": run["width"], "blocks": run["blocks"],
                    "completed_steps": run["max_steps"], "tokens_per_optimizer_step": plan["tokens_per_step"]}
        timings = set()
        for step, row in checkpoints.items():
            if any(str(row.get(key)) != str(value) for key, value in expected.items()):
                raise ValueError(f"Training metadata differs from the frozen plan for {name}")
            if (row["ref"] != f"step{step}" or int(row["parameters"]) != expected["parameter_count"]
                    or int(row["optimizer_steps"]) != step or int(row["tokens_seen"]) != int(row["train_tokens"])
                    or int(row["train_tokens"]) != plan["tokens_per_step"] * step):
                raise ValueError(f"Training exposure differs from the frozen plan for {name}")
            start, end = (datetime.fromisoformat(row[k]) for k in ("started_utc", "finished_utc"))
            timings.add((start, end))
            if (start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0)
                    or end < start or len(timings) != 1):
                raise ValueError("Invalid training timestamps")
        by_size[run["size"]].append(name)
    for names in by_size.values():
        for held_out in names:
            calibration = [name for name in names if name != held_out]
            test = [members[held_out][step] for step in plan["test_steps"]]
            for protocol in PROTOCOLS:
                train = [members[name][step] for name in calibration for step in
                         (plan["shared_steps"] if protocol == "paired_shared_grid" else entries[name]["irregular_steps"])]
                yield GridFold(Fold(protocol, held_out, train, test), "controlled_paired_schedules",
                               require_disjoint_steps=protocol == "paired_irregular_grid" and uses_shared_step_scale(train + test))


def check_inputs(plan_path: Path, data: Path) -> None:
    if json.loads(plan_path.read_text(encoding="utf-8")) != make_plan():
        raise ValueError("Training plan differs from the frozen design")
    corpus = json.loads((data / "corpus.json").read_text(encoding="utf-8"))
    if (corpus["revision"], corpus["train_shard_sha256"], corpus["validation_shard_sha256"]) != (
            TINY_STORIES_REVISION, TRAIN_SHARD, VALIDATION_SHARD):
        raise ValueError("Corpus provenance differs from the frozen design")
    if corpus["vocab_size"] != 1024:
        raise ValueError("Tokenizer vocabulary differs from the frozen design")
    for file, field, expected in (("train.npy", "train_sha256", TOKEN_STREAM_SHA256),
                                  ("validation.npy", "validation_sha256", VALIDATION_SHA256),
                                  ("tokenizer.json", "tokenizer_sha256", TOKENIZER_SHA256)):
        with (data / file).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected or corpus[field] != expected:
                raise ValueError(f"Input differs from the frozen design: {file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-plan", type=Path)
    action.add_argument("--check-inputs", type=Path)
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    args = parser.parse_args()
    if args.write_plan:
        if args.write_plan.exists():
            parser.error("Choose a fresh path for the frozen plan")
        write_json(args.write_plan, make_plan())
    else:
        check_inputs(args.plan, args.check_inputs)
        print("Validated the frozen plan, tokenizer and both token streams.")
