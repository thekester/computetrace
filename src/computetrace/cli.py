"""Run and resume the checkpoint study from the command line."""

import argparse
import hashlib
import json
import os
import platform
from dataclasses import asdict
from fnmatch import fnmatchcase
from importlib.metadata import version
from pathlib import Path

from .study import load_manifest, read_csv, write_csv, write_json


def extract(args) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "0")
    os.environ.setdefault("HF_MODULES_CACHE", str(args.cache.resolve() / "modules"))

    import torch
    from threadpoolctl import threadpool_limits

    from . import features
    from .corpora import load_corpora

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checkpoints = load_manifest(args.manifest)
    if args.select:
        patterns = [value.lower() if "@" in value else f"*{value.lower()}*" for value in args.select]
        checkpoints = [
            item for item in checkpoints if any(fnmatchcase(item.label.lower(), pattern) for pattern in patterns)
        ]
    if args.limit:
        checkpoints = checkpoints[: args.limit]
    if not checkpoints:
        raise ValueError("The checkpoint selection matched no entries")
    if any(item.family == "slm-tavenel" for item in checkpoints) and not args.allow_custom_code:
        raise ValueError("SLM-Tavenel uses custom model code. Run with --allow-custom-code to enable it.")
    corpora = load_corpora(args.cache, args.wiki_bytes, args.offline)
    extraction = {
        "features_sha256": hashlib.sha256(Path(features.__file__).read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "ai2-olmo", "huggingface-hub", "numpy", "safetensors", "torch", "transformers",
        )},
        "inference_dtype": "float32",
        "threads": args.threads,
        "corpora": [dict(name=c.name, source=c.source, utf8_bytes=c.byte_count,
                         documents=len(c.documents), sha256=c.digest) for c in corpora],
    }
    fingerprint = hashlib.sha256(json.dumps(extraction, sort_keys=True).encode()).hexdigest()
    rows = []
    all_layers = []
    for index, checkpoint in enumerate(checkpoints, start=1):
        key = hashlib.sha256(
            f"{checkpoint.repo}/{checkpoint.revision}/{checkpoint.family}".encode()
        ).hexdigest()
        partial = args.output / "work" / fingerprint / f"{key}.json"
        if partial.is_file():
            record = json.loads(partial.read_text(encoding="utf-8"))
            print(f"[{index}/{len(checkpoints)}] reused {checkpoint.label}", flush=True)
        else:
            print(f"[{index}/{len(checkpoints)}] extracting {checkpoint.label}", flush=True)
            with threadpool_limits(limits=1, user_api="blas"):
                signals, layers = features.extract_checkpoint(
                    checkpoint, corpora, args.cache, args.offline, args.allow_custom_code
                )
            record = {"features": signals, "layers": layers}
            write_json(partial, record)

        row = asdict(checkpoint) | record["features"]
        row["reference_flops"] = (
            6 * row["parameters"] * checkpoint.train_tokens if checkpoint.role != "grown" else None
        )
        rows.append(row)
        all_layers.extend(asdict(checkpoint) | layer for layer in record["layers"])

    write_csv(args.output / "features.csv", rows)
    write_csv(args.output / "layer_features.csv", all_layers)
    write_json(args.output / "extraction.json", extraction | {"checkpoints": len(checkpoints)})


def analyze(args) -> None:
    from .analysis import analyze_study

    rows = read_csv(args.features)
    if args.personal_features:
        main_metadata = args.features.with_name("extraction.json")
        personal_metadata = args.personal_features.with_name("extraction.json")
        if main_metadata.is_file() and personal_metadata.is_file():
            main_corpora = json.loads(main_metadata.read_text(encoding="utf-8"))["corpora"]
            personal_corpora = json.loads(personal_metadata.read_text(encoding="utf-8"))["corpora"]
            if main_corpora != personal_corpora:
                raise ValueError("The public and personal features use different evaluation corpora")
        rows.extend(read_csv(args.personal_features))
    layers_path = args.features.with_name("layer_features.csv")
    layers = read_csv(layers_path) if layers_path.is_file() else []
    analyze_study(rows, args.output, layers)


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extraction = commands.add_parser("extract", help="Extract statistics and evaluate checkpoints")
    extraction.add_argument("--manifest", type=Path, default=Path("configs/checkpoints.csv"))
    extraction.add_argument("--output", type=Path, default=Path("results"))
    extraction.add_argument("--cache", type=Path, default=Path("cache"))
    extraction.add_argument("--threads", type=positive_int, default=6)
    extraction.add_argument("--wiki-bytes", type=positive_int, default=32768)
    extraction.add_argument("--select", action="append", help="Match a model name or an exact model@ref label")
    extraction.add_argument("--limit", type=positive_int)
    extraction.add_argument("--offline", action="store_true")
    extraction.add_argument("--allow-custom-code", action="store_true")
    extraction.set_defaults(run=extract)
    analysis = commands.add_parser("analyze", help="Fit estimators and generate scientific artifacts")
    analysis.add_argument("--features", type=Path, default=Path("results/features.csv"))
    analysis.add_argument("--personal-features", type=Path)
    analysis.add_argument("--output", type=Path, default=Path("results"))
    analysis.set_defaults(run=analyze)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
