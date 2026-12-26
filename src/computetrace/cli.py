"""Run and resume the checkpoint study from the command line."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from fnmatch import fnmatchcase
from importlib.metadata import version
from pathlib import Path

from .study import load_manifest, read_csv, require_fresh_output, validate_exposure, write_csv, write_json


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
    from threadpoolctl import threadpool_limits

    from .analysis import analyze_study

    started = time.perf_counter()
    if args.output.resolve() == (Path(__file__).resolve().parents[2] / "results").resolve():
        raise ValueError("The results root holds the published v0.1 artifacts. Choose a fresh directory.")
    require_fresh_output(args.output)
    rows = read_csv(args.features)
    additional = [*args.comparison_features]
    if args.personal_features:
        additional.append(args.personal_features)
    for path in additional:
        main_metadata = args.features.with_name("extraction.json")
        other_metadata = path.with_name("extraction.json")
        if main_metadata.is_file() and other_metadata.is_file():
            main_corpora = json.loads(main_metadata.read_text(encoding="utf-8"))["corpora"]
            other_corpora = json.loads(other_metadata.read_text(encoding="utf-8"))["corpora"]
            if main_corpora != other_corpora:
                raise ValueError(f"The features in {path} use different evaluation corpora")
        rows.extend(read_csv(path))
    validate_exposure(rows)
    layers_path = args.features.with_name("layer_features.csv")
    layers = read_csv(layers_path) if layers_path.is_file() else []
    with threadpool_limits(limits=1):
        analyze_study(rows, args.output, layers, args.abstention_quantile, args.protocol, args.abstention_policy)
    inputs = [args.features, *additional, *([layers_path] if layers_path.is_file() else [])]
    write_json(args.output / "run.json", {
        "arguments": sys.argv[1:], "input_sha256": {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                                                 for path in inputs},
        "checkpoint_rows_read": len(rows), "selected_protocols": args.protocol, "numerical_threads": 1,
        "device": "CPU", "input_type": "local CSV", "elapsed_seconds": round(time.perf_counter() - started, 3),
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("matplotlib", "numpy", "scikit-learn", "scipy")},
    })


def transition(args) -> None:
    from .transition import transition_study

    transition_study(args.manifest, args.cache, args.output, args.offline)


def compute(args) -> None:
    from .compute import compute_study

    paths = [args.features, *args.additional_features]
    compute_study(paths, args.cache, args.output, args.offline)


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def quantile(raw: str) -> float:
    value = float(raw)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("Expected a quantile in (0, 1]")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extraction = commands.add_parser("extract", help="Extract statistics and evaluate checkpoints")
    extraction.add_argument("--manifest", type=Path, default=Path("configs/checkpoints.csv"))
    extraction.add_argument("--output", type=Path, default=Path("cache/reextracted"))
    extraction.add_argument("--cache", type=Path, default=Path("cache"))
    extraction.add_argument("--threads", type=positive_int, default=6)
    extraction.add_argument("--wiki-bytes", type=positive_int, default=32768)
    extraction.add_argument("--select", action="append", help="Match a model name or an exact model@ref label")
    extraction.add_argument("--limit", type=positive_int)
    extraction.add_argument("--allow-custom-code", action="store_true")
    extraction.set_defaults(run=extract)
    analysis = commands.add_parser("analyze", help="Fit estimators and generate scientific artifacts")
    analysis.add_argument("--features", type=Path, default=Path("results/features.csv"))
    analysis.add_argument("--personal-features", type=Path)
    analysis.add_argument("--comparison-features", type=Path, action="append", default=[])
    analysis.add_argument("--protocol", action="append", help="Run only the named analysis protocol")
    analysis.add_argument("--output", type=Path, default=Path("cache/analysis-reproduction"))
    analysis.add_argument("--abstention-quantile", type=quantile, default=0.95)
    analysis.add_argument("--abstention-policy", choices=("none", "max_abs_z", "nearest_neighbor", "mahalanobis"),
                          default="none")
    analysis.set_defaults(run=analyze)

    moments = commands.add_parser("transition", help="Compare exact and sampled block-weight moments")
    moments.add_argument("--manifest", type=Path, default=Path("configs/pythia-31m-transition.csv"))
    moments.add_argument("--cache", type=Path, default=Path("cache"))
    moments.add_argument("--output", type=Path, default=Path("cache/transition-reproduction"))
    moments.set_defaults(run=transition)

    flops = commands.add_parser("compute", help="Calculate FLOP proxies for labelled checkpoints")
    flops.add_argument("--features", type=Path, default=Path("results/features.csv"))
    flops.add_argument("--additional-features", type=Path, action="append", default=[])
    flops.add_argument("--cache", type=Path, default=Path("cache"))
    flops.add_argument("--output", type=Path, default=Path("cache/compute-reproduction"))
    flops.set_defaults(run=compute)

    for command in (extraction, moments, flops):
        network = command.add_mutually_exclusive_group()
        network.add_argument("--offline", action="store_true", default=True, help="Use cached files only (default)")
        network.add_argument("--allow-download", action="store_false", dest="offline",
                             help="Allow downloading missing public inputs, including model weights")
    args = parser.parse_args()
    require_fresh_output(args.output, resume_work=args.command == "extract")
    args.run(args)


if __name__ == "__main__":
    main()
