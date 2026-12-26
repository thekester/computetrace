"""Run the committed v0.1 analysis on its committed CSVs in a temporary snapshot."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

BASELINE = "908268e83f6e12e503c0d8228dd8e205e5101fdd"
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "cache" / "baseline-reproduction"
TABLES = ("predictions.csv", "summary.csv", "trajectory_metrics.csv", "learning_correlations.csv")
FIGURES = ("ablations", "layer_profiles", "learning_curves", "predictions")
RTOL, ATOL = 1e-8, 1e-10
THREAD_ENV = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(root):
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", BASELINE], cwd=root)


def compare_csv(expected, actual):
    with expected.open(encoding="utf-8", newline="") as old, actual.open(encoding="utf-8", newline="") as new:
        left, right = csv.reader(old), csv.reader(new)
        header = next(left)
        if header != next(right):
            raise ValueError(f"Column names changed in {expected.name}")
        max_relative_difference = 0.0
        count = 0
        for line, (before, after) in enumerate(zip(left, right, strict=True), start=2):
            count += 1
            for name, a, b in zip(header, before, after, strict=True):
                if a == b:
                    continue
                try:
                    x, y = float(a), float(b)
                except ValueError:
                    raise ValueError(f"{expected.name}:{line} {name} changed from {a!r} to {b!r}") from None
                if not math.isclose(x, y, rel_tol=RTOL, abs_tol=ATOL):
                    raise ValueError(f"{expected.name}:{line} {name} changed from {a} to {b}")
                max_relative_difference = max(max_relative_difference, abs(x - y) / max(abs(x), abs(y)))
    return {"rows": count, "exact_bytes": sha256(expected) == sha256(actual),
            "max_relative_numeric_difference": max_relative_difference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    destination = parser.parse_args().output
    if destination.exists():
        parser.error("Choose a new --output directory for the baseline comparison")
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="computetrace-v01-") as temp:
        snapshot = Path(temp)
        with zipfile.ZipFile(io.BytesIO(archive(ROOT))) as committed:
            committed.extractall(snapshot)
        inputs = {}
        for name in ("features.csv", "slm-tavenel/features.csv", "layer_features.csv"):
            relative = Path("results") / name
            committed = (snapshot / relative).read_bytes()
            # Git for Windows can materialize the committed LF files as CRLF.
            if (ROOT / relative).read_bytes().replace(b"\r\n", b"\n") != committed:
                raise ValueError(f"Working copy differs from the baseline input {relative}")
            inputs[relative.as_posix()] = hashlib.sha256(committed).hexdigest()

        output = snapshot / "reproduced"
        command = ["-m", "computetrace.cli", "analyze", "--features", "results/features.csv",
                   "--personal-features", "results/slm-tavenel/features.csv", "--output", "reproduced"]
        env = os.environ | THREAD_ENV | {"PYTHONPATH": str(snapshot / "src"), "PYTHONUTF8": "1"}
        subprocess.run([sys.executable, *command], cwd=snapshot, env=env, check=True)
        tables = {name: compare_csv(snapshot / "results" / name, output / name) for name in TABLES}
        figures = {}
        for name in FIGURES:
            relative = Path("figures") / f"{name}.png"
            figures[relative.as_posix()] = {"exact_bytes": sha256(snapshot / "results" / relative) == sha256(output / relative)}
        report_equal = (snapshot / "results/report.md").read_text(encoding="utf-8") == (output / "report.md").read_text(encoding="utf-8")
        shutil.copytree(output, destination)
    provenance = {
        "baseline_commit": BASELINE, "command": "uv run --offline --locked --no-sync python scripts/reproduce_v01.py",
        "snapshot_subprocess": ["python", *command], "input_sha256": inputs, "thread_environment": THREAD_ENV,
        "numeric_rtol": RTOL, "numeric_atol": ATOL, "tables": tables, "figures": figures,
        "report_text_equal": report_equal, "elapsed_seconds": round(time.perf_counter() - start, 3),
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("matplotlib", "numpy", "scikit-learn", "scipy")},
    }
    provenance["arguments"] = sys.argv[1:]
    (destination / "reproduction.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Reproduced {sum(table['rows'] for table in tables.values())} rows across {len(tables)} v0.1 tables")


if __name__ == "__main__":
    main()
