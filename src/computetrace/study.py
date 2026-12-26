"""Checkpoint identities, reference labels and atomic artifact writes."""

import csv
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass(frozen=True)
class Checkpoint:
    family: str
    trajectory: str
    repo: str
    ref: str
    step: int
    train_tokens: int
    role: str
    revision: str

    @property
    def label(self) -> str:
        return f"{self.trajectory}@{self.ref}"


def validate_exposure(rows):
    seen = set()
    for row in rows:
        step, tokens = int(row["step"]), int(row["train_tokens"])
        key = row["family"], row["trajectory"], step
        if key in seen:
            raise ValueError(f"Duplicate family/trajectory/step: {key}")
        seen.add(key)
        if step <= 0 or tokens <= 0:
            raise ValueError(f"Expected positive step and token counts: {key}")
        if row["family"] in {"pythia", "pythia-standard", "pythia-standard-paired"}:
            if tokens != 2097152 * step or row["ref"] != f"step{step}":
                raise ValueError(f"Inconsistent Pythia reference clock: {key}")
        if row["family"] == "controlled" and row.get("tokens_per_optimizer_step"):
            if tokens != step * int(row["tokens_per_optimizer_step"]):
                raise ValueError(f"Inconsistent controlled exposure: {key}")


def load_manifest(path: Path) -> list[Checkpoint]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    checkpoints = [
        Checkpoint(**(row | {"step": int(row["step"]), "train_tokens": int(row["train_tokens"])}))
        for row in rows
    ]
    if not checkpoints:
        raise ValueError(f"Empty checkpoint manifest: {path}")
    validate_exposure(rows)
    for checkpoint in checkpoints:
        if not re.fullmatch(r"[0-9a-f]{40}", checkpoint.revision):
            raise ValueError(f"Expected a pinned Hugging Face revision: {checkpoint.label}")
        if checkpoint.role not in {"primary", "early", "personal", "grown"}:
            raise ValueError(f"Unknown checkpoint role: {checkpoint.role}")
    return checkpoints


def require_fresh_output(path: Path, *, resume_work=False):
    """Only intermediate extraction files can be resumed. Never replace completed artifacts."""
    if path.exists() and (not path.is_dir() or any(
        not (resume_work and item.name == "work" and item.is_dir()) for item in path.iterdir()
    )):
        raise ValueError(f"Choose a fresh output directory to preserve existing files in {path}")


@contextmanager
def atomic_text(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    with atomic_text(path) as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        raise ValueError(f"No rows to write to {path}")
    fieldnames = fieldnames or list(dict.fromkeys(key for row in rows for key in row))
    with atomic_text(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
