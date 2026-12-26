"""CPU-first controlled decoder training with preregistered checkpoint positions."""

import argparse
import hashlib
import json
import math
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .controlled_data import sha256_file
from .study import write_json

CONTEXT = 128
BATCH = 32
BASE_LR = 3e-4
BASE_DECAY = 0.01
BASE_INIT = 0.02
SIZES = {"1m": (128, 4), "5m": (256, 6), "10m": (320, 8)}


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.heads = width // 32
        self.norm_attention = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp_in = nn.Linear(width, 4 * width, bias=False)
        self.mlp_out = nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm_attention(x)).reshape(batch, length, 3, self.heads, 32).permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attention_out(attention.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp_out(F.gelu(self.mlp_in(self.norm_mlp(x)), approximate="tanh"))


class Decoder(nn.Module):
    def __init__(self, vocabulary: int, width: int, depth: int, init_std: float):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, width)
        self.position = nn.Embedding(CONTEXT, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.final_norm = nn.LayerNorm(width)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=init_std)

    def forward(self, x):
        z = self.embedding(x) + self.position(torch.arange(x.shape[1], device=x.device))
        for block in self.blocks:
            z = block(z)
        return F.linear(self.final_norm(z), self.embedding.weight)


def irregular_positions(rng, first: int, maximum: int, count: int, seeds: int) -> list[list[int]]:
    bins = np.floor(np.geomspace(first, maximum + 1, count + 1)).astype(int)
    positions = [[] for _ in range(seeds)]
    for lower, upper in zip(bins[:-1], bins[1:], strict=True):
        choices = np.arange(lower, upper)
        if len(choices) < seeds:
            raise ValueError(f"Insufficient distinct steps in log interval [{lower}, {upper})")
        probabilities = np.log1p(1 / choices)
        selected = rng.choice(choices, size=seeds, replace=False, p=probabilities / probabilities.sum())
        for run, step in zip(positions, selected, strict=True):
            run.append(int(step))
    return positions


def configuration(run_id, size, seed, steps, checkpoints, arm="baseline", lr=BASE_LR,
                  weight_decay=BASE_DECAY, init=BASE_INIT):
    width, blocks = SIZES[size]
    return {"run_id": run_id, "size": size, "seed": seed, "width": width, "blocks": blocks,
            "max_steps": steps, "checkpoint_steps": checkpoints, "arm": arm, "lr": lr,
            "weight_decay": weight_decay, "init_std": init}


def make_plan() -> dict:
    rng = np.random.default_rng(20261227)
    maximum = 10_000_000 // (BATCH * CONTEXT)
    full = []
    for size in SIZES:
        grid = irregular_positions(rng, first=40, maximum=maximum, count=15, seeds=5)
        for seed, stops in zip(range(101, 106), grid, strict=True):
            full.append(configuration(f"{size}-seed{seed}", size, seed, maximum, stops))
    screen_steps = 128
    shared = irregular_positions(rng, first=8, maximum=screen_steps, count=8, seeds=1)[0]
    # The control and single-factor arms use the same initialization seed and data order.
    screen = [configuration("screen-control", "1m", 201, screen_steps, shared, "control")]
    for label, kwargs in (
        ("lr-low", {"lr": BASE_LR / 2}), ("lr-high", {"lr": BASE_LR * 2}),
        ("decay-zero", {"weight_decay": 0.0}), ("decay-high", {"weight_decay": 0.1}),
        ("init-low", {"init": BASE_INIT / 2}), ("init-high", {"init": BASE_INIT * 2}),
    ):
        screen.append(configuration(f"screen-{label}", "1m", 201, screen_steps, shared, label, **kwargs))
    benchmarks = [configuration(f"benchmark-{size}", size, 90, 32, [8, 17, 32], "benchmark") for size in SIZES]
    return {"architecture": "causal decoder, LayerNorm, GELU, tied embeddings", "rng_seed_for_positions": 20261227,
            "tokens_per_step": BATCH * CONTEXT, "context": CONTEXT, "batch_size": BATCH,
            "schedule": "constant learning rate", "optimizer": "AdamW", "gradient_clipping": 1.0,
            "data_order": "same contiguous token prefix in all runs",
            "benchmarks": benchmarks, "full": full, "screen": screen}


def save_state(path: Path, state: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(state, handle)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_training(config: dict, data: Path, output: Path, device_name: str, threads: int) -> None:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this environment")
    torch.manual_seed(config["seed"])
    corpus = json.loads((data / "corpus.json").read_text(encoding="utf-8"))
    maximum = config["max_steps"]
    tokens_per_step = BATCH * CONTEXT
    run = output / config["run_id"]
    run.mkdir(parents=True, exist_ok=True)
    precision = "bf16 autocast with fp32 weights" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    model = Decoder(corpus["vocab_size"], config["width"], config["blocks"], config["init_std"]).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    specification = {
        "model": {"architecture": "controlled-decoder-v1", "parameter_count": parameters,
                  "initialization_std": config["init_std"], "tokenizer": corpus["tokenizer"],
                  "tokenizer_sha256": corpus["tokenizer_sha256"], "seed": config["seed"], "context": CONTEXT},
        "training": {"batch_size": BATCH, "tokens_per_optimizer_step": tokens_per_step, "learning_rate": config["lr"],
                     "learning_rate_schedule": "constant", "weight_decay": config["weight_decay"],
                     "gradient_clipping": 1.0, "optimizer": "AdamW", "corpus": corpus["corpus"],
                     "corpus_sha256": corpus["train_shard_sha256"], "token_stream_sha256": corpus["train_sha256"],
                     "validation_token_stream_sha256": corpus["validation_sha256"]},
        "plan": config, "device": str(device), "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch": str(torch.__version__), "precision": precision, "cpu_threads": threads,
        "source_sha256": sha256_file(Path(__file__)),
    }
    metadata = run / "specification.json"
    if metadata.is_file() and json.loads(metadata.read_text(encoding="utf-8")) != specification:
        raise ValueError(f"Run configuration changed for {run}. Choose a new output directory.")
    if (run / "ground_truth.json").exists():
        print(f"Preserving completed run {run}", flush=True)
        return
    write_json(metadata, specification)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"],
                                  fused=device.type == "cuda")
    resume = run / "resume.pt"
    started_utc = datetime.now(timezone.utc).isoformat()
    completed, compute_seconds, elapsed, checkpoints = 0, 0.0, 0.0, []
    if resume.is_file():
        state = torch.load(resume, map_location=device, weights_only=True)
        started_utc = state["started_utc"]
        completed, compute_seconds, elapsed, checkpoints = (state[k] for k in ("step", "compute_seconds", "elapsed", "checkpoints"))
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        del state

    def load_tokens(name: str, limit: int):
        ids = np.load(data / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if ids.size < limit:
            raise ValueError(f"Token stream {name} has {ids.size} positions, needs {limit}")
        return torch.from_numpy(np.array(ids[:limit], dtype=np.int64)).to(device)

    train = load_tokens("train", maximum * tokens_per_step + 1)
    validation = load_tokens("validation", 16385)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16) if precision.startswith("bf16") else nullcontext()

    def loss_on(stream, offset):
        x = stream[offset:offset + tokens_per_step].reshape(BATCH, CONTEXT)
        y = stream[offset + 1:offset + tokens_per_step + 1]
        with autocast():
            return F.cross_entropy(model(x).flatten(0, 1), y)

    def write_resume(step, seconds):
        save_state(resume, {"step": step, "started_utc": started_utc, "compute_seconds": compute_seconds, "elapsed": seconds,
                           "checkpoints": checkpoints, "model": model.state_dict(), "optimizer": optimizer.state_dict()})

    synchronize()
    start = time.perf_counter()
    segment = start
    for step in range(completed + 1, maximum + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_on(train, (step - 1) * tokens_per_step)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step not in config["checkpoint_steps"] and step != maximum:
            continue
        synchronize()
        compute_seconds += time.perf_counter() - segment
        training_loss = float(loss.detach())
        if not math.isfinite(training_loss):
            raise ValueError(f"Nonfinite training loss in {config['run_id']} at {step}")
        if step in config["checkpoint_steps"]:
            model.eval()
            with torch.inference_mode():
                validation_loss = sum(float(loss_on(validation, i)) for i in range(0, 16384, tokens_per_step)) / (16384 // tokens_per_step)
            model.train()
            if not math.isfinite(validation_loss):
                raise ValueError(f"Nonfinite validation loss in {config['run_id']} at {step}")
            weights = run / f"step{step:05d}.pt"
            save_state(weights, {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()})
            digest = sha256_file(weights)
            tokens = step * tokens_per_step
            identity = hashlib.sha256(f"{config['run_id']}:{step}:{digest}".encode()).hexdigest()[:20]
            checkpoints.append({"checkpoint_id": identity, "optimizer_steps": step, "tokens_seen": tokens,
                                "revision": digest, "weights_hash": digest, "file": weights.name, "dtype": "float32",
                                "validation_loss": validation_loss, "training_loss": training_loss,
                                "estimated_flops": 6 * parameters * tokens, "wall_clock_seconds": elapsed + time.perf_counter() - start})
            print(f"{config['run_id']} step {step}/{maximum}, val {validation_loss:.4f}", flush=True)
        write_resume(step, elapsed + time.perf_counter() - start)
        segment = time.perf_counter()
    duration = elapsed + time.perf_counter() - start if completed != maximum else elapsed
    write_json(run / "ground_truth.json", specification | {
        "started_utc": started_utc, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoints": checkpoints, "completed_steps": maximum, "tokens_seen": maximum * tokens_per_step,
        "training_compute_seconds": compute_seconds, "wall_clock_seconds": duration,
        "tokens_per_compute_second": maximum * tokens_per_step / compute_seconds,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/controlled-history.json"))
    parser.add_argument("--write-plan", action="store_true")
    parser.add_argument("--arm", choices=("benchmarks", "full", "screen"), default="benchmarks")
    parser.add_argument("--run", action="append", help="Run only the named IDs in the selected arm")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data", type=Path, default=Path("cache/controlled-data"))
    parser.add_argument("--output", type=Path, default=Path("cache/controlled-runs"))
    args = parser.parse_args()
    if args.write_plan:
        plan = make_plan()
        if args.plan.is_file():
            if json.loads(args.plan.read_text(encoding="utf-8")) != plan:
                parser.error("The recorded plan differs. Use a new plan path.")
            return
        write_json(args.plan, plan)
        return
    torch.set_num_threads(args.threads)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("experiment") == "paired_irregular_grid":
        from .paired_grid import check_inputs
        if args.arm != "full" or args.device != "cpu" or args.threads != 4:
            parser.error("The frozen paired cohort requires --arm full --device cpu --threads 4")
        check_inputs(args.plan, args.data)
    corpus = json.loads((args.data / "corpus.json").read_text(encoding="utf-8"))
    for file, field in (("train.npy", "train_sha256"), ("validation.npy", "validation_sha256"),
                        ("tokenizer.json", "tokenizer_sha256")):
        if sha256_file(args.data / file) != corpus[field]:
            parser.error(f"Tokenized input differs from its manifest: {file}")
    entries = [item for item in plan[args.arm] if not args.run or item["run_id"] in args.run]
    if not entries or args.run and set(args.run) != {item["run_id"] for item in entries}:
        parser.error("Unknown run selection")
    print(f"Training {len(entries)} runs on {args.device} with Python {sys.version.split()[0]}", flush=True)
    for config in entries:
        run_training(config, args.data, args.output, args.device, args.threads)


if __name__ == "__main__":
    main()
