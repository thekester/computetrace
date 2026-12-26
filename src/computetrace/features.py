"""CPU extraction of weight statistics and teacher-forced language-model scores."""

import math
import re
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from .corpora import Corpus
from .study import Checkpoint

LAYER_PREFIX = re.compile(r"^(.*(?:layers|blocks)\.(\d+)\.)")
WINDOW = 256
STRIDE = 192
WINDOW_BATCH = 8
SAMPLE_PER_TENSOR = 8192
NEAR_ZERO = 1e-4


@contextmanager
def open_weights(path: Path):
    is_safetensors = Path(path).suffix == ".safetensors"
    reader = safe_open(path, framework="pt", device="cpu") if is_safetensors else nullcontext(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    with reader as state:
        yield state.keys(), state.get_tensor if is_safetensors else state.__getitem__


def tensor_statistics(values: torch.Tensor, rng: np.random.Generator) -> dict:
    flat = values.reshape(-1).to(torch.float64).numpy()
    mean = float(flat.mean())
    rms = math.sqrt(float(np.dot(flat, flat)) / flat.size)
    sample = flat[rng.choice(flat.size, SAMPLE_PER_TENSOR, replace=False)] if flat.size > SAMPLE_PER_TENSOR else flat
    low, middle, high = map(float, np.quantile(sample, [0.05, 0.5, 0.95]))
    centered = sample - sample.mean()
    sample_std = float(np.sqrt(np.mean(centered**2)))
    normalized = centered / sample_std if sample_std else centered
    return {
        "mean": mean,
        "variance": max(0.0, rms**2 - mean**2),
        "rms": rms,
        "frobenius": rms * math.sqrt(flat.size),
        "q05": low,
        "q50": middle,
        "q95": high,
        "skew": float(np.mean(normalized**3)),
        "kurtosis": float(np.mean(normalized**4) - 3) if sample_std else 0.0,
        "near_zero": float(np.mean(np.abs(sample) < NEAR_ZERO)),
    }


def weight_features(path: Path) -> tuple[dict, list[dict]]:
    layers = defaultdict(list)
    rng = np.random.default_rng(433)
    stored_dtypes = set()
    with open_weights(path) as (names, get_tensor):
        for name in sorted(names):
            match = LAYER_PREFIX.search(name)
            if not match:
                continue
            tensor = get_tensor(name)
            if tensor.ndim == 2 and tensor.is_floating_point():
                stored_dtypes.add(str(tensor.dtype).removeprefix("torch."))
                layers[int(match[2])].append(tensor_statistics(tensor, rng))
    if not layers:
        raise ValueError(f"No two-dimensional block weights found in {path}")
    layer_rows = [
        {"layer": layer, "matrices": len(stats)} | {
            name: float(np.mean([item[name] for item in stats])) for name in stats[0]
        }
        for layer, stats in sorted(layers.items())
    ]
    matrices = [item for stats in layers.values() for item in stats]
    aggregate = {
        f"weight_{name}": float(np.mean([item[name] for item in matrices]))
        for name in matrices[0]
    }
    aggregate.update(
        weight_layer_rms_cv=float(np.std([row["rms"] for row in layer_rows])) / aggregate["weight_rms"],
        weight_last_first_rms=layer_rows[-1]["rms"] / layer_rows[0]["rms"],
        block_matrix_dtypes=",".join(sorted(stored_dtypes)),
        block_matrices=len(matrices),
    )
    return aggregate, layer_rows


def token_windows(token_ids: list[int], start_id: int, window: int = WINDOW, stride: int = STRIDE):
    """Return causal windows and the count of context-only predictions to skip."""
    if not 0 < stride < window:
        raise ValueError("Expected 0 < stride < window")
    ids = [start_id, *token_ids]
    previous_end = 1
    for start in range(0, len(ids) - 1, stride):
        end = min(start + window, len(ids))
        yield ids[start:end], previous_end - start - 1
        previous_end = end
        if end == len(ids):
            break


@torch.inference_mode()
def score_corpus(model, tokenizer, corpus: Corpus) -> dict:
    start_id = tokenizer.bos_token_id
    if start_id is None:
        start_id = tokenizer.eos_token_id
    if start_id is None:
        raise ValueError("Tokenizer must have a BOS or EOS token")
    ids = tokenizer(list(corpus.documents), add_special_tokens=False, verbose=False).input_ids
    windows = [window for document in ids for window in token_windows(document, start_id)]
    total_nll = total_entropy = 0.0
    total_predictions = total_correct = 0
    for offset in range(0, len(windows), WINDOW_BATCH):
        batch = windows[offset : offset + WINDOW_BATCH]
        width = max(len(tokens) for tokens, _ in batch)
        input_ids = torch.full((len(batch), width), start_id, dtype=torch.long)
        scored = torch.zeros((len(batch), width - 1), dtype=torch.bool)
        for row, (tokens, skipped) in enumerate(batch):
            input_ids[row, : len(tokens)] = torch.tensor(tokens)
            scored[row, skipped : len(tokens) - 1] = True

        logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1][scored].float()
        labels = input_ids[:, 1:][scored]
        log_prob = F.log_softmax(logits, dim=-1)
        total_nll -= float(log_prob.gather(1, labels[:, None]).sum(dtype=torch.float64))
        total_entropy -= float((log_prob.exp() * log_prob).sum(dim=-1).sum(dtype=torch.float64))
        total_correct += int((logits.argmax(dim=-1) == labels).sum())
        total_predictions += labels.numel()

    if total_predictions == 0 or total_predictions != sum(map(len, ids)):
        raise ValueError(f"Causal scoring did not cover all tokens for {corpus.name}")
    loss = total_nll / total_predictions
    return {
        "tokens": total_predictions,
        "utf8_bytes": corpus.byte_count,
        "cross_entropy": loss,
        "perplexity": math.exp(loss),
        "bits_per_byte": total_nll / (math.log(2) * corpus.byte_count),
        "next_token_accuracy": total_correct / total_predictions,
        "entropy_nats": total_entropy / total_predictions,
    }


def extract_checkpoint(
    checkpoint: Checkpoint, corpora: tuple[Corpus, ...], cache: Path, offline: bool,
    allow_custom_code: bool,
) -> tuple[dict, list[dict]]:
    common = {
        "revision": checkpoint.revision,
        "cache_dir": cache / "hub",
        "token": False,
        "local_files_only": offline,
    }
    use_safetensors = checkpoint.family != "pythia-standard"
    filename = "model.safetensors" if use_safetensors else "pytorch_model.bin"
    path = hf_hub_download(checkpoint.repo, filename, **common)
    weights, layers = weight_features(path)
    custom_code = checkpoint.family == "slm-tavenel" and allow_custom_code
    model_options = {"dtype": torch.float32, "use_safetensors": use_safetensors, "weights_only": True, **common}
    if checkpoint.family == "datadecide":
        from hf_olmo import OLMoConfig, OLMoForCausalLM, OLMoTokenizerFast

        tokenizer = OLMoTokenizerFast.from_pretrained(checkpoint.repo, **common)
        config = OLMoConfig.from_pretrained(checkpoint.repo, **common)
        config.init_device = "cpu"
        config.flash_attention = False
        model = OLMoForCausalLM.from_pretrained(checkpoint.repo, config=config, **model_options)
    else:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint.repo, trust_remote_code=False, **common)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint.repo, trust_remote_code=custom_code, **model_options
        )
    model.eval()
    param_count = sum(parameter.numel() for parameter in model.parameters())
    features = {"parameters": param_count, "log10_parameters": math.log10(param_count), **weights}
    for corpus in corpora:
        scores = score_corpus(model, tokenizer, corpus)
        features.update({f"{corpus.name}_{name}": value for name, value in scores.items()})
    return features, layers
