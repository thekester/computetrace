"""Prepare a fixed, local TinyStories token stream for controlled training."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .study import require_fresh_output, write_json

TINY_STORIES_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TRAIN_SHARD = "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b"
VALIDATION_SHARD = "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab"


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def text_batches(path: Path):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(columns=["text"], batch_size=1024):
        yield [text for text in batch.column(0).to_pylist() if text]


def encode_prefix(path: Path, tokenizer: Tokenizer, count: int) -> tuple[np.ndarray, int]:
    result = np.empty(count, dtype=np.uint16)
    stop = documents = 0
    bos = tokenizer.token_to_id("<eos>")
    for batch in text_batches(path):
        for encoding in tokenizer.encode_batch(batch, add_special_tokens=False):
            tokens = [bos, *encoding.ids]
            end = min(stop + len(tokens), count)
            result[stop:end] = tokens[:end - stop]
            stop = end
            documents += 1
            if stop == count:
                return result, documents
    raise ValueError(f"{path.name} supplied {stop} tokens, fewer than the {count} requested")


def prepare(train: Path, validation: Path, output: Path, count: int) -> None:
    require_fresh_output(output)
    train_hash, validation_hash = sha256_file(train), sha256_file(validation)
    if train_hash == validation_hash:
        raise ValueError("Training and validation require different shards")
    pinned = (train_hash, validation_hash) == (TRAIN_SHARD, VALIDATION_SHARD)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=1024, min_frequency=2, special_tokens=["<eos>", "<unk>"],
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    from itertools import islice

    tokenizer.train_from_iterator(islice(text_batches(train), 24), trainer=trainer)
    tokenizer.save(str(output / "tokenizer.json"))
    train_ids, train_documents = encode_prefix(train, tokenizer, count)
    validation_ids, validation_documents = encode_prefix(validation, tokenizer, 16385)
    np.save(output / "train.npy", train_ids, allow_pickle=False)
    np.save(output / "validation.npy", validation_ids, allow_pickle=False)
    data = {
        "corpus": "roneneldan/TinyStories" if pinned else "local", "revision": TINY_STORIES_REVISION if pinned else None,
        "train_shard": train.name, "validation_shard": validation.name,
        "train_shard_sha256": train_hash, "validation_shard_sha256": validation_hash,
        "training_documents_read": train_documents, "validation_documents_read": validation_documents,
        "training_token_stream_length": len(train_ids), "validation_token_stream_length": len(validation_ids),
        "train_sha256": sha256_file(output / "train.npy"), "validation_sha256": sha256_file(output / "validation.npy"),
        "tokenizer_sha256": sha256_file(output / "tokenizer.json"), "vocab_size": tokenizer.get_vocab_size(),
        "tokenizer": "1024-token byte-level BPE trained from the first 24 parquet batches of the training shard",
    }
    write_json(output / "corpus.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("cache/controlled-data"))
    parser.add_argument("--tokens", type=int, default=10_000_001)
    args = parser.parse_args()
    prepare(args.train, args.validation, args.output, args.tokens)
