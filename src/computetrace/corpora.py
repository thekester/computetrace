"""Fixed English evaluation texts shared by all tokenizers."""

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_PARQUET = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
BOOK_URL = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"
BOOK_SHA256 = "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883"


@dataclass(frozen=True)
class Corpus:
    name: str
    documents: tuple[str, ...]
    source: str

    @property
    def byte_count(self) -> int:
        return sum(len(text.encode("utf-8")) for text in self.documents)

    @property
    def digest(self) -> str:
        digest = hashlib.sha256()
        for text in self.documents:
            encoded = text.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        return digest.hexdigest()


def synthetic_documents() -> tuple[str, ...]:
    rng = random.Random(2271)
    materials = ("cedar", "copper", "cotton", "linen", "felt", "clay")
    locations = ("attic", "pantry", "workshop", "porch", "library", "shed")
    documents = []
    for case in range(1, 101):
        material, new_material = rng.sample(materials, 2)
        location, new_location = rng.sample(locations, 2)
        count = rng.randint(8, 29)
        moved = rng.randint(2, count - 2)
        documents.append(
            f"On inventory card {case:03d}, Jo recorded {count} {material} boxes in the {location}. "
            f"By noon, {moved} boxes had been moved to the {new_location}. "
            f"The other {count - moved} boxes stayed put and received {new_material} tags."
        )
    return tuple(documents)


def load_corpora(cache: Path, wiki_bytes: int, offline: bool) -> tuple[Corpus, ...]:
    wiki_path = hf_hub_download(
        "Salesforce/wikitext", WIKI_PARQUET, repo_type="dataset", revision=WIKI_REVISION,
        cache_dir=cache / "hub", local_files_only=offline, token=False,
    )
    rows = pq.read_table(wiki_path, columns=["text"]).column("text").to_pylist()
    raw_wiki = "\n".join(rows).lstrip().encode("utf-8")
    if wiki_bytes > len(raw_wiki):
        raise ValueError(f"WikiText byte budget exceeds the test split ({len(raw_wiki)} bytes)")
    wiki = raw_wiki[:wiki_bytes].decode("utf-8", errors="ignore")

    book_path = cache / "pride-and-prejudice.txt"
    if book_path.exists():
        book_bytes = book_path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Missing cached Gutenberg text: {book_path}")
    else:
        with urlopen(BOOK_URL, timeout=30) as response:
            book_bytes = response.read()
    if hashlib.sha256(book_bytes).hexdigest() != BOOK_SHA256:
        raise ValueError(f"Gutenberg archive differs from the pinned SHA-256: {BOOK_URL}")
    if not book_path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        book_path.write_bytes(book_bytes)
    body = book_bytes.decode("utf-8-sig").split("*** START OF THE PROJECT GUTENBERG EBOOK")[1]
    body = " ".join(body.split("\n", 1)[1].split("*** END OF THE PROJECT GUTENBERG EBOOK")[0].split())
    excerpts = tuple(body[i * len(body) // 100 : i * len(body) // 100 + 180] for i in range(100))

    return (
        Corpus("wiki", (wiki,), f"Salesforce/wikitext@{WIKI_REVISION}/{WIKI_PARQUET}"),
        Corpus("synthetic", synthetic_documents(), "ComputeTrace inventory templates, seed 2271"),
        Corpus("gutenberg", excerpts, f"{BOOK_URL} sha256={BOOK_SHA256}"),
    )
