"""Text -> unit vectors, so passages that mean the same as a question land near it.

    Chunk.embed_text --embed_passages--> (n, dim) float32, every row of length 1
    question         --embed_query-----> (dim,)   float32, length 1

Cosine similarity is then a plain dot product.

    OnnxEmbedder   the real one: a small Japanese/English model on the CPU.
                   Downloaded once (about 165 MB), then used from the local cache.
    HashEmbedder   hashed character n-grams: no model, no download. For the
                   tests and for working offline (``EMBED_BACKEND=hash``).

Vectors from different embedders are not comparable. The store records
``Embedder.name`` and refuses to be searched with another one.
"""

from __future__ import annotations

import functools
import os
import unicodedata
import zlib
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer

MODEL = "hotchpotch/bekko-embedding-v1-a8m"
MODEL_REVISION = "c721113d59a1d91b447450324f51c4b3332c924a"  # pinned, so the vectors never drift
MODEL_DIM = 384
# Far above any chunk (<= 500 characters) or question; bounds time and memory if something huge slips in.
MAX_TOKENS = 1024
BATCH_SIZE = 16
HASH_DIM = 1024


class Embedder(Protocol):
    name: str  # which embedder made the vectors; stored with the index
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Shape (n, dim), float32, L2-normalised; (0, dim) for empty input."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Shape (dim,), float32, L2-normalised."""
        ...


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


class HashEmbedder:
    """Hashed character 2- and 3-grams. Deterministic and needs nothing installed.

    Lexical only: it matches shared characters, so an English question cannot
    find a Japanese passage.
    """

    def __init__(self, dim: int = HASH_DIM) -> None:
        self.dim = dim
        self.name = f"hash:char-ngram-v1:{dim}"

    def _vector(self, text: str) -> np.ndarray:
        norm = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        grams = Counter(norm[i : i + n] for n in (2, 3) for i in range(len(norm) - n + 1))
        if not grams:
            grams = Counter([norm or "\x00"])  # blank text still gets a unit vector
        vec = np.zeros(self.dim, dtype=np.float32)
        for gram, count in grams.items():
            h = zlib.crc32(gram.encode("utf-8"))
            vec[h % self.dim] += (1.0 if h & 0x80000000 else -1.0) * count**0.5
        if not vec.any():  # every feature cancelled out; vanishingly rare
            vec[zlib.crc32(norm.encode("utf-8")) % self.dim] = 1.0
        return vec

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2_normalise(np.stack([self._vector(text) for text in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])[0]


def _model_file(filename: str) -> str:
    """Path of one of the model's files: from the local cache, else downloaded once."""
    try:
        return hf_hub_download(MODEL, filename, revision=MODEL_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        return hf_hub_download(MODEL, filename, revision=MODEL_REVISION)


class OnnxEmbedder:
    """The embedding model, run on the CPU through ONNX Runtime."""

    dim = MODEL_DIM
    name = f"local:{MODEL}@{MODEL_REVISION[:8]}"

    def __init__(self) -> None:
        self._tokenizer = Tokenizer.from_file(_model_file("tokenizer.json"))
        self._tokenizer.no_padding()  # each batch is padded below, to its own longest text
        self._tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self._pad_id = self._tokenizer.token_to_id("<pad>")
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3  # errors only
        self._session = onnxruntime.InferenceSession(
            _model_file("onnx/model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def _encode(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        lengths = np.array([len(encoding.ids) for encoding in encodings])
        order = np.argsort(lengths, kind="stable")  # similar lengths share a batch: less padding
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), BATCH_SIZE):
            rows = order[start : start + BATCH_SIZE]
            width = int(lengths[rows].max())
            ids = np.full((len(rows), width), self._pad_id, dtype=np.int64)
            mask = np.zeros((len(rows), width), dtype=np.int64)
            for r, i in enumerate(rows):
                ids[r, : lengths[i]] = encodings[i].ids
                mask[r, : lengths[i]] = 1
            (hidden,) = self._session.run(None, {"input_ids": ids, "attention_mask": mask})
            # One vector per text: the mean of its token vectors, padding left out.
            weights = mask[:, :, None].astype(np.float32)
            vectors[rows] = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1.0)
        return _l2_normalise(vectors)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]


def get_embedder() -> Embedder:
    """The real model, or the hash embedder when ``EMBED_BACKEND=hash``. Loaded once per process."""
    return _load((os.environ.get("EMBED_BACKEND") or "local").strip().lower())


@functools.cache
def _load(backend: str) -> Embedder:
    if backend == "hash":
        return HashEmbedder()
    if backend == "local":
        return OnnxEmbedder()
    raise ValueError(f"unknown EMBED_BACKEND={backend!r}; expected 'local' or 'hash'")
