"""Text embedders: turn chunk text and questions into comparable unit vectors.

    Chunk.embed_text --embed_passages--> (n, dim) float32, L2-normalised
    question         --embed_query-----> (dim,)   float32, L2-normalised

Cosine similarity is then a plain dot product. Callers pass raw text; any
query/passage prefix a model needs is applied here.

Backends, selected by environment in :func:`get_embedder`:

    EMBED_BACKEND=local   (default) ONNX Runtime on CPU, model from the HF cache
    EMBED_BACKEND=api     OpenAI-compatible ``/v1/embeddings`` endpoint
    EMBED_BACKEND=hash    hashed character n-grams; no model, no download

    EMBED_MODEL           model id (default: DEFAULT_MODEL; required for ``api``)
    EMBED_BASE_URL        api only, e.g. ``https://host/v1``
    EMBED_API_KEY         api only
    EMBED_QUERY_PREFIX    optional override of the query prefix
    EMBED_PASSAGE_PREFIX  optional override of the passage prefix
    EMBED_THREADS         local only, ONNX Runtime intra-op threads (default: all)

Vectors from different backends or models are not comparable. Store
``Embedder.name`` next to the vectors and compare it before searching. A
backend that cannot load raises :class:`EmbedderError`; there is no silent
fallback to another model.
"""

from __future__ import annotations

import json
import logging
import os
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass, replace
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_BACKEND = "local"
DEFAULT_MODEL = "hotchpotch/bekko-embedding-v1-a8m"
HASH_DIM = 1024


class EmbedderError(RuntimeError):
    """The configured embedding backend cannot be loaded or called."""


@runtime_checkable
class Embedder(Protocol):
    name: str  # backend + model identifier; store it with the index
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


def _check_texts(texts: Sequence[str]) -> list[str]:
    if isinstance(texts, str):
        raise TypeError("embed_passages takes a sequence of strings, not one string")
    return list(texts)


# --------------------------------------------------------------------------
# hash backend
# --------------------------------------------------------------------------


class HashEmbedder:
    """Hashed character 2- and 3-grams. Deterministic and dependency-free.

    Lexical only: it matches shared surface characters, so an English question
    cannot find a Japanese passage. It exists so the pipeline and the tests run
    without a model, and as a last resort if the model cannot be fetched.
    """

    def __init__(self, dim: int = HASH_DIM) -> None:
        self.dim = dim
        self.name = f"hash:char-ngram-v1:{dim}"

    def _vector(self, text: str) -> np.ndarray:
        norm = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        grams = Counter(norm[i : i + n] for n in (2, 3) for i in range(len(norm) - n + 1))
        if not grams:
            grams = Counter([norm or "\x00"])  # keep the unit-norm contract
        vec = np.zeros(self.dim, dtype=np.float32)
        for gram, count in grams.items():
            h = zlib.crc32(gram.encode("utf-8"))
            vec[h % self.dim] += (1.0 if h & 0x80000000 else -1.0) * count**0.5
        if not vec.any():  # every feature cancelled out; vanishingly rare
            vec[zlib.crc32(norm.encode("utf-8")) % self.dim] = 1.0
        return vec

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        texts = _check_texts(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2_normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])[0]


# --------------------------------------------------------------------------
# local backend (ONNX Runtime)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """How to run one embedding model locally from its ONNX export."""

    model_id: str
    dim: int | None  # None: take it from the model output
    max_tokens: int  # inputs beyond this are truncated (and logged)
    pooling: str  # "mean" | "cls"
    query_prefix: str = ""
    passage_prefix: str = ""
    onnx_repo: str = ""  # defaults to model_id
    onnx_file: str = "onnx/model.onnx"
    onnx_revision: str | None = None  # pinned commit; None = latest
    tokenizer_repo: str = ""  # defaults to model_id
    tokenizer_revision: str | None = None


# Long-context models are capped at 1024 tokens: chunks are <= 500 characters,
# and the cap bounds latency and memory if an oversized text slips through.
MODEL_SPECS: dict[str, ModelSpec] = {
    spec.model_id: spec
    for spec in (
        ModelSpec(
            model_id="hotchpotch/bekko-embedding-v1-a8m",
            dim=384,
            max_tokens=1024,
            pooling="mean",
            onnx_revision="c721113d59a1d91b447450324f51c4b3332c924a",
            tokenizer_revision="c721113d59a1d91b447450324f51c4b3332c924a",
        ),
        ModelSpec(
            model_id="hotchpotch/bekko-embedding-v1-a25m",
            dim=384,
            max_tokens=1024,
            pooling="mean",
            onnx_revision="44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c",
            tokenizer_revision="44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c",
        ),
        ModelSpec(
            model_id="intfloat/multilingual-e5-small",
            dim=384,
            max_tokens=512,
            pooling="mean",
            query_prefix="query: ",
            passage_prefix="passage: ",
            onnx_revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
            tokenizer_revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        ),
        ModelSpec(
            model_id="cl-nagoya/ruri-v3-30m",
            dim=256,
            max_tokens=1024,
            pooling="mean",
            query_prefix="検索クエリ: ",
            passage_prefix="検索文書: ",
            onnx_repo="onnx-community/ruri-v3-30m-ONNX",
            onnx_revision="1b41a27f31213fc55a9c4653c067770e39406408",
            tokenizer_revision="24899e5de370b56d179604a007c0d727bf144504",
        ),
        ModelSpec(
            model_id="ibm-granite/granite-embedding-97m-multilingual-r2",
            dim=384,
            max_tokens=1024,
            pooling="cls",
            onnx_revision="835ad14087e140460703cf0fae09f97d469d65c2",
            tokenizer_revision="835ad14087e140460703cf0fae09f97d469d65c2",
        ),
    )
}


def _hf_fetch(repo: str, filename: str, revision: str | None) -> str:
    """Path of a Hub file, from the local cache when present (no network)."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, filename, revision=revision, local_files_only=True)
    except Exception:
        pass  # not cached yet: download it once
    try:
        return hf_hub_download(repo, filename, revision=revision)
    except Exception as exc:
        raise EmbedderError(
            f"Cannot fetch {filename!r} from Hugging Face repo {repo!r} "
            f"(revision {revision or 'latest'}): {type(exc).__name__}: {exc}. "
            "The model is not in the local cache and the download failed. "
            "Connect to the network and retry, or set EMBED_BACKEND=hash to run "
            "without a model (the index must then be rebuilt)."
        ) from exc


class OnnxEmbedder:
    """A transformer embedding model on CPU through ONNX Runtime."""

    def __init__(self, spec: ModelSpec, *, batch_size: int = 16, threads: int = 0) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise EmbedderError(
                "EMBED_BACKEND=local needs onnxruntime, tokenizers and "
                f"huggingface-hub ({exc}). Run `uv sync`, or set EMBED_BACKEND=hash."
            ) from exc

        if spec.pooling not in ("mean", "cls"):
            raise EmbedderError(f"Unknown pooling {spec.pooling!r} for {spec.model_id}")
        self.spec = spec
        self.batch_size = batch_size
        onnx_path = _hf_fetch(spec.onnx_repo or spec.model_id, spec.onnx_file, spec.onnx_revision)
        self._tokenizer_path = _hf_fetch(
            spec.tokenizer_repo or spec.model_id, "tokenizer.json", spec.tokenizer_revision
        )
        try:
            self._tokenizer = Tokenizer.from_file(self._tokenizer_path)
            self._tokenizer.no_padding()
            self._tokenizer.enable_truncation(max_length=spec.max_tokens)
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.log_severity_level = 3
            self._session = ort.InferenceSession(
                onnx_path, sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise EmbedderError(
                f"Cannot load embedding model {spec.model_id} from {onnx_path}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        self._pad_id = next(
            (i for t in ("<pad>", "[PAD]") if (i := self._tokenizer.token_to_id(t)) is not None), 0
        )
        self._input_names = {i.name for i in self._session.get_inputs()}
        outputs = [o.name for o in self._session.get_outputs()]
        self._output_name = next(
            (n for n in ("sentence_embedding", "last_hidden_state", "token_embeddings") if n in outputs),
            outputs[0],
        )
        self._plain_tokenizer = None  # built on demand by count_tokens()

        probe = self._encode(["warm-up"])  # also pays the first-inference cost now
        if spec.dim is not None and probe.shape[1] != spec.dim:
            raise EmbedderError(
                f"{spec.model_id} produced {probe.shape[1]}-dim vectors, expected {spec.dim}"
            )
        self.dim = int(probe.shape[1])
        revision = (spec.onnx_revision or "latest")[:8]
        self.name = f"local:{spec.model_id}@{revision}"
        if (spec.query_prefix, spec.passage_prefix) != _registry_prefixes(spec.model_id):
            tag = zlib.crc32(f"{spec.query_prefix}\x00{spec.passage_prefix}".encode("utf-8"))
            self.name += f"+prefix{tag:08x}"

    def count_tokens(self, texts: Sequence[str], *, kind: str = "passage") -> list[int]:
        """Untruncated token counts, prefix included (to measure truncation)."""
        if self._plain_tokenizer is None:
            from tokenizers import Tokenizer

            self._plain_tokenizer = Tokenizer.from_file(self._tokenizer_path)
            self._plain_tokenizer.no_padding()
            self._plain_tokenizer.no_truncation()
        prefix = self.spec.query_prefix if kind == "query" else self.spec.passage_prefix
        encodings = self._plain_tokenizer.encode_batch([prefix + t for t in texts])
        return [len(e.ids) for e in encodings]

    def _encode(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        truncated = sum(1 for e in encodings if e.overflowing)
        if truncated:
            log.warning(
                "%d of %d texts exceeded %d tokens and were truncated for %s",
                truncated, len(texts), self.spec.max_tokens, self.spec.model_id,
            )
        lengths = np.array([len(e.ids) for e in encodings])
        order = np.argsort(lengths, kind="stable")  # similar lengths share a batch
        vectors: np.ndarray | None = None
        for start in range(0, len(texts), self.batch_size):
            rows = order[start : start + self.batch_size]
            width = int(lengths[rows].max())
            ids = np.full((len(rows), width), self._pad_id, dtype=np.int64)
            mask = np.zeros((len(rows), width), dtype=np.int64)
            for r, i in enumerate(rows):
                ids[r, : lengths[i]] = encodings[i].ids
                mask[r, : lengths[i]] = 1
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            feeds = {k: v for k, v in feeds.items() if k in self._input_names}
            out = self._session.run([self._output_name], feeds)[0]
            if out.ndim == 3:
                if self.spec.pooling == "cls":
                    out = out[:, 0]
                else:
                    weights = mask[:, :, None].astype(np.float32)
                    out = (out * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1.0)
            if vectors is None:
                vectors = np.zeros((len(texts), out.shape[1]), dtype=np.float32)
            vectors[rows] = out
        assert vectors is not None
        return _l2_normalise(vectors)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        texts = _check_texts(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode([self.spec.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.spec.query_prefix + text])[0]


def _registry_prefixes(model_id: str) -> tuple[str, str]:
    spec = MODEL_SPECS.get(model_id)
    return (spec.query_prefix, spec.passage_prefix) if spec else ("", "")


def _generic_spec(model_id: str) -> ModelSpec:
    """Spec for an unregistered model: read pooling and length from its repo."""
    pooling, max_tokens = "mean", 512
    try:
        with open(_hf_fetch(model_id, "1_Pooling/config.json", None), encoding="utf-8") as fh:
            if json.load(fh).get("pooling_mode_cls_token"):
                pooling = "cls"
    except EmbedderError:
        log.warning("%s: no 1_Pooling/config.json; assuming mean pooling", model_id)
    try:
        with open(_hf_fetch(model_id, "sentence_bert_config.json", None), encoding="utf-8") as fh:
            max_tokens = min(int(json.load(fh).get("max_seq_length", 512)), 1024)
    except EmbedderError:
        log.warning("%s: no sentence_bert_config.json; assuming a 512-token limit", model_id)
    return ModelSpec(model_id=model_id, dim=None, max_tokens=max_tokens, pooling=pooling)


# --------------------------------------------------------------------------
# api backend (OpenAI-compatible /v1/embeddings)
# --------------------------------------------------------------------------


def _embeddings_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/embeddings"):
        return url
    return url + ("/embeddings" if url.endswith("/v1") else "/v1/embeddings")


class ApiEmbedder:
    """An OpenAI-compatible embeddings endpoint. Needs the network per call."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "",
        *,
        query_prefix: str = "",
        passage_prefix: str = "",
        batch_size: int = 64,
        timeout: float = 30.0,
    ) -> None:
        if not base_url:
            raise EmbedderError("EMBED_BACKEND=api requires EMBED_BASE_URL")
        if not model:
            raise EmbedderError(
                "EMBED_BACKEND=api requires EMBED_MODEL: set it to the provider's "
                "embedding model name"
            )
        self.model = model
        self.url = _embeddings_url(base_url)
        self._api_key = api_key
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self.batch_size = batch_size
        self.timeout = timeout
        self.name = f"api:{model}"
        if query_prefix or passage_prefix:
            tag = zlib.crc32(f"{query_prefix}\x00{passage_prefix}".encode("utf-8"))
            self.name += f"+prefix{tag:08x}"
        self.dim = int(self._request(["dimension probe"]).shape[1])  # also checks auth

    def _request(self, texts: list[str]) -> np.ndarray:
        import urllib.error
        import urllib.request

        body = json.dumps({"model": self.model, "input": texts, "encoding_format": "float"})
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(self.url, data=body.encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise EmbedderError(
                f"Embeddings API {self.url} returned HTTP {exc.code} for model "
                f"{self.model!r}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise EmbedderError(f"Embeddings API {self.url} failed: {exc}") from exc
        try:
            rows = sorted(payload["data"], key=lambda row: row["index"])
            matrix = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbedderError(
                f"Embeddings API {self.url} returned an unexpected payload: "
                f"{str(payload)[:300]}"
            ) from exc
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise EmbedderError(
                f"Embeddings API {self.url} returned shape {matrix.shape} for "
                f"{len(texts)} inputs"
            )
        return _l2_normalise(matrix)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        texts = [self._passage_prefix + t for t in _check_texts(texts)]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batches = [
            self._request(texts[i : i + self.batch_size])
            for i in range(0, len(texts), self.batch_size)
        ]
        return np.concatenate(batches, axis=0)

    def embed_query(self, text: str) -> np.ndarray:
        return self._request([self._query_prefix + text])[0]


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------

_CACHE: dict[tuple, Embedder] = {}


def get_embedder() -> Embedder:
    """The embedder configured by the environment (one instance per config)."""
    env = os.environ
    backend = (env.get("EMBED_BACKEND") or DEFAULT_BACKEND).strip().lower()
    model = (env.get("EMBED_MODEL") or "").strip()
    query_prefix = env.get("EMBED_QUERY_PREFIX")
    passage_prefix = env.get("EMBED_PASSAGE_PREFIX")
    base_url = (env.get("EMBED_BASE_URL") or "").strip()
    api_key = (env.get("EMBED_API_KEY") or "").strip()
    threads = int(env.get("EMBED_THREADS") or 0)

    key = (backend, model, query_prefix, passage_prefix, base_url, api_key, threads)
    if key in _CACHE:
        return _CACHE[key]

    embedder: Embedder
    if backend == "hash":
        embedder = HashEmbedder()
    elif backend == "local":
        model = model or DEFAULT_MODEL
        spec = MODEL_SPECS.get(model) or _generic_spec(model)
        if query_prefix is not None:
            spec = replace(spec, query_prefix=query_prefix)
        if passage_prefix is not None:
            spec = replace(spec, passage_prefix=passage_prefix)
        embedder = OnnxEmbedder(spec, threads=threads)
    elif backend == "api":
        embedder = ApiEmbedder(
            model,
            base_url,
            api_key,
            query_prefix=query_prefix or "",
            passage_prefix=passage_prefix or "",
        )
    else:
        raise EmbedderError(
            f"Unknown EMBED_BACKEND={backend!r}; expected 'local', 'api' or 'hash'"
        )
    _CACHE[key] = embedder
    return embedder
