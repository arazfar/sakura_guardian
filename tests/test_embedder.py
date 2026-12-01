"""Embedder tests.

Contract tests run on the ``hash`` backend and a stub HTTP server, with no
model download:

    uv run --no-sync pytest tests/test_embedder.py -q -m "not model"

Tests marked ``model`` load the real default model (downloaded on first use):

    uv run --no-sync pytest tests/test_embedder.py -q -m model
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from kb import embedder as emb
from kb.embedder import ApiEmbedder, Embedder, EmbedderError, HashEmbedder, get_embedder
from sakura_guardian.config import DEMO_CORPUS_ROOT

REPO = Path(__file__).resolve().parents[1]
CORPUS = DEMO_CORPUS_ROOT / "acme"
ENV_KEYS = (
    "EMBED_BACKEND",
    "EMBED_MODEL",
    "EMBED_BASE_URL",
    "EMBED_API_KEY",
    "EMBED_QUERY_PREFIX",
    "EMBED_PASSAGE_PREFIX",
    "EMBED_THREADS",
)

DISCOUNT = "標準価格からの値引き率は最大12%まで承認する。"
DELIVERY = "納期は2027年2月15日とすることで合意した。"
MAINTENANCE = "社内ポータルの検証環境をメンテナンスのため停止します。"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(emb, "_CACHE", {})


@pytest.fixture
def hash_embedder(monkeypatch) -> Embedder:
    monkeypatch.setenv("EMBED_BACKEND", "hash")
    return get_embedder()


def fixture_passages() -> list[tuple[str, str]]:
    """(doc_id, paragraph) for every paragraph of the fixture corpus."""
    passages = []
    for path in sorted(CORPUS.rglob("*.md")):
        body = path.read_text(encoding="utf-8").split("---", 2)[2]
        passages += [(path.stem, p.strip()) for p in body.split("\n\n") if p.strip()]
    return passages


def assert_unit_rows(matrix: np.ndarray) -> None:
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=-1), 1.0, atol=1e-5)


# --------------------------------------------------------------------------
# contract, on the hash backend
# --------------------------------------------------------------------------


def test_hash_backend_satisfies_protocol(hash_embedder):
    assert isinstance(hash_embedder, Embedder)
    assert isinstance(hash_embedder, HashEmbedder)
    assert hash_embedder.name.startswith("hash:")
    assert hash_embedder.dim > 0


def test_passages_shape_dtype_and_normalisation(hash_embedder):
    matrix = hash_embedder.embed_passages([DISCOUNT, DELIVERY, MAINTENANCE])
    assert matrix.shape == (3, hash_embedder.dim)
    assert_unit_rows(matrix)


def test_query_shape_dtype_and_normalisation(hash_embedder):
    vector = hash_embedder.embed_query("値引き率は？")
    assert vector.shape == (hash_embedder.dim,)
    assert_unit_rows(vector)


def test_empty_input_gives_zero_rows(hash_embedder):
    matrix = hash_embedder.embed_passages([])
    assert matrix.shape == (0, hash_embedder.dim)
    assert matrix.dtype == np.float32


def test_blank_text_is_still_a_unit_vector(hash_embedder):
    assert_unit_rows(hash_embedder.embed_passages(["", "   ", "あ"]))


def test_a_bare_string_is_rejected(hash_embedder):
    with pytest.raises(TypeError):
        hash_embedder.embed_passages(DISCOUNT)


def test_deterministic_and_independent_of_batch(hash_embedder):
    batch = hash_embedder.embed_passages([DISCOUNT, DELIVERY, MAINTENANCE])
    np.testing.assert_array_equal(batch, hash_embedder.embed_passages([DISCOUNT, DELIVERY, MAINTENANCE]))
    np.testing.assert_array_equal(batch[1], HashEmbedder().embed_passages([DELIVERY])[0])
    np.testing.assert_array_equal(batch[1], hash_embedder.embed_query(DELIVERY))


def test_hash_vectors_are_stable_across_processes(hash_embedder):
    code = (
        "from kb.embedder import HashEmbedder; import sys;"
        "sys.stdout.write(HashEmbedder().embed_query('納期は2027年3月1日').tobytes().hex())"
    )
    env = {**os.environ, "PYTHONHASHSEED": "12345", "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout == hash_embedder.embed_query("納期は2027年3月1日").tobytes().hex()


def test_query_is_closest_to_the_passage_it_shares_words_with(hash_embedder):
    matrix = hash_embedder.embed_passages([DISCOUNT, DELIVERY, MAINTENANCE])
    assert int(np.argmax(matrix @ hash_embedder.embed_query("値引き率は？"))) == 0
    assert int(np.argmax(matrix @ hash_embedder.embed_query("納期はいつ？"))) == 1


def test_hash_ignores_width_and_case_variants(hash_embedder):
    a, b = hash_embedder.embed_passages(["ＧＰＵサーバ 200V", "gpuサーバ 200v"])
    assert float(a @ b) == pytest.approx(1.0, abs=1e-6)


def test_hash_finds_fixture_passage_for_a_japanese_query(hash_embedder):
    passages = fixture_passages()
    matrix = hash_embedder.embed_passages([text for _, text in passages])
    doc_id, text = passages[int(np.argmax(matrix @ hash_embedder.embed_query("値引き率は？")))]
    assert doc_id == "MEM-20261120-01"
    assert "値引き率" in text


# --------------------------------------------------------------------------
# selection and failure modes
# --------------------------------------------------------------------------


def test_same_config_returns_the_same_instance(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "hash")
    assert get_embedder() is get_embedder()


def test_unknown_backend_fails_loudly(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "magic")
    with pytest.raises(EmbedderError, match="magic"):
        get_embedder()


def test_api_backend_requires_base_url_and_model(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "api")
    with pytest.raises(EmbedderError, match="EMBED_BASE_URL"):
        get_embedder()
    monkeypatch.setenv("EMBED_BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(EmbedderError, match="EMBED_MODEL"):
        get_embedder()


def test_local_backend_does_not_fall_back_when_the_model_is_unavailable(monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")

    def unavailable(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unavailable)
    monkeypatch.setenv("EMBED_BACKEND", "local")
    with pytest.raises(EmbedderError, match="bekko-embedding-v1-a8m"):
        get_embedder()


def test_import_does_not_load_heavy_libraries():
    code = (
        "import sys, kb.embedder;"
        "heavy = [m for m in ('onnxruntime', 'tokenizers', 'huggingface_hub', 'torch') if m in sys.modules];"
        "sys.exit(1 if heavy else 0)"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


# --------------------------------------------------------------------------
# api backend against a stub OpenAI-compatible server
# --------------------------------------------------------------------------


class _StubHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self):  # noqa: N802 (http.server API)
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "payload": payload}
        )
        if payload["model"] == "missing-model":
            body, status = json.dumps({"error": {"message": "model not found"}}), 404
        else:
            # Unnormalised vectors that encode the text length, returned in
            # reverse order to check that rows are re-ordered by `index`.
            data = [
                {"index": i, "embedding": [float(len(text)), 1.0, 0.0, 0.0]}
                for i, text in enumerate(payload["input"])
            ]
            body, status = json.dumps({"data": data[::-1]}), 200
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def log_message(self, *args):
        pass


@pytest.fixture
def stub_api():
    _StubHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_api_backend_contract(monkeypatch, stub_api):
    monkeypatch.setenv("EMBED_BACKEND", "api")
    monkeypatch.setenv("EMBED_BASE_URL", stub_api + "/v1")
    monkeypatch.setenv("EMBED_API_KEY", "secret")
    monkeypatch.setenv("EMBED_MODEL", "some-embedding-model")
    monkeypatch.setenv("EMBED_QUERY_PREFIX", "query: ")
    embedder = get_embedder()
    assert isinstance(embedder, ApiEmbedder)
    assert embedder.name.startswith("api:some-embedding-model")
    assert embedder.dim == 4

    embedder.batch_size = 2
    texts = ["a", "bbb", "ccccc", "ddddddd", "eeeeeeeee"]
    matrix = embedder.embed_passages(texts)
    assert matrix.shape == (5, 4)
    assert_unit_rows(matrix)
    expected = np.array([[len(t), 1.0, 0.0, 0.0] for t in texts], dtype=np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(matrix, expected, atol=1e-6)  # order survived the shuffle
    assert embedder.embed_passages([]).shape == (0, 4)

    query = embedder.embed_query("q")
    assert query.shape == (4,)
    assert_unit_rows(query)

    calls = _StubHandler.requests
    assert {c["path"] for c in calls} == {"/v1/embeddings"}
    assert {c["auth"] for c in calls} == {"Bearer secret"}
    assert [len(c["payload"]["input"]) for c in calls] == [1, 2, 2, 1, 1]  # probe, 3 batches, query
    assert calls[-1]["payload"]["input"] == ["query: q"]
    assert calls[1]["payload"]["input"] == ["a", "bbb"]  # no passage prefix configured


def test_api_backend_accepts_a_base_url_without_v1(stub_api):
    assert ApiEmbedder("m", stub_api).url.endswith("/v1/embeddings")
    assert ApiEmbedder("m", stub_api + "/v1/").url.endswith("/v1/embeddings")


def test_api_errors_are_loud(stub_api):
    with pytest.raises(EmbedderError, match="404"):
        ApiEmbedder("missing-model", stub_api + "/v1")
    with pytest.raises(EmbedderError, match="failed"):
        ApiEmbedder("m", "http://127.0.0.1:9/v1", timeout=2)


# --------------------------------------------------------------------------
# the real model
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model_embedder():
    saved = {k: os.environ.pop(k) for k in ENV_KEYS if k in os.environ}
    try:
        return get_embedder()  # defaults: local backend, DEFAULT_MODEL
    finally:
        os.environ.update(saved)


@pytest.fixture(scope="module")
def model_index(model_embedder):
    passages = fixture_passages()
    return passages, model_embedder.embed_passages([text for _, text in passages])


def top_passage(embedder, index, question: str) -> tuple[str, str]:
    passages, matrix = index
    return passages[int(np.argmax(matrix @ embedder.embed_query(question)))]


@pytest.mark.model
def test_model_contract(model_embedder, model_index):
    passages, matrix = model_index
    assert model_embedder.name.startswith(f"local:{emb.DEFAULT_MODEL}@")
    assert model_embedder.dim == emb.MODEL_SPECS[emb.DEFAULT_MODEL].dim
    assert matrix.shape == (len(passages), model_embedder.dim)
    assert_unit_rows(matrix)
    query = model_embedder.embed_query("納期は？")
    assert query.shape == (model_embedder.dim,)
    assert_unit_rows(query)
    assert model_embedder.embed_passages([]).shape == (0, model_embedder.dim)


@pytest.mark.model
@pytest.mark.parametrize(
    ("question", "doc_id", "needle"),
    [
        ("値引き率は？", "MEM-20261120-01", "値引き率は最大12%"),
        ("出荷が遅れた理由は何ですか？", "EML-20261118-01", "供給遅延"),
        ("サーバールームの温度はどの範囲に保つべき？", "SPC-20261105-01", "吸気温度"),
    ],
)
def test_model_ranks_the_right_passage_first_for_japanese(model_embedder, model_index, question, doc_id, needle):
    top_doc, top_text = top_passage(model_embedder, model_index, question)
    assert top_doc == doc_id
    assert needle in top_text


@pytest.mark.model
@pytest.mark.parametrize(
    ("question", "doc_id", "needle"),
    [
        ("What is the maximum discount rate?", "MEM-20261120-01", "値引き率は最大12%"),
        ("Why was the shipment delayed?", "EML-20261118-01", "供給遅延"),
        ("When is the staging environment down for maintenance?", "EML-20261112-02", "11月14日"),
    ],
)
def test_model_ranks_the_right_passage_first_for_english(model_embedder, model_index, question, doc_id, needle):
    top_doc, top_text = top_passage(model_embedder, model_index, question)
    assert top_doc == doc_id
    assert needle in top_text


@pytest.mark.model
def test_model_output_does_not_depend_on_batch_padding(model_embedder, model_index):
    passages, matrix = model_index
    longest = max(range(len(passages)), key=lambda i: len(passages[i][1]))
    shortest = min(range(len(passages)), key=lambda i: len(passages[i][1]))
    for i in (longest, shortest):
        alone = model_embedder.embed_passages([passages[i][1]])[0]
        np.testing.assert_allclose(alone, matrix[i], atol=1e-4)


@pytest.mark.model
def test_model_truncates_oversized_text_with_a_warning(model_embedder, caplog):
    with caplog.at_level("WARNING", logger="kb.embedder"):
        vector = model_embedder.embed_passages(["電源要件 " * 3000])[0]
    assert_unit_rows(vector)
    assert "truncated" in caplog.text


@pytest.mark.model
def test_cached_model_loads_and_embeds_without_network(model_embedder, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    fresh = emb.OnnxEmbedder(emb.MODEL_SPECS[emb.DEFAULT_MODEL])
    np.testing.assert_allclose(fresh.embed_query("納期は？"), model_embedder.embed_query("納期は？"), atol=1e-5)
