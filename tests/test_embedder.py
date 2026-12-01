"""Embedder tests.

The contract is tested on the hash embedder, with no model:

    uv run pytest tests/test_embedder.py -m "not model"

Tests marked ``model`` load the real model (downloaded on first use):

    uv run pytest tests/test_embedder.py -m model
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kb import embedder as emb
from kb.embedder import Embedder, HashEmbedder, OnnxEmbedder, get_embedder
from sakura_guardian.demo import DEMO_DOCUMENTS

REPO = Path(__file__).resolve().parents[1]
CORPUS = DEMO_DOCUMENTS / "acme"

DISCOUNT = "標準価格からの値引き率は最大12%まで承認する。"
DELIVERY = "納期は2027年2月15日とすることで合意した。"
MAINTENANCE = "社内ポータルの検証環境をメンテナンスのため停止します。"


@pytest.fixture
def hash_embedder() -> Embedder:
    return HashEmbedder()


@pytest.fixture
def nothing_loaded():
    """``get_embedder`` keeps what it loaded for the life of the process: start each test without it."""
    emb._load.cache_clear()
    yield
    emb._load.cache_clear()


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


def test_the_name_says_which_embedder_and_which_size(hash_embedder):
    assert hash_embedder.name == "hash:char-ngram-v1:1024" and hash_embedder.dim == 1024
    assert HashEmbedder(dim=512).name != hash_embedder.name  # other vectors, other name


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
    doc_id, text = passages[int(np.argmax(matrix @ hash_embedder.embed_query("電源コネクタの形状は？")))]
    assert doc_id == "SPC-20261105-01"
    assert "電源コネクタの形状はNEMA L6-30" in text


# --------------------------------------------------------------------------
# choosing the embedder
# --------------------------------------------------------------------------


def test_the_environment_can_choose_the_hash_embedder_and_it_is_loaded_once(monkeypatch, nothing_loaded):
    monkeypatch.setenv("EMBED_BACKEND", "hash")
    assert isinstance(get_embedder(), HashEmbedder)
    assert get_embedder() is get_embedder()


def test_an_unknown_backend_fails_loudly(monkeypatch, nothing_loaded):
    monkeypatch.setenv("EMBED_BACKEND", "magic")
    with pytest.raises(ValueError, match="magic"):
        get_embedder()


def test_the_default_does_not_fall_back_to_hash_when_the_model_is_unavailable(monkeypatch, nothing_loaded):
    def unavailable(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(emb, "hf_hub_download", unavailable)
    monkeypatch.delenv("EMBED_BACKEND", raising=False)
    with pytest.raises(OSError, match="no network"):
        get_embedder()


# --------------------------------------------------------------------------
# the real model
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model_embedder():
    return OnnxEmbedder()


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
    assert model_embedder.name == "local:hotchpotch/bekko-embedding-v1-a8m@c721113d"
    assert model_embedder.dim == 384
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
        ("ラックの耐荷重は？", "SPC-20261105-01", "耐荷重は1ラックあたり1,000kg以上"),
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
        ("What connector type is required for power?", "SPC-20261105-01", "NEMA L6-30"),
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
def test_model_truncates_oversized_text_instead_of_failing(model_embedder):
    oversized = model_embedder.embed_passages(["電源要件 " * 3000])[0]
    assert_unit_rows(oversized)
    # Only the first MAX_TOKENS tokens are read, so text beyond them changes nothing.
    np.testing.assert_allclose(oversized, model_embedder.embed_passages(["電源要件 " * 6000])[0], atol=1e-5)


@pytest.mark.model
def test_cached_model_loads_and_embeds_without_network(model_embedder, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    fresh = OnnxEmbedder()
    np.testing.assert_allclose(fresh.embed_query("納期は？"), model_embedder.embed_query("納期は？"), atol=1e-5)
