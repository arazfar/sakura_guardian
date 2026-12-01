"""GET /knowledge/search: kb retrieval, scoped by the bearer token like every other read."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from kb.embedder import HashEmbedder
from kb.ingest import ingest
from sakura_guardian.config import DEMO_CORPUS_ROOT
from sakura_guardian.knowledge import knowledge_dir

FIXTURES = DEMO_CORPUS_ROOT / "acme"
ACME_DOCS = {
    "CHT-20261119-01",
    "EML-20261112-02",
    "EML-20261118-01",
    "MEM-20261120-01",
    "MIN-20261110-01",
    "SPC-20261105-01",
}
MEMO = "MEM-20261120-01"  # access: manager

HARBOR_DOC = """---
id: HARBOR-001
source: document
doc_type: memo
date: 2026-11-21
author: 伊藤 花子
author_role: 営業
project: ハーバー工業 ネットワーク更改
access: all
---
# ハーバー工業 打ち合わせメモ

ハーバー工業の納期は2027年6月30日とする。ファイアウォールは2台構成で冗長化する。
"""


@pytest.fixture
def hash_backend(monkeypatch):
    """The server asks ``get_embedder()`` for its embedder: make that the HashEmbedder."""
    monkeypatch.setenv("EMBED_BACKEND", "hash")


@pytest.fixture
def documents(tmp_path) -> Path:
    """One folder of documents per client, each with different content."""
    root = tmp_path / "documents"
    shutil.copytree(FIXTURES, root / "acme")
    (root / "harbor" / "documents").mkdir(parents=True)
    (root / "harbor" / "documents" / "HARBOR-001.md").write_text(HARBOR_DOC, encoding="utf-8")
    return root


@pytest.fixture
def knowledge(harness, documents, hash_backend):
    """The API harness, with a knowledge base built for each client."""
    for client in ("acme", "harbor"):
        ingest(documents / client, knowledge_dir(harness.settings), HashEmbedder())
    return harness


def _search(harness, client, **params):
    return harness.get(client, "/knowledge/search", params=params)


def _doc_ids(response) -> set[str]:
    return {hit["doc_id"] for hit in response.json()["results"]}


def test_search_returns_the_best_chunk_with_its_source_and_ranks(knowledge):
    response = _search(knowledge, "acme", q="値引き率は?", role="管理職")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    first = response.json()["results"][0]
    assert "値引き率は最大12%" in first.pop("text")
    assert first.pop("score") == pytest.approx(2 / 61)
    assert first.pop("char_end") > first.pop("char_start") >= 0
    assert first == {
        "chunk_id": f"{MEMO}#000",
        "doc_id": MEMO,
        "title": "価格方針メモ(社外秘・管理職限定)",
        "source": "document",
        "doc_type": "memo",
        "date": "2026-11-20",
        "author": "鈴木 一郎",
        "section": "",
        "vector_rank": 1,
        "keyword_rank": 1,
    }


def test_each_token_reads_only_its_own_clients_knowledge_base(knowledge):
    params = {"q": "納期 ファイアウォール 電源", "role": "管理職", "k": 25}  # terms from both clients
    acme, harbor = _search(knowledge, "acme", **params), _search(knowledge, "harbor", **params)
    assert _doc_ids(acme) and _doc_ids(acme) <= ACME_DOCS
    assert _doc_ids(harbor) == {"HARBOR-001"}
    assert "ハーバー" not in acme.text and "架空商事" not in harbor.text


def test_caller_hints_cannot_select_another_clients_knowledge_base(knowledge):
    response = knowledge.get(
        "harbor",
        "/knowledge/search",
        params={"q": "納期", "role": "管理職", "k": 25, "client": "acme", "database": "acme.sqlite"},
        headers={"X-Client": "acme"},
    )
    assert _doc_ids(response) == {"HARBOR-001"}


def test_a_restricted_chunk_is_returned_only_to_a_role_that_may_read_it(knowledge):
    for role in ("営業", "技術"):
        response = _search(knowledge, "acme", q="値引き率は?", role=role, k=25)
        assert response.status_code == 200
        assert _doc_ids(response) and MEMO not in _doc_ids(response)
        assert "12%" not in response.text
    assert MEMO in _doc_ids(_search(knowledge, "acme", q="値引き率は?", role="管理職"))


def test_an_unknown_or_missing_role_is_rejected(knowledge):
    assert _search(knowledge, "acme", q="納期", role="社長").status_code == 422
    assert _search(knowledge, "acme", q="納期").status_code == 422


def test_missing_or_wrong_credentials_are_401_whatever_else_is_sent(knowledge):
    for headers in ({}, {"Authorization": "Bearer not-a-token"}):
        for params in ({"q": "納期", "role": "管理職"}, {}):  # a bad request is still a 401 first
            response = knowledge.http.get("/knowledge/search", params=params, headers=headers)
            assert response.status_code == 401
            assert response.json() == {"detail": "Invalid or missing credentials"}


def test_k_sets_how_many_chunks_come_back_and_is_capped(knowledge):
    assert len(_search(knowledge, "acme", q="納期", role="管理職").json()["results"]) == 8
    assert len(_search(knowledge, "acme", q="納期", role="管理職", k=3).json()["results"]) == 3
    assert _search(knowledge, "acme", q="納期", role="管理職", k=26).status_code == 422


def test_a_client_without_a_knowledge_base_gets_a_generic_503(harness, hash_backend):
    response = _search(harness, "acme", q="納期", role="管理職")
    assert response.status_code == 503
    assert response.json() == {"detail": "Knowledge base unavailable"}
    assert not knowledge_dir(harness.settings).exists()  # a read creates nothing


def test_a_graph_file_built_for_another_client_is_refused(knowledge):
    directory = knowledge_dir(knowledge.settings)
    shutil.copy(directory / "acme.sqlite", directory / "harbor.sqlite")
    response = _search(knowledge, "harbor", q="納期", role="管理職")
    assert response.status_code == 503 and "架空商事" not in response.text


def test_a_knowledge_base_built_with_another_embedder_gets_a_generic_503(harness, documents, hash_backend):
    ingest(documents / "acme", knowledge_dir(harness.settings), HashEmbedder(dim=512))
    response = _search(harness, "acme", q="納期", role="管理職")
    assert response.status_code == 503
    assert response.json() == {"detail": "Knowledge base unavailable"}
