"""GET /knowledge/search: document search, scoped by the bearer token like every other read."""

from __future__ import annotations

import pytest

from kb.embedder import HashEmbedder
from sakura_guardian.config import CLIENT_NAMES
from sakura_guardian.importer import rebuild_knowledge

ACME_DOCS = {
    "CHT-20261119-01",
    "EML-20261112-02",
    "EML-20261118-01",
    "MEM-20261120-01",
    "MIN-20261110-01",
    "SPC-20261105-01",
}
HARBOR_DOCS = {"HBR-EML-20261124-01", "HBR-MIN-20261112-01", "HBR-SPC-20261118-01"}
# Text found only in one client's documents.
ACME_ONLY = ("架空商事", "GPU", "2027年2月15日", "値引き率", "単相200V")
HARBOR_ONLY = ("ハーバー工業", "無線LAN", "2027年6月30日", "フォークリフト", "単相100V")
EVERYTHING = 25  # the cap on k: more than either client's passages, so a search returns them all


@pytest.fixture
def hash_backend(monkeypatch):
    """The server asks ``get_embedder()`` for its embedder: make that the HashEmbedder."""
    monkeypatch.setenv("EMBED_BACKEND", "hash")


@pytest.fixture
def knowledge(harness, hash_backend):
    """The API harness, with each client's knowledge base built from its own seeded documents."""
    for client in CLIENT_NAMES:
        rebuild_knowledge(harness.client(client), HashEmbedder())
    return harness


def _search(harness, client, **params):
    return harness.get(client, "/knowledge/search", params=params)


def _doc_ids(response) -> set[str]:
    return {hit["doc_id"] for hit in response.json()["results"]}


def test_search_returns_the_best_passage_with_only_what_a_reader_needs(knowledge):
    response = _search(knowledge, "acme", q="値引き率は?")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    results = response.json()["results"]
    assert len(results) == 5
    assert all(set(hit) == {"doc_id", "title", "source", "date", "text"} for hit in results)
    first = results[0]
    assert "値引き率は最大12%" in first.pop("text")
    assert first == {
        "doc_id": "MEM-20261120-01",
        "title": "価格方針メモ(社外秘・管理職限定)",
        "source": "document",
        "date": "2026-11-20",
    }


def test_the_same_question_is_answered_from_each_tokens_own_documents_only(knowledge):
    acme = _search(knowledge, "acme", q="納期は？", k=EVERYTHING)
    harbor = _search(knowledge, "harbor", q="納期は？", k=EVERYTHING)
    assert _doc_ids(acme) == ACME_DOCS and _doc_ids(harbor) == HARBOR_DOCS
    assert all(phrase in acme.text for phrase in ACME_ONLY)
    assert all(phrase in harbor.text for phrase in HARBOR_ONLY)
    assert not any(phrase in acme.text for phrase in HARBOR_ONLY)
    assert not any(phrase in harbor.text for phrase in ACME_ONLY)
    # Each client's own delivery date is its best answer.
    assert "2027年2月15日" in _search(knowledge, "acme", q="納期は？", k=1).text
    assert "2027年6月30日" in _search(knowledge, "harbor", q="納期は？", k=1).text


def test_asking_in_the_other_clients_words_finds_none_of_its_passages(knowledge):
    for client, own_docs, other_phrases in (("harbor", HARBOR_DOCS, ACME_ONLY), ("acme", ACME_DOCS, HARBOR_ONLY)):
        for k in (1, 5, EVERYTHING):
            response = _search(knowledge, client, q=" ".join(other_phrases), k=k)
            assert response.status_code == 200
            assert _doc_ids(response) and _doc_ids(response) <= own_docs
            answered = "".join(hit["title"] + hit["text"] for hit in response.json()["results"])
            assert not any(phrase in answered for phrase in other_phrases)


def test_caller_hints_cannot_select_another_clients_knowledge_base(knowledge):
    hints = {
        "q": "納期",
        "k": EVERYTHING,
        "client": "acme",
        "client_id": "acme",
        "folder": str(knowledge.client("acme").documents_dir),
        "database": str(knowledge.client("acme").knowledge_path),
        "role": "管理職",
    }
    response = knowledge.get(
        "harbor",
        "/knowledge/search",
        params=hints,
        headers={"X-Client": "acme", "X-Client-Folder": str(knowledge.client("acme").documents_dir)},
    )
    assert response.status_code == 200
    assert _doc_ids(response) == HARBOR_DOCS
    assert not any(phrase in response.text for phrase in ACME_ONLY)


def test_missing_or_wrong_credentials_are_401_whatever_else_is_sent(knowledge):
    for headers in ({}, {"Authorization": "Bearer not-a-token"}, {"Authorization": "Basic anything"}):
        for params in ({"q": "納期"}, {"q": "納期", "k": 99}, {}):  # a bad request is still a 401 first
            response = knowledge.http.get("/knowledge/search", params=params, headers=headers)
            assert response.status_code == 401
            assert response.json() == {"detail": "Invalid or missing credentials"}


def test_k_sets_how_many_passages_come_back_and_is_capped(knowledge):
    assert len(_search(knowledge, "acme", q="納期").json()["results"]) == 5
    assert len(_search(knowledge, "acme", q="納期", k=3).json()["results"]) == 3
    assert len(_search(knowledge, "harbor", q="納期", k=EVERYTHING).json()["results"]) < EVERYTHING
    for bad in ({"q": "納期", "k": 26}, {"q": "納期", "k": 0}, {"q": ""}, {}, {"q": "納" * 201}):
        assert _search(knowledge, "acme", **bad).status_code == 422


def test_a_client_without_a_knowledge_base_gets_a_generic_503_and_the_other_still_answers(harness, hash_backend):
    rebuild_knowledge(harness.client("harbor"), HashEmbedder())
    response = _search(harness, "acme", q="納期")
    assert response.status_code == 503
    assert response.json() == {"detail": "Knowledge base unavailable"}
    assert not harness.client("acme").knowledge_path.exists()  # a read creates nothing
    assert _doc_ids(_search(harness, "harbor", q="納期")) <= HARBOR_DOCS  # and never falls back to another client's


def test_a_knowledge_base_built_with_another_embedder_gets_a_generic_503(harness, hash_backend):
    rebuild_knowledge(harness.client("acme"), HashEmbedder(dim=512))
    response = _search(harness, "acme", q="納期")
    assert response.status_code == 503
    assert response.json() == {"detail": "Knowledge base unavailable"}


def test_an_unreadable_knowledge_file_gets_a_generic_503(knowledge):
    knowledge.client("acme").knowledge_path.write_bytes(b"not a knowledge base")
    response = _search(knowledge, "acme", q="納期")
    assert response.status_code == 503
    assert response.json() == {"detail": "Knowledge base unavailable"}


def test_the_server_address_opens_the_page(harness):
    redirect = harness.http.get("/", follow_redirects=False)
    assert redirect.status_code == 307 and redirect.headers["location"] == "/knowledge/ui/"
    page = harness.http.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")


@pytest.mark.model
def test_the_demo_over_http_with_the_real_model(harness, monkeypatch):
    monkeypatch.delenv("EMBED_BACKEND", raising=False)
    for client in CLIENT_NAMES:
        rebuild_knowledge(harness.client(client))

    def shown(client: str, question: str) -> list[dict]:
        return _search(harness, client, q=question).json()["results"]  # five passages, as on the page

    def has(hits: list[dict], doc_id: str, phrase: str) -> bool:
        return any(hit["doc_id"] == doc_id and phrase in hit["text"] for hit in hits)

    delivery = shown("acme", "架空商事案件の納期は？")
    assert len(delivery) == 5 and delivery[0]["doc_id"] == "MIN-20261110-01" and "納期は2027年2月15日" in delivery[0]["text"]
    assert has(shown("acme", "顧客の電源要件は？"), "SPC-20261105-01", "単相200V 30A")
    meeting = shown("acme", "前回の会議の決定事項と次のアクションは？")
    assert has(meeting, "MIN-20261110-01", "決定事項") and has(meeting, "MIN-20261110-01", "アクションアイテム")
    assert has(shown("acme", "保守契約の条件は誰に聞けばいい？"), "CHT-20261119-01", "保守契約の条件")

    # The same questions with Harbor's token are answered from Harbor's documents only.
    harbor_delivery = shown("harbor", "架空商事案件の納期は？")
    assert {hit["doc_id"] for hit in harbor_delivery} <= HARBOR_DOCS
    assert has(harbor_delivery, "HBR-MIN-20261112-01", "納期は2027年6月30日")
    assert has(shown("harbor", "顧客の電源要件は？"), "HBR-SPC-20261118-01", "単相100V 15A")
    everything = _search(harness, "acme", q="納期", k=EVERYTHING)
    assert _doc_ids(everything) == ACME_DOCS and not any(phrase in everything.text for phrase in HARBOR_ONLY)
