"""kb.retrieve: vector and keyword rankings fused by reciprocal rank."""

from pathlib import Path

import pytest

from kb import retrieve
from kb.embedder import HashEmbedder, OnnxEmbedder
from kb.ingest import ingest
from kb.store import Store
from sakura_guardian.demo import DEMO_DOCUMENTS

FIXTURES = DEMO_DOCUMENTS / "acme"


@pytest.fixture
def store(tmp_path):
    ingest(FIXTURES, tmp_path / "kb.sqlite", HashEmbedder())
    with Store(tmp_path / "kb.sqlite") as opened:
        yield opened


# --------------------------------------------------------------------------- fuse


def test_fuse_puts_an_id_both_rankings_hold_above_ids_only_one_holds():
    # c is last in one ranking and first in the other; b and d tie and fall back to id order.
    assert retrieve.fuse([["a", "b", "c"], ["c", "d"]]) == ["c", "a", "b", "d"]


def test_fuse_orders_by_the_sum_of_reciprocal_ranks():
    # a: 1/61 + 1/63, b: 1/62 + 1/62, c: 1/63 + 1/61 -> a and c tie just above b.
    assert retrieve.fuse([["a", "b", "c"], ["c", "b", "a"]]) == ["a", "c", "b"]


def test_fuse_of_empty_rankings_is_empty():
    assert retrieve.fuse([[], []]) == []


# --------------------------------------------------------------------------- hybrid_search


def test_the_chunk_both_searches_rank_first_comes_first(store):
    first = retrieve.hybrid_search(store, "値引き率は?", HashEmbedder())[0]
    assert (first.chunk_id, first.doc_id) == ("MEM-20261120-01#000", "MEM-20261120-01")
    assert "値引き率は最大12%" in first.text
    assert (first.title, first.source, first.date) == ("価格方針メモ(社外秘・管理職限定)", "document", "2026-11-20")


def test_a_question_keyword_search_cannot_match_is_still_answered_by_vectors(store):
    # English words over Japanese documents: no keyword hit at all.
    assert store.keyword_search("delivery date", k=30) == []
    assert len(retrieve.hybrid_search(store, "delivery date", HashEmbedder(), k=3)) == 3


def test_at_most_k_passages_are_returned(store):
    assert len(retrieve.hybrid_search(store, "納期", HashEmbedder())) == retrieve.TOP_K == 5
    assert len(retrieve.hybrid_search(store, "納期", HashEmbedder(), k=2)) == 2
    assert len(retrieve.hybrid_search(store, "納期", HashEmbedder(), k=100)) == 21  # every passage there is


def test_searching_with_another_embedder_than_the_one_ingested_with_is_refused(store):
    with pytest.raises(ValueError, match="built with the embedder"):
        retrieve.hybrid_search(store, "納期", HashEmbedder(dim=512))


# --------------------------------------------------------------------------- the demo questions, real model


@pytest.fixture(scope="module")
def model_store(tmp_path_factory):
    path = tmp_path_factory.mktemp("kb") / "kb.sqlite"
    embedder = OnnxEmbedder()
    ingest(FIXTURES, path, embedder)
    with Store(path) as opened:
        yield opened, embedder


def _shown(model_store, question: str) -> list[tuple[str, str]]:
    """(document id, text) of the five passages the page shows for a question."""
    store, embedder = model_store
    return [(passage.doc_id, passage.text) for passage in retrieve.hybrid_search(store, question, embedder, k=5)]


def _has(shown: list[tuple[str, str]], doc_id: str, needle: str) -> bool:
    return any(shown_id == doc_id and needle in text for shown_id, text in shown)


@pytest.mark.model
def test_the_delivery_date_question_puts_the_minutes_first(model_store):
    doc_id, text = _shown(model_store, "架空商事案件の納期は？")[0]
    assert doc_id == "MIN-20261110-01" and "納期は2027年2月15日" in text


@pytest.mark.model
def test_the_power_question_shows_the_requirement_buried_in_the_spec(model_store):
    assert _has(_shown(model_store, "顧客の電源要件は？"), "SPC-20261105-01", "単相200V 30A")


@pytest.mark.model
def test_the_meeting_question_shows_the_decisions_and_the_action_items(model_store):
    shown = _shown(model_store, "前回の会議の決定事項と次のアクションは？")
    assert _has(shown, "MIN-20261110-01", "決定事項") and _has(shown, "MIN-20261110-01", "アクションアイテム")


@pytest.mark.model
def test_the_maintenance_question_shows_the_chat_that_mentions_it(model_store):
    assert _has(_shown(model_store, "保守契約の条件は誰に聞けばいい？"), "CHT-20261119-01", "保守契約の条件")


@pytest.mark.model
def test_an_english_question_finds_the_japanese_passage(model_store):
    doc_id, text = _shown(model_store, "What is the delivery date?")[0]
    assert doc_id == "MIN-20261110-01" and "納期は2027年2月15日" in text
