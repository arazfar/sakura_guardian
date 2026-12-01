"""kb.retrieve: vector and keyword rankings fused by reciprocal rank."""

from pathlib import Path

import pytest

from kb import retrieve
from kb.embedder import HashEmbedder, OnnxEmbedder
from kb.ingest import ingest
from kb.store import Store

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"
MEMO = "MEM-20261120-01"  # access: manager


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
    first = retrieve.hybrid_search(store, "値引き率は?", "管理職", HashEmbedder())[0]
    assert first.chunk_id == f"{MEMO}#000" and first.doc_id == MEMO
    assert "値引き率は最大12%" in first.text
    assert (first.title, first.source, first.date) == ("価格方針メモ(社外秘・管理職限定)", "document", "2026-11-20")


def test_a_question_keyword_search_cannot_match_is_still_answered_by_vectors(store):
    # English words over Japanese documents: no keyword hit at all.
    assert store.keyword_search("delivery date", "管理職", k=30) == []
    assert len(retrieve.hybrid_search(store, "delivery date", "管理職", HashEmbedder(), k=3)) == 3


def test_at_most_k_passages_are_returned(store):
    assert len(retrieve.hybrid_search(store, "納期", "管理職", HashEmbedder())) == retrieve.TOP_K
    assert len(retrieve.hybrid_search(store, "納期", "管理職", HashEmbedder(), k=4)) == 4


def test_a_passage_the_role_may_not_read_is_never_returned(store):
    for role in ("営業", "技術"):
        passages = retrieve.hybrid_search(store, "値引き率は?", role, HashEmbedder(), k=100)
        assert passages and all(passage.doc_id != MEMO for passage in passages)
        assert "12%" not in "".join(passage.text for passage in passages)


def test_an_unknown_role_gets_nothing(store):
    assert retrieve.hybrid_search(store, "納期", "社長", HashEmbedder()) == []


def test_searching_with_another_embedder_than_the_one_ingested_with_is_refused(store):
    with pytest.raises(ValueError, match="built with the embedder"):
        retrieve.hybrid_search(store, "納期", "管理職", HashEmbedder(dim=512))


# --------------------------------------------------------------------------- the demo questions, real model


@pytest.fixture(scope="module")
def model_store(tmp_path_factory):
    path = tmp_path_factory.mktemp("kb") / "kb.sqlite"
    embedder = OnnxEmbedder()
    ingest(FIXTURES, path, embedder)
    with Store(path) as opened:
        yield opened, embedder


@pytest.mark.model
@pytest.mark.parametrize(
    ("question", "doc_id", "needle"),
    [
        ("架空商事案件の納期は？", "MIN-20261110-01", "納期は2027年2月15日"),
        ("What is the delivery date?", "MIN-20261110-01", "納期は2027年2月15日"),
        ("顧客の電源要件は？", "SPC-20261105-01", "単相200V 30A"),
        ("前回の会議の決定事項と次のアクションは？", "MIN-20261110-01", "決定事項"),
        ("保守契約の条件は誰に聞けばいい？", "CHT-20261119-01", "保守契約の条件"),
        ("値引き率は？", MEMO, "値引き率は最大12%"),
    ],
)
def test_each_demo_question_gets_its_passage_first(model_store, question, doc_id, needle):
    store, embedder = model_store
    first = retrieve.hybrid_search(store, question, "管理職", embedder)[0]
    assert first.doc_id == doc_id and needle in first.text


@pytest.mark.model
@pytest.mark.parametrize("role", ["営業", "技術"])
def test_the_discount_question_never_reaches_the_restricted_memo(model_store, role):
    store, embedder = model_store
    passages = retrieve.hybrid_search(store, "値引き率は？", role, embedder, k=100)
    assert passages and all(passage.doc_id != MEMO for passage in passages)
    assert "12%" not in "".join(passage.text for passage in passages)
