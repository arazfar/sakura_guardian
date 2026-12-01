"""kb.retrieve: vector and keyword rankings fused by reciprocal rank."""

import shutil
from pathlib import Path

import pytest

from kb import retrieve
from kb.embedder import HashEmbedder
from kb.ingest import ingest
from kb.store import GraphStore
from sakura_guardian.config import DEMO_CORPUS_ROOT

FIXTURES = DEMO_CORPUS_ROOT / "acme"
CLIENT = "架空商事"
MEMO = "MEM-20261120-01"  # access: manager


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "clients"
    shutil.copytree(FIXTURES, root / CLIENT)
    ingest(root / CLIENT, tmp_path / "data", HashEmbedder())
    with GraphStore.open_client(tmp_path / "data", CLIENT) as opened:
        yield opened


# --------------------------------------------------------------------------- fuse


def test_fuse_puts_an_id_both_rankings_hold_above_ids_only_one_holds():
    # c is last in one ranking and first in the other; b and d tie and fall back to id order.
    fused = retrieve.fuse([["a", "b", "c"], ["c", "d"]])
    assert [node_id for node_id, _ in fused] == ["c", "a", "b", "d"]


def test_fuse_scores_are_the_sum_of_reciprocal_ranks():
    assert dict(retrieve.fuse([["a"], ["b", "a"]])) == pytest.approx({"a": 1 / 61 + 1 / 62, "b": 1 / 61})


def test_fuse_of_empty_rankings_is_empty():
    assert retrieve.fuse([[], []]) == []


# --------------------------------------------------------------------------- hybrid_search


def test_the_chunk_both_searches_rank_first_comes_first(store):
    hits = retrieve.hybrid_search(store, "値引き率は?", "管理職", HashEmbedder())
    assert hits[0].node_id == f"chunk:{MEMO}#000"
    assert hits[0].chunk["doc_id"] == MEMO and "値引き率は最大12%" in hits[0].chunk["text"]
    assert (hits[0].vector_rank, hits[0].keyword_rank) == (1, 1)
    assert hits[0].score == pytest.approx(2 / 61)


def test_a_question_keyword_search_cannot_match_is_still_answered_by_vectors(store):
    # English words over Japanese documents: no keyword hit at all.
    hits = retrieve.hybrid_search(store, "delivery date", "管理職", HashEmbedder(), k=3)
    assert [hit.vector_rank for hit in hits] == [1, 2, 3]
    assert [hit.keyword_rank for hit in hits] == [None, None, None]


def test_at_most_k_hits_are_returned_best_first(store):
    hits = retrieve.hybrid_search(store, "納期", "管理職", HashEmbedder(), k=4)
    scores = [hit.score for hit in hits]
    assert len(hits) == 4 and scores == sorted(scores, reverse=True)


def test_a_chunk_the_role_may_not_read_is_never_returned(store):
    for role in ("営業", "技術"):
        hits = retrieve.hybrid_search(store, "値引き率は?", role, HashEmbedder(), k=100)
        assert hits and all(hit.chunk["doc_id"] != MEMO for hit in hits)


def test_an_unknown_role_gets_nothing(store):
    assert retrieve.hybrid_search(store, "納期", "社長", HashEmbedder()) == []
