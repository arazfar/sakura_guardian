"""kb.store: keyword and vector search over one SQLite file, filtered by role in SQL."""

import numpy as np
import pytest

from kb.models import Chunk, Document
from kb.store import Store, search_terms


def _doc(doc_id: str, access: str, body: str, date: str) -> Document:
    return Document(
        id=doc_id, source="document", doc_type="memo", date=date, author="佐藤 健",
        author_role="営業", project="GPU案件", access=access, title=f"{doc_id} title",
        body=body, path=f"documents/{doc_id}.md",
    )  # fmt: skip


def _chunk(doc: Document, seq: int, start: int, end: int) -> Chunk:
    text = doc.body[start:end]
    return Chunk(
        chunk_id=f"{doc.id}#{seq:03d}", doc_id=doc.id, seq=seq, text=text,
        char_start=start, char_end=end, section="", embed_text=text,
    )  # fmt: skip


PUBLIC = _doc("PUB-1", "all", "納期は2027年2月15日とする。電源は200V 30Aを4系統用意する。", "2026-11-10")
SECRET = _doc("SEC-1", "manager", "値引き率は最大12%まで承認する。納期の話ではない。", "2026-11-20")
DOCS = [PUBLIC, SECRET]
CHUNKS = [_chunk(PUBLIC, 0, 0, 17), _chunk(PUBLIC, 1, 17, len(PUBLIC.body)), _chunk(SECRET, 0, 0, len(SECRET.body))]
# One axis per chunk, so the query vector AXIS[i] picks out exactly CHUNKS[i].
VECTORS = np.eye(3, 4, dtype=np.float32)
AXIS = np.eye(4, dtype=np.float32)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "kb.sqlite", create=True) as s:
        s.rebuild(DOCS, CHUNKS, VECTORS, "test:eye")
        yield s


def test_search_terms_bigrams_japanese_and_keeps_latin_runs_whole():
    assert search_terms("納期は？") == ["納期", "期は"]
    assert search_terms("GPUサーバ 200V") == ["gpu", "サー", "ーバ", "200v"]
    assert search_terms("ＧＰＵ") == ["gpu"]  # full-width folds to ASCII
    assert search_terms("…、。") == []


def test_keyword_search_matches_two_character_japanese_terms(store):
    assert store.keyword_search("納期", "管理職", k=10)[0] == "PUB-1#000"
    assert store.keyword_search("電源", "営業", k=10)[0] == "PUB-1#001"
    assert store.keyword_search("？？", "営業", k=10) == []


def test_keyword_search_filters_restricted_chunks_before_ranking(store):
    assert store.keyword_search("値引き率", "管理職", k=1) == ["SEC-1#000"]
    for role in ("営業", "技術"):
        assert "SEC-1#000" not in store.keyword_search("値引き率 納期", role, k=10)
    # k is applied after the role filter: the one allowed hit is still returned.
    assert store.keyword_search("値引き率 承認 納期", "営業", k=1)[0].startswith("PUB-1")


def test_vector_search_filters_restricted_chunks_before_ranking(store):
    secret = AXIS[2]  # exactly the restricted chunk's vector
    assert store.vector_search(secret, "管理職", k=1) == ["SEC-1#000"]
    for role in ("営業", "技術"):
        assert store.vector_search(secret, role, k=10) == ["PUB-1#000", "PUB-1#001"]
    assert store.vector_search(AXIS[1], "営業", k=1) == ["PUB-1#001"]


def test_a_passage_carries_its_text_and_its_documents_title_source_and_date(store):
    passage = store.passage("PUB-1#001", "技術")
    assert passage.text == "電源は200V 30Aを4系統用意する。"
    assert (passage.chunk_id, passage.doc_id) == ("PUB-1#001", "PUB-1")
    assert (passage.title, passage.source, passage.date) == ("PUB-1 title", "document", "2026-11-10")
    assert store.passage("NOPE#000", "管理職") is None


def test_a_restricted_passage_cannot_be_read_by_id_either(store):
    assert store.passage("SEC-1#000", "営業") is None
    assert store.passage("SEC-1#000", "技術") is None
    assert "12%" in store.passage("SEC-1#000", "管理職").text


@pytest.mark.parametrize("role", ["intern", "社長", "", "all"])
def test_an_unknown_role_reads_nothing(store, role):
    assert store.keyword_search("納期", role, k=10) == []
    assert store.vector_search(AXIS[0], role, k=10) == []
    assert store.passage("PUB-1#000", role) is None


def test_a_document_with_an_unknown_access_level_is_readable_by_nobody(tmp_path):
    odd = _doc("ODD-1", "secret", "納期の話。", "2026-11-21")
    with Store(tmp_path / "kb.sqlite", create=True) as s:
        s.rebuild([odd], [_chunk(odd, 0, 0, len(odd.body))], VECTORS[:1], "test:eye")
        for role in ("営業", "技術", "管理職"):
            assert s.keyword_search("納期", role, k=10) == []
            assert s.vector_search(AXIS[0], role, k=10) == []
            assert s.passage("ODD-1#000", role) is None


def test_check_embedder_refuses_another_embedder_even_at_the_same_dimension(store):
    store.check_embedder("test:eye")
    with pytest.raises(ValueError, match="built with the embedder 'test:eye', not 'test:other-model'"):
        store.check_embedder("test:other-model")


def test_rebuild_wants_one_vector_per_chunk_and_a_document_for_every_chunk(store):
    with pytest.raises(ValueError, match="one vector per chunk"):
        store.rebuild(DOCS, CHUNKS, VECTORS[:2], "test:eye")
    with pytest.raises(Exception, match="FOREIGN KEY"):
        store.rebuild([PUBLIC], CHUNKS, VECTORS, "test:eye")  # SEC-1's chunk has no document


def test_a_failed_rebuild_keeps_the_previous_contents(store):
    with pytest.raises(Exception):
        store.rebuild(DOCS + [PUBLIC], CHUNKS, VECTORS, "test:broken")  # duplicate document id
    store.check_embedder("test:eye")
    assert store.keyword_search("納期", "管理職", k=10)[0] == "PUB-1#000"


def test_rebuild_replaces_everything_and_other_connections_see_it(tmp_path):
    path = tmp_path / "kb.sqlite"
    extra = _doc("PUB-2", "all", "保守契約の追加情報はこちら。", "2026-11-25")
    with Store(path, create=True) as writer:
        writer.rebuild(DOCS, CHUNKS, VECTORS, "test:eye")
        with Store(path) as reader:
            assert reader.keyword_search("追加情報", "営業", k=10) == []
            writer.rebuild([extra], [_chunk(extra, 0, 0, len(extra.body))], VECTORS[:1], "test:eye")
            assert reader.keyword_search("追加情報", "営業", k=10) == ["PUB-2#000"]
            assert reader.keyword_search("納期", "管理職", k=10) == []  # the old documents are gone


def test_opening_a_missing_file_for_reading_fails_and_creates_nothing(tmp_path):
    with pytest.raises(FileNotFoundError, match="kb.ingest"):
        Store(tmp_path / "missing.sqlite")
    assert not (tmp_path / "missing.sqlite").exists()
