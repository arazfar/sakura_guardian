"""kb.store: keyword and vector search over one SQLite file."""

import sqlite3

import numpy as np
import pytest

from kb.models import Chunk, Document
from kb.store import Store, search_terms


def _doc(doc_id: str, body: str, date: str) -> Document:
    return Document(
        id=doc_id, source="document", date=date, project="GPU案件",
        title=f"{doc_id} title", body=body, path=f"documents/{doc_id}.md",
    )  # fmt: skip


def _chunk(doc: Document, seq: int, start: int, end: int) -> Chunk:
    text = doc.body[start:end]
    return Chunk(chunk_id=f"{doc.id}#{seq:03d}", doc_id=doc.id, text=text, embed_text=text)


SPEC = _doc("SPC-1", "納期は2027年2月15日とする。電源は200V 30Aを4系統用意する。", "2026-11-10")
MEMO = _doc("MEM-1", "値引き率は最大12%まで承認する。納期の話ではない。", "2026-11-20")
DOCS = [SPEC, MEMO]
CHUNKS = [_chunk(SPEC, 0, 0, 17), _chunk(SPEC, 1, 17, len(SPEC.body)), _chunk(MEMO, 0, 0, len(MEMO.body))]
# One axis per chunk, so the query vector AXIS[i] picks out exactly CHUNKS[i].
VECTORS = np.eye(3, 4, dtype=np.float32)
AXIS = np.eye(4, dtype=np.float32)


@pytest.fixture
def path(tmp_path):
    Store.build(tmp_path / "kb.sqlite", DOCS, CHUNKS, VECTORS, "test:eye")
    return tmp_path / "kb.sqlite"


@pytest.fixture
def store(path):
    with Store(path) as opened:
        yield opened


def test_search_terms_bigrams_japanese_and_keeps_latin_runs_whole():
    assert search_terms("納期は？") == ["納期", "期は"]
    assert search_terms("GPUサーバ 200V") == ["gpu", "サー", "ーバ", "200v"]
    assert search_terms("ＧＰＵ") == ["gpu"]  # full-width folds to ASCII
    assert search_terms("…、。") == []


def test_keyword_search_matches_two_character_japanese_terms_best_first(store):
    assert store.keyword_search("納期", k=10) == ["SPC-1#000", "MEM-1#000"]
    assert store.keyword_search("電源", k=10) == ["SPC-1#001"]
    assert store.keyword_search("値引き率 納期", k=1) == ["MEM-1#000"]
    assert store.keyword_search("？？", k=10) == []


def test_vector_search_returns_the_nearest_chunks_best_first(store):
    assert store.vector_search(AXIS[2], k=1) == ["MEM-1#000"]
    assert store.vector_search(AXIS[1], k=10) == ["SPC-1#001", "MEM-1#000", "SPC-1#000"]  # ties in id order


def test_a_passage_carries_its_text_and_its_documents_title_source_and_date(store):
    passage = store.passage("SPC-1#001")
    assert passage.text == "電源は200V 30Aを4系統用意する。"
    assert (passage.chunk_id, passage.doc_id) == ("SPC-1#001", "SPC-1")
    assert (passage.title, passage.source, passage.date) == ("SPC-1 title", "document", "2026-11-10")


def test_check_embedder_refuses_another_embedder_even_at_the_same_dimension(store):
    store.check_embedder("test:eye")
    with pytest.raises(ValueError, match="built with the embedder 'test:eye', not 'test:other-model'"):
        store.check_embedder("test:other-model")


def test_build_wants_one_vector_per_chunk_and_a_document_for_every_chunk(tmp_path):
    with pytest.raises(ValueError, match="one vector per chunk"):
        Store.build(tmp_path / "kb.sqlite", DOCS, CHUNKS, VECTORS[:2], "test:eye")
    with pytest.raises(Exception, match="FOREIGN KEY"):
        Store.build(tmp_path / "kb.sqlite", [SPEC], CHUNKS, VECTORS, "test:eye")  # MEM-1's chunk has no document
    assert list(tmp_path.iterdir()) == []  # nothing half-written is left behind


def test_a_failed_build_keeps_the_previous_file(path):
    before = path.read_bytes()
    with pytest.raises(Exception):
        Store.build(path, DOCS + [SPEC], CHUNKS, VECTORS, "test:broken")  # duplicate document id
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == ["kb.sqlite"]


def test_build_replaces_the_whole_file_whatever_was_there(path):
    extra = _doc("NEW-1", "保守契約の追加情報はこちら。", "2026-11-25")
    Store.build(path, [extra], [_chunk(extra, 0, 0, len(extra.body))], VECTORS[:1], "test:eye")
    with Store(path) as store:
        assert store.keyword_search("追加情報", k=10) == ["NEW-1#000"]
        assert store.keyword_search("納期", k=10) == []  # the old documents are gone
    path.write_bytes(b"not a knowledge base")
    Store.build(path, DOCS, CHUNKS, VECTORS, "test:eye")
    with Store(path) as store:
        assert store.keyword_search("電源", k=10) == ["SPC-1#001"]


def test_build_replaces_a_database_in_another_format_even_while_it_is_open(tmp_path):
    # An earlier version kept other tables in a write-ahead-log database at the same path.
    path = tmp_path / "kb.sqlite"
    old = sqlite3.connect(path)
    old.execute("PRAGMA journal_mode = WAL")
    old.executescript(
        """CREATE TABLE nodes (id TEXT PRIMARY KEY, label TEXT NOT NULL, access TEXT, props TEXT NOT NULL);
           CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
           CREATE VIRTUAL TABLE chunk_terms USING fts5(node_id UNINDEXED, terms);
           INSERT INTO meta VALUES ('embedder', 'test:eye'), ('client', 'acme');
           INSERT INTO nodes VALUES ('chunk:OLD-1#000', 'Chunk', 'manager', '{}');"""
    )
    assert {p.name for p in tmp_path.iterdir()} == {"kb.sqlite", "kb.sqlite-wal", "kb.sqlite-shm"}
    try:
        Store.build(path, DOCS, CHUNKS, VECTORS, "test:eye")
        with Store(path) as store:
            assert store.keyword_search("納期", k=10) == ["SPC-1#000", "MEM-1#000"]
            assert store.vector_search(AXIS[2], k=1) == ["MEM-1#000"]
            assert store.passage("SPC-1#001").title == "SPC-1 title"
    finally:
        old.close()
    with sqlite3.connect(path) as conn:
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "nodes" not in tables and {"documents", "chunks", "meta"} <= tables


def test_an_empty_knowledge_base_answers_nothing(tmp_path):
    Store.build(tmp_path / "kb.sqlite", [], [], np.zeros((0, 4), dtype=np.float32), "test:eye")
    with Store(tmp_path / "kb.sqlite") as store:
        assert store.keyword_search("納期", k=10) == []
        assert store.vector_search(AXIS[0], k=10) == []


def test_a_store_is_read_only_and_searching_leaves_every_file_as_it_was(tmp_path):
    folder = tmp_path / "顧客 データ #1?"  # the path goes into a URI: spaces, Japanese, "#" and "?" must survive
    Store.build(folder / "acme 知識.sqlite", DOCS, CHUNKS, VECTORS, "test:eye")
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert list(before) == ["acme 知識.sqlite"]
    with Store(folder / "acme 知識.sqlite") as store:
        store.check_embedder("test:eye")
        assert store.keyword_search("納期", k=10) == ["SPC-1#000", "MEM-1#000"]
        assert store.vector_search(AXIS[1], k=1) == ["SPC-1#001"]
        assert store.passage("SPC-1#001").doc_id == "SPC-1"
        for write in (
            "INSERT INTO meta (key, value) VALUES ('x', 'y')",
            "DELETE FROM chunks",
            "UPDATE documents SET title = 'changed'",
            "CREATE TABLE extra (x)",
        ):
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                store._conn.execute(write)
        assert {path.name: path.read_bytes() for path in folder.iterdir()} == before  # while it is open
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before  # and after it is closed


def test_opening_a_missing_file_fails_and_creates_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        Store(tmp_path / "missing.sqlite")
    assert not (tmp_path / "missing.sqlite").exists()
