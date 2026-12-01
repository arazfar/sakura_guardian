"""kb.ingest: a folder of documents becomes one knowledge-base file."""

import shutil
from pathlib import Path

import pytest

from kb.embedder import HashEmbedder
from kb.ingest import ingest
from kb.metadata import MetadataError
from kb.store import Store
from sakura_guardian.demo import DEMO_DOCUMENTS

FIXTURES = DEMO_DOCUMENTS / "acme"

NEW_DOC = """---
id: NEW-001
source: document
doc_type: memo
date: 2026-11-21
author: 伊藤 花子
project: 架空商事 GPUサーバ導入案件
---
# 保守契約メモ

保守契約は平日9時から18時のオンサイト対応とする。
"""


@pytest.fixture
def folder(tmp_path) -> Path:
    """A copy of the sample documents that a test may change."""
    return Path(shutil.copytree(FIXTURES, tmp_path / "documents"))


def test_ingest_reads_every_document_under_the_folder_into_one_file(folder, tmp_path):
    db = tmp_path / "data" / "kb.sqlite"  # the folder for the file is created
    assert ingest(folder, db, HashEmbedder()) == (5, 18)
    assert [path.name for path in db.parent.iterdir()] == ["kb.sqlite"]
    with Store(db) as store:
        assert store.keyword_search("単相200V", k=1) == ["SPC-20261105-01#005"]


def test_ingesting_again_picks_up_added_and_removed_documents(folder, tmp_path):
    db = tmp_path / "kb.sqlite"
    ingest(folder, db, HashEmbedder())
    (folder / "documents" / "NEW-001.md").write_text(NEW_DOC, encoding="utf-8")
    (folder / "emails" / "EML-20261112-02.md").unlink()
    assert ingest(folder, db, HashEmbedder()) == (5, 18)
    with Store(db) as store:
        assert store.keyword_search("オンサイト", k=10)[0] == "NEW-001#000"
        assert not any(chunk_id.startswith("EML-20261112-02") for chunk_id in store.keyword_search("メンテナンス", k=100))


def test_an_empty_folder_gives_an_empty_knowledge_base(folder, tmp_path):
    db = tmp_path / "kb.sqlite"
    ingest(folder, db, HashEmbedder())
    (tmp_path / "empty").mkdir()
    assert ingest(tmp_path / "empty", db, HashEmbedder()) == (0, 0)
    with Store(db) as store:
        assert store.keyword_search("納期", k=100) == []


def test_a_bad_document_or_a_missing_folder_fails_loudly_and_leaves_the_old_file_alone(folder, tmp_path):
    db = tmp_path / "kb.sqlite"
    ingest(folder, db, HashEmbedder())
    before = db.read_bytes()
    with pytest.raises(MetadataError, match="not a directory"):
        ingest(tmp_path / "missing", db, HashEmbedder())
    (folder / "broken.md").write_text("no front-matter here\n", encoding="utf-8")
    with pytest.raises(MetadataError, match="broken.md"):
        ingest(folder, db, HashEmbedder())
    assert db.read_bytes() == before
