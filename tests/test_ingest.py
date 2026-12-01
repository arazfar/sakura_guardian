"""kb.ingest: a folder of documents becomes one knowledge-base file."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kb.embedder import HashEmbedder
from kb.ingest import ingest
from kb.metadata import MetadataError
from kb.store import Store

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "corpus"
MEMO = "MEM-20261120-01"  # access: manager

NEW_DOC = """---
id: NEW-001
source: document
doc_type: memo
date: 2026-11-21
author: 伊藤 花子
author_role: 営業
project: 架空商事 GPUサーバ導入案件
access: all
---
# 保守契約メモ

保守契約は平日9時から18時のオンサイト対応とする。
"""


@pytest.fixture
def folder(tmp_path) -> Path:
    """A copy of the fixture documents that a test may add to."""
    return Path(shutil.copytree(FIXTURES, tmp_path / "documents"))


def test_ingest_reads_every_document_under_the_folder_into_one_file(folder, tmp_path):
    db = tmp_path / "data" / "kb.sqlite"  # the folder for the file is created
    assert ingest(folder, db, HashEmbedder()) == (6, 21)
    assert [path.name for path in db.parent.iterdir()] == ["kb.sqlite"]
    with Store(db) as store:
        assert store.keyword_search("単相200V", "営業", k=1) == ["SPC-20261105-01#005"]


def test_the_restricted_memo_is_invisible_to_non_managers_on_every_read_path(folder, tmp_path):
    db = tmp_path / "kb.sqlite"
    ingest(folder, db, HashEmbedder())
    query = HashEmbedder().embed_query("値引き率は?")
    with Store(db) as store:
        assert store.keyword_search("値引き率は?", "管理職", k=100)[0] == f"{MEMO}#000"
        assert store.vector_search(query, "管理職", k=100)[0] == f"{MEMO}#000"
        for role in ("営業", "技術"):
            assert MEMO not in str(store.keyword_search("値引き率は?", role, k=100))
            assert MEMO not in str(store.vector_search(query, role, k=100))
            assert store.passage(f"{MEMO}#000", role) is None


def test_ingesting_again_picks_up_a_new_document(folder, tmp_path):
    db = tmp_path / "kb.sqlite"
    ingest(folder, db, HashEmbedder())
    with Store(db) as store:
        assert not any(i.startswith("NEW-001") for i in store.keyword_search("オンサイト", "営業", k=10))
    (folder / "documents" / "NEW-001.md").write_text(NEW_DOC, encoding="utf-8")
    assert ingest(folder, db, HashEmbedder()) == (7, 22)
    with Store(db) as store:
        assert store.keyword_search("オンサイト", "営業", k=10)[0] == "NEW-001#000"


def test_a_bad_or_empty_folder_fails_loudly_and_leaves_the_old_file_alone(folder, tmp_path):
    db = tmp_path / "kb.sqlite"
    ingest(folder, db, HashEmbedder())
    before = db.read_bytes()
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no documents"):
        ingest(tmp_path / "empty", db, HashEmbedder())
    (folder / "broken.md").write_text("no front-matter here\n", encoding="utf-8")
    with pytest.raises(MetadataError, match="broken.md"):
        ingest(folder, db, HashEmbedder())
    assert db.read_bytes() == before


def test_the_command_line_builds_the_file_and_reports_what_it_did(tmp_path, monkeypatch):
    db = tmp_path / "kb.sqlite"
    monkeypatch.setenv("EMBED_BACKEND", "hash")
    command = [sys.executable, "-m", "kb.ingest", str(FIXTURES), "--db", str(db)]
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.startswith(f"6 documents, 21 passages -> {db}")
    failed = subprocess.run([*command[:3], str(tmp_path / "missing"), "--db", str(db)], cwd=REPO, capture_output=True, text=True)
    assert failed.returncode == 1 and "ingest failed" in failed.stderr and "Traceback" not in failed.stderr
