"""The demo: seeded documents, one-client knowledge builds, and `sakura-guardian demo start`."""

from __future__ import annotations

import hashlib
import shutil
import sqlite3

import pytest
from fastapi.testclient import TestClient

from kb.embedder import HashEmbedder
from kb.metadata import MetadataError
from kb.store import Store
from sakura_guardian import cli
from sakura_guardian.config import CLIENT_NAMES, Settings
from sakura_guardian.credentials import create_credentials, token_for_client
from sakura_guardian.demo import DEMO_DOCUMENTS, DEMO_FILES, DemoSeedError, seed_demo
from sakura_guardian.importer import rebuild_client, rebuild_knowledge
from sakura_guardian.source import SourceReadError

OUTSIDE_DOC = """---
id: OUT-001
source: document
doc_type: memo
date: 2026-11-30
author: 部外者
project: 部外プロジェクト
---
# 部外秘メモ

これは顧客フォルダの外にある秘密文書である。
"""


def _relative_files(folder) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def _passages(client) -> list:
    """Every passage in a client's knowledge base, read straight from its file."""
    with Store(client.knowledge_path) as store:
        everything = store.vector_search(HashEmbedder().embed_query("納期"), k=1000)
        return [store.passage(chunk_id) for chunk_id in everything]


def _doc_ids(client) -> set[str]:
    return {passage.doc_id for passage in _passages(client)}


def _file_hash(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def built(harness):
    """The harness with both knowledge bases built (hash embedder: no model needed)."""
    for client in CLIENT_NAMES:
        rebuild_knowledge(harness.client(client), HashEmbedder())
    return harness


# --------------------------------------------------------------------------- demo seed


def test_seed_places_each_clients_sample_documents_in_its_own_folder(harness):
    acme = _relative_files(harness.client("acme").documents_dir)
    harbor = _relative_files(harness.client("harbor").documents_dir)
    assert acme == _relative_files(DEMO_DOCUMENTS / "acme") and len(acme) == 6
    assert harbor == _relative_files(DEMO_DOCUMENTS / "harbor") and len(harbor) == 3
    assert not set(acme) & set(harbor)
    assert all("ハーバー".encode() not in text for text in acme.values())
    assert all("架空商事".encode() not in text for text in harbor.values())


def test_seeding_again_changes_nothing_and_never_overwrites_an_edited_document(harness):
    seed_demo(harness.settings)
    edited = harness.client("acme").documents_dir / "minutes" / "MIN-20261110-01.md"
    edited.write_text(edited.read_text(encoding="utf-8") + "\n追記。\n", encoding="utf-8")
    with pytest.raises(DemoSeedError, match="edited demo file"):
        seed_demo(harness.settings)
    assert edited.read_text(encoding="utf-8").endswith("追記。\n")


def test_seed_refuses_a_symlinked_documents_folder(tmp_path):
    settings = Settings(tmp_path / "runtime")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    settings.client("acme").documents_dir.parent.mkdir(parents=True)
    settings.client("acme").documents_dir.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(DemoSeedError, match="symlinked folder"):
        seed_demo(settings)
    assert list(elsewhere.iterdir()) == []


# --------------------------------------------------------------------------- one-client knowledge builds


def test_each_knowledge_base_holds_only_its_own_clients_documents(built):
    assert _doc_ids(built.client("acme")) == {path.stem for path in (DEMO_DOCUMENTS / "acme").rglob("*.md")}
    assert _doc_ids(built.client("harbor")) == {path.stem for path in (DEMO_DOCUMENTS / "harbor").rglob("*.md")}
    assert not _doc_ids(built.client("acme")) & _doc_ids(built.client("harbor"))


def test_a_build_never_reads_the_common_parent_or_another_clients_folder(built):
    documents = built.settings.data_dir / "documents"
    (documents / "common.md").write_text(OUTSIDE_DOC, encoding="utf-8")
    (documents / "shared").mkdir()
    (documents / "shared" / "OUT-002.md").write_text(OUTSIDE_DOC.replace("OUT-001", "OUT-002"), encoding="utf-8")
    before = _doc_ids(built.client("acme"))
    assert rebuild_knowledge(built.client("acme"), HashEmbedder()) == (6, 21)
    assert _doc_ids(built.client("acme")) == before
    assert not any("秘密文書" in passage.text for passage in _passages(built.client("acme")))


def test_edits_and_deletions_take_effect_without_touching_the_other_client(built):
    harbor_before = _file_hash(built.client("harbor").knowledge_path)
    documents = built.client("acme").documents_dir
    (documents / "documents" / "MEM-20261120-01.md").unlink()
    (documents / "documents" / "OUT-001.md").write_text(OUTSIDE_DOC, encoding="utf-8")
    assert rebuild_knowledge(built.client("acme"), HashEmbedder()) == (6, 21)
    ids = _doc_ids(built.client("acme"))
    assert "OUT-001" in ids and "MEM-20261120-01" not in ids
    assert _file_hash(built.client("harbor").knowledge_path) == harbor_before
    assert "OUT-001" not in _doc_ids(built.client("harbor"))


def test_an_emptied_documents_folder_clears_only_that_knowledge_base(built):
    harbor_before = _file_hash(built.client("harbor").knowledge_path)
    shutil.rmtree(built.client("acme").documents_dir)
    built.client("acme").documents_dir.mkdir()
    assert rebuild_knowledge(built.client("acme"), HashEmbedder()) == (0, 0)
    assert _doc_ids(built.client("acme")) == set()
    assert _file_hash(built.client("harbor").knowledge_path) == harbor_before


def test_a_bad_document_preserves_the_last_good_knowledge_base(built):
    before = _file_hash(built.client("acme").knowledge_path)
    (built.client("acme").documents_dir / "broken.md").write_text("no front-matter\n", encoding="utf-8")
    with pytest.raises(MetadataError, match="broken.md"):
        rebuild_knowledge(built.client("acme"), HashEmbedder())
    assert _file_hash(built.client("acme").knowledge_path) == before


def test_a_missing_documents_folder_preserves_the_last_good_knowledge_base(built):
    before = _file_hash(built.client("acme").knowledge_path)
    shutil.rmtree(built.client("acme").documents_dir)
    with pytest.raises(SourceReadError, match="cannot be opened"):
        rebuild_knowledge(built.client("acme"), HashEmbedder())
    assert _file_hash(built.client("acme").knowledge_path) == before


def test_a_symlinked_document_cannot_import_outside_data(built, tmp_path):
    before = _file_hash(built.client("acme").knowledge_path)
    outside = tmp_path / "outside.md"
    outside.write_text(OUTSIDE_DOC, encoding="utf-8")
    (built.client("acme").documents_dir / "emails" / "leak.md").symlink_to(outside)
    with pytest.raises(SourceReadError, match="symlink"):
        rebuild_knowledge(built.client("acme"), HashEmbedder())
    assert _file_hash(built.client("acme").knowledge_path) == before
    assert "OUT-001" not in _doc_ids(built.client("acme"))


def test_a_symlinked_folder_cannot_import_another_clients_documents(built):
    before = _file_hash(built.client("acme").knowledge_path)
    documents = built.client("acme").documents_dir
    # A sub-folder that points into Harbor's documents ...
    (documents / "borrowed").symlink_to(built.client("harbor").documents_dir, target_is_directory=True)
    with pytest.raises(SourceReadError, match="symlink"):
        rebuild_knowledge(built.client("acme"), HashEmbedder())
    (documents / "borrowed").unlink()
    # ... and the whole folder replaced by a link to Harbor's.
    moved = documents.with_name("acme-real")
    documents.rename(moved)
    documents.symlink_to(built.client("harbor").documents_dir, target_is_directory=True)
    try:
        with pytest.raises(SourceReadError, match="symlink"):
            rebuild_knowledge(built.client("acme"), HashEmbedder())
    finally:
        documents.unlink()
        moved.rename(documents)
    assert _file_hash(built.client("acme").knowledge_path) == before
    assert not _doc_ids(built.client("acme")) & _doc_ids(built.client("harbor"))


# --------------------------------------------------------------------------- the command line


@pytest.fixture
def served(monkeypatch):
    """Run the CLI with the hash embedder and capture, instead of starting, the server."""
    calls = []
    monkeypatch.setenv("EMBED_BACKEND", "hash")
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **options: calls.append((app, options)))
    return calls


def test_build_rebuilds_one_clients_graph_and_knowledge_base_and_no_others(tmp_path, served, capsys):
    data = tmp_path / "runtime"
    assert cli.main(["--data-dir", str(data), "demo", "seed"]) == 0
    assert cli.main(["--data-dir", str(data), "build", "acme"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Seeded Acme and Harbor demo briefs and documents",
        "Built acme: 3 nodes, 2 edges, 2 edge sources; 6 documents, 21 passages",
    ]
    settings = Settings(data)
    assert settings.client("acme").database_path.exists() and settings.client("acme").knowledge_path.exists()
    assert not settings.client("harbor").database_path.exists() and not settings.client("harbor").knowledge_path.exists()
    assert served == []


def test_demo_start_seeds_builds_prints_the_tokens_and_serves_on_this_machine_only(tmp_path, served, capsys):
    data = tmp_path / "runtime"
    assert cli.main(["--data-dir", str(data), "demo", "start", "--port", "8123"]) == 0
    settings = Settings(data)
    tokens = {client: token_for_client(settings.credentials_path, client) for client in CLIENT_NAMES}
    printed = capsys.readouterr().out
    assert "Open http://127.0.0.1:8123/" in printed
    assert printed.splitlines()[-2:] == [f"acme: {tokens['acme']}", f"harbor: {tokens['harbor']}"]
    assert printed.count(tokens["acme"]) == printed.count(tokens["harbor"]) == 1

    ((app, options),) = served
    assert options == {"host": "127.0.0.1", "port": 8123, "proxy_headers": False}
    with TestClient(app) as http:
        for client, owner, phrase in (("acme", "Mira Chen", "2027年2月15日"), ("harbor", "Noah Reed", "2027年6月30日")):
            headers = {"Authorization": f"Bearer {tokens[client]}"}
            atlas = http.get("/nodes/p-17/neighbors", headers=headers).json()
            assert atlas["neighbors"][0]["node"]["name"] == owner
            passages = http.get("/knowledge/search", params={"q": "納期は？", "k": 1}, headers=headers)
            assert passages.status_code == 200 and phrase in passages.text


def test_demo_start_can_be_run_again_and_keeps_the_same_tokens(tmp_path, served, capsys):
    data = tmp_path / "runtime"
    assert cli.main(["--data-dir", str(data), "demo", "start"]) == 0
    first = capsys.readouterr().out.splitlines()[-2:]
    assert cli.main(["--data-dir", str(data), "demo", "start"]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == first
    assert [options["port"] for _, options in served] == [8000, 8000]


def test_demo_start_takes_over_a_data_folder_left_by_the_full_version(tmp_path, served, capsys):
    # What the full version leaves behind: credentials, briefs, graphs, no documents
    # folder, and a knowledge file with other tables in write-ahead-log mode.
    data = tmp_path / "runtime"
    settings = Settings(data)
    tokens = create_credentials(settings.credentials_path)
    for client in CLIENT_NAMES:
        source_dir = settings.client(client).source_dir
        source_dir.mkdir(parents=True)
        for filename, contents in DEMO_FILES[client].items():
            (source_dir / filename).write_bytes(contents)
        rebuild_client(settings.client(client))
    old_knowledge = settings.client("acme").knowledge_path
    old_knowledge.parent.mkdir()
    old = sqlite3.connect(old_knowledge)
    old.execute("PRAGMA journal_mode = WAL")
    old.executescript(
        """CREATE TABLE nodes (id TEXT PRIMARY KEY, label TEXT NOT NULL, access TEXT, props TEXT NOT NULL);
           CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
           CREATE VIRTUAL TABLE chunk_terms USING fts5(node_id UNINDEXED, terms);
           INSERT INTO meta VALUES ('embedder', 'hash:char-ngram-v1:1024'), ('client', 'acme');"""
    )
    old.close()

    assert cli.main(["--data-dir", str(data), "demo", "start"]) == 0
    printed = capsys.readouterr().out
    assert printed.splitlines()[-2:] == [f"acme: {tokens['acme']}", f"harbor: {tokens['harbor']}"]  # reused, not replaced
    assert sorted(path.name for path in old_knowledge.parent.iterdir()) == ["acme.sqlite", "harbor.sqlite"]
    ((app, _),) = served
    with TestClient(app) as http:
        for client, phrase in (("acme", "2027年2月15日"), ("harbor", "2027年6月30日")):
            passages = http.get(
                "/knowledge/search", params={"q": "納期は？", "k": 1}, headers={"Authorization": f"Bearer {tokens[client]}"}
            )
            assert passages.status_code == 200 and phrase in passages.text


def test_demo_start_does_not_serve_when_a_build_fails(tmp_path, served, capsys):
    data = tmp_path / "runtime"
    assert cli.main(["--data-dir", str(data), "demo", "seed"]) == 0
    (Settings(data).client("harbor").documents_dir / "broken.md").write_text("no front-matter\n", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--data-dir", str(data), "demo", "start"])
    assert stopped.value.code == 1
    problem = capsys.readouterr().err
    assert problem.startswith("error:") and "broken.md" in problem
    assert served == []
