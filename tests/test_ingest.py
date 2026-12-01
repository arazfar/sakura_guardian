"""One graph per client: built only from that client's folder, never mixed."""

import shutil
from pathlib import Path

import pytest

from kb.embedder import HashEmbedder
from kb.ingest import client_dirs, ingest
from kb.store import GraphStore, client_db_path
from sakura_guardian.config import DEMO_CORPUS_ROOT

FIXTURES = DEMO_CORPUS_ROOT / "acme"

OTHER_CLIENT_DOC = """---
id: BETA-001
source: document
doc_type: memo
date: 2026-11-21
author: 伊藤 花子
author_role: 営業
project: ベータ工業 ネットワーク更改
access: all
---
# ベータ工業 打ち合わせメモ

ベータ工業の納期は2027年6月30日とする。ファイアウォールは2台構成で冗長化する。
"""


@pytest.fixture
def clients(tmp_path):
    """A file-server root with two client folders, both indexed."""
    root, data = tmp_path / "clients", tmp_path / "data"
    shutil.copytree(FIXTURES, root / "架空商事")
    (root / "ベータ工業" / "documents").mkdir(parents=True)
    (root / "ベータ工業" / "documents" / "BETA-001.md").write_text(OTHER_CLIENT_DOC, encoding="utf-8")
    embedder = HashEmbedder()
    for client_dir in client_dirs(root):
        ingest(client_dir, data, embedder)
    return root, data


def _doc_ids(store: GraphStore, query: str) -> set[str]:
    hits = store.keyword_search(query, "管理職", k=100)
    return {store.get_node(node_id, "管理職").props["doc_id"] for node_id, _ in hits}


def test_each_client_gets_its_own_graph_file(clients):
    _, data = clients
    assert sorted(p.name for p in data.glob("*.sqlite")) == ["ベータ工業.sqlite", "架空商事.sqlite"]
    with GraphStore.open_client(data, "架空商事") as kaku, GraphStore.open_client(data, "ベータ工業") as beta:
        assert kaku.meta()["client"] == "架空商事" and beta.meta()["client"] == "ベータ工業"
        assert kaku.stats()["nodes"]["Document"] == 6
        assert beta.stats()["nodes"]["Document"] == 1


def test_a_client_graph_never_returns_another_clients_data(clients):
    _, data = clients
    query = "納期 ファイアウォール 電源 値引き率"  # terms from both clients' documents
    with GraphStore.open_client(data, "架空商事") as kaku, GraphStore.open_client(data, "ベータ工業") as beta:
        assert "BETA-001" not in _doc_ids(kaku, query) and _doc_ids(kaku, query)
        assert _doc_ids(beta, query) == {"BETA-001"}
        assert kaku.document("BETA-001", "管理職") is None
        assert beta.document("MIN-20261110-01", "管理職") is None
        assert beta.get_node("person:佐藤_健", "管理職") is None  # people are per client too
        assert [p["name"] for p in beta.people("管理職")] == ["伊藤 花子"]
        hits = beta.vector_search("電源要件", "管理職", HashEmbedder(), k=100)
        assert {node_id for node_id, _ in hits} == {"chunk:BETA-001#000"}


def test_restricted_memo_is_invisible_to_non_managers_on_every_read_path(clients):
    _, data = clients
    memo = "MEM-20261120-01"
    with GraphStore.open_client(data, "架空商事") as kaku:
        assert memo in _doc_ids(kaku, "値引き率")  # 管理職 can find it
        for role in ("営業", "技術"):
            assert memo not in str(kaku.keyword_search("値引き率は?", role, k=100))
            assert kaku.document(memo, role) is None
            assert memo not in str(kaku.people(role))
            reachable = [n for _, n in kaku.neighbors("person:鈴木_一郎", role)]
            assert reachable and all(n.props.get("access") != "manager" for n in reachable)
        assert memo in str(kaku.people("管理職"))


def test_reindexing_one_client_leaves_the_other_untouched(clients):
    root, data = clients
    before = (data / "架空商事.sqlite").read_bytes()
    (root / "ベータ工業" / "documents" / "BETA-002.md").write_text(
        OTHER_CLIENT_DOC.replace("BETA-001", "BETA-002"), encoding="utf-8"
    )
    (client_dir,) = client_dirs(root, "ベータ工業")
    ingest(client_dir, data, HashEmbedder())
    assert (data / "架空商事.sqlite").read_bytes() == before
    with GraphStore.open_client(data, "ベータ工業") as beta:
        assert beta.stats()["nodes"]["Document"] == 2


def test_open_client_refuses_a_file_built_for_another_client(clients):
    _, data = clients
    shutil.copy(data / "架空商事.sqlite", data / "ガンマ.sqlite")
    with pytest.raises(ValueError, match="built for client '架空商事'"):
        GraphStore.open_client(data, "ガンマ")
    with pytest.raises(FileNotFoundError):
        GraphStore.open_client(data, "未登録")


@pytest.mark.parametrize("name", ["", ".", "..", "../架空商事", "a/b", "/etc/passwd", "架空商事/../ベータ工業"])
def test_client_names_that_could_escape_the_folder_are_rejected(clients, name):
    root, data = clients
    with pytest.raises(ValueError, match="invalid client name"):
        client_db_path(data, name)
    with pytest.raises(ValueError, match="invalid client name"):
        GraphStore.open_client(data, name)
    with pytest.raises(ValueError, match="invalid client name"):
        client_dirs(root, name)


def test_unknown_or_empty_client_folder_fails_loudly(clients, tmp_path):
    root, data = clients
    with pytest.raises(ValueError, match="no folder for client"):
        client_dirs(root, "未登録")
    (root / "空").mkdir()
    with pytest.raises(ValueError, match="no documents"):
        ingest(root / "空", data, HashEmbedder())
    assert not (data / "空.sqlite").exists()
