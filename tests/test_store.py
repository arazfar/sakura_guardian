import numpy as np
import pytest

from kb.models import Chunk, Document, Edge, Node
from kb.store import GraphStore, chunk_node_id, doc_node_id, search_terms

PROJECT = "project:gpu"
SATO = "person:佐藤 健"
SUZUKI = "person:鈴木 一郎"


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
# One axis per chunk, so a query vector picks out exactly one chunk.
VECTORS = np.eye(3, 4, dtype=np.float32)


class AxisEmbedder:
    """Embeds the query "0".."3" as that unit axis."""

    dim = 4

    def __init__(self, name: str = "test:eye") -> None:
        self.name = name

    def embed_query(self, text: str) -> np.ndarray:
        return np.eye(4, dtype=np.float32)[int(text)]


def _graph() -> tuple[list[Node], list[Edge]]:
    nodes = [
        Node(PROJECT, "Project", {"name": "GPU案件"}),
        Node(SATO, "Person", {"name": "佐藤 健", "role": "営業"}),
        Node(SUZUKI, "Person", {"name": "鈴木 一郎", "role": "管理職"}),
    ]
    edges = []
    for doc in DOCS:
        doc_id = doc_node_id(doc.id)
        nodes.append(Node(doc_id, "Document", {"title": doc.title, "access": doc.access, "date": doc.date}))
        edges.append(Edge(doc_id, PROJECT, "PART_OF"))
    for chunk in CHUNKS:
        doc = PUBLIC if chunk.doc_id == PUBLIC.id else SECRET
        node_id = chunk_node_id(chunk.chunk_id)
        nodes.append(Node(node_id, "Chunk", {"text": chunk.text, "doc_id": doc.id, "access": doc.access}))
        edges.append(Edge(doc_node_id(doc.id), node_id, "HAS_CHUNK"))
    edges.append(Edge(chunk_node_id("PUB-1#000"), chunk_node_id("PUB-1#001"), "NEXT"))
    edges.append(Edge(SATO, doc_node_id("PUB-1"), "AUTHORED"))
    edges.append(Edge(SUZUKI, doc_node_id("SEC-1"), "AUTHORED", {"note": "restricted"}))
    return nodes, edges


PEOPLE = [
    {
        "name": "鈴木 一郎",
        "role": "管理職",
        "topics": [
            {"doc_id": "PUB-1", "title": "PUB-1 title", "access": "all"},
            {"doc_id": "SEC-1", "title": "SEC-1 title", "access": "manager"},
        ],
        "doc_ids": ["PUB-1", "SEC-1"],
    }
]


def _build(store: GraphStore, **overrides) -> None:
    nodes, edges = _graph()
    args = dict(
        client="acme", docs=DOCS, chunks=CHUNKS, nodes=nodes, edges=edges, vectors=VECTORS,
        embedder_name="test:eye", people=PEOPLE,
    )  # fmt: skip
    args.update(overrides)
    store.rebuild(**args)


@pytest.fixture
def store(tmp_path):
    with GraphStore(tmp_path / "kb.sqlite") as s:
        _build(s)
        yield s


def test_search_terms_bigrams_japanese_and_keeps_latin_runs_whole():
    assert search_terms("納期は？") == ["納期", "期は"]
    assert search_terms("GPUサーバ 200V") == ["gpu", "サー", "ーバ", "200v"]
    assert search_terms("ＧＰＵ") == ["gpu"]  # full-width folds to ASCII
    assert search_terms("…、。") == []


def test_meta_and_stats(store):
    meta = store.meta()
    assert meta["client"] == "acme" and meta["embedder"] == "test:eye" and meta["dim"] == "4"
    assert "people" not in meta
    stats = store.stats()
    assert stats["nodes"] == {"Chunk": 3, "Document": 2, "Person": 2, "Project": 1}
    assert stats["edges"]["HAS_CHUNK"] == 3


def test_keyword_search_matches_two_character_japanese_terms(store):
    hits = store.keyword_search("納期", "管理職")
    assert [node_id for node_id, _ in hits][0] == chunk_node_id("PUB-1#000")
    assert all(score > 0 for _, score in hits)
    assert store.keyword_search("電源", "営業")[0][0] == chunk_node_id("PUB-1#001")
    assert store.keyword_search("？？", "営業") == []


def test_keyword_search_filters_restricted_chunks_before_ranking(store):
    secret = chunk_node_id("SEC-1#000")
    assert store.keyword_search("値引き率", "管理職", k=1) == [(secret, pytest.approx(store.keyword_search("値引き率", "管理職")[0][1]))]
    for role in ("営業", "技術"):
        assert secret not in [node_id for node_id, _ in store.keyword_search("値引き率 納期", role)]
    # k is applied after the access filter: the one allowed hit is still returned.
    assert store.keyword_search("値引き率 承認 納期", "営業", k=1)[0][0].startswith("chunk:PUB-1")


def test_vector_search_filters_restricted_chunks(store):
    secret_axis = "2"  # the axis of the restricted chunk
    assert store.vector_search(secret_axis, "管理職", AxisEmbedder(), k=1) == [(chunk_node_id("SEC-1#000"), 1.0)]
    hits = store.vector_search(secret_axis, "営業", AxisEmbedder())
    assert [node_id for node_id, _ in hits] == [chunk_node_id("PUB-1#000"), chunk_node_id("PUB-1#001")]
    assert store.vector_search("1", "営業", AxisEmbedder(), k=1) == [(chunk_node_id("PUB-1#001"), 1.0)]
    ids, matrix = store.chunk_vectors("技術")
    assert len(ids) == 2 and matrix.shape == (2, 4) and matrix.dtype == np.float32


def test_vector_search_rejects_a_different_embedder_even_at_the_same_dimension(store):
    with pytest.raises(ValueError, match="indexed with 'test:eye'"):
        store.vector_search("0", "営業", AxisEmbedder(name="test:other-model"))


def test_unknown_role_reads_nothing(store):
    assert store.keyword_search("納期", "intern") == []
    assert store.vector_search("0", "", AxisEmbedder()) == []
    assert store.get_node(SATO, "intern") is None
    assert store.neighbors(PROJECT, "intern") == []
    assert store.document("PUB-1", "intern") is None
    assert all(person["topics"] == [] and person["doc_ids"] == [] for person in store.people("intern"))


def test_get_node_and_document_respect_access(store):
    assert store.get_node(doc_node_id("SEC-1"), "営業") is None
    assert store.get_node(doc_node_id("SEC-1"), "manager").props["access"] == "manager"
    assert store.document("SEC-1", "技術") is None
    doc = store.document("PUB-1", "技術")
    assert doc["body"] == PUBLIC.body and doc["title"] == "PUB-1 title"
    assert store.document("NOPE", "管理職") is None


def test_neighbors_direction_and_type(store):
    first = chunk_node_id("PUB-1#000")
    out = store.neighbors(first, "営業", direction="out")
    assert [(e.type, n.id) for e, n in out] == [("NEXT", chunk_node_id("PUB-1#001"))]
    incoming = store.neighbors(first, "営業", direction="in")
    assert [(e.type, n.id) for e, n in incoming] == [("HAS_CHUNK", doc_node_id("PUB-1"))]
    assert len(store.neighbors(first, "営業")) == 2
    assert store.neighbors(first, "営業", edge_type="AUTHORED") == []
    with pytest.raises(ValueError):
        store.neighbors(first, "営業", direction="sideways")


def test_neighbors_never_hop_into_restricted_nodes(store):
    # 鈴木 authored only the restricted memo: 営業 sees the person but not the edge.
    assert store.neighbors(SUZUKI, "営業") == []
    (edge, node), = store.neighbors(SUZUKI, "管理職")
    assert node.id == doc_node_id("SEC-1") and edge.props == {"note": "restricted"}
    project_docs = {n.id for _, n in store.neighbors(PROJECT, "技術", edge_type="PART_OF")}
    assert project_docs == {doc_node_id("PUB-1")}
    # Starting from a restricted node yields nothing either.
    assert store.neighbors(doc_node_id("SEC-1"), "営業") == []


def test_people_directory_hides_restricted_documents_but_keeps_the_person(store):
    (suzuki,) = store.people("営業")
    assert suzuki["name"] == "鈴木 一郎"
    assert [t["doc_id"] for t in suzuki["topics"]] == ["PUB-1"] and suzuki["doc_ids"] == ["PUB-1"]
    assert "SEC-1" not in str(suzuki)
    assert store.people("管理職")[0]["doc_ids"] == ["PUB-1", "SEC-1"]


def test_access_controlled_node_without_access_is_rejected(tmp_path):
    nodes, edges = _graph()
    nodes = [Node(n.id, n.label, {"text": "leak"}) if n.id == chunk_node_id("SEC-1#000") else n for n in nodes]
    with GraphStore(tmp_path / "kb.sqlite") as s, pytest.raises(ValueError, match="no 'access' prop"):
        _build(s, nodes=nodes)


def test_rebuild_validates_inputs(tmp_path):
    nodes, edges = _graph()
    with GraphStore(tmp_path / "kb.sqlite") as s:
        with pytest.raises(ValueError, match="one vector per chunk"):
            _build(s, vectors=VECTORS[:2])
        with pytest.raises(ValueError, match="no node for"):
            _build(s, nodes=[n for n in nodes if n.label != "Chunk"], edges=[])
        with pytest.raises(ValueError, match="missing nodes"):
            _build(s, edges=edges + [Edge(SATO, "doc:GHOST", "AUTHORED")])


def test_failed_rebuild_keeps_previous_contents(store):
    nodes, edges = _graph()
    duplicate = edges + [edges[0]]  # violates the (src, type, dst) primary key mid-transaction
    with pytest.raises(Exception):
        _build(store, edges=duplicate, embedder_name="test:broken")
    assert store.meta()["embedder"] == "test:eye"
    assert store.stats()["nodes"]["Chunk"] == 3


def test_rebuild_replaces_and_reader_sees_new_snapshot(tmp_path):
    path = tmp_path / "kb.sqlite"
    with GraphStore(path) as writer:
        _build(writer)
        with GraphStore(path, read_only=True) as reader:
            assert reader.keyword_search("追加情報", "営業") == []
            extra = _doc("PUB-2", "all", "保守契約の追加情報はこちら。", "2026-11-25")
            chunk = _chunk(extra, 0, 0, len(extra.body))
            nodes, edges = _graph()
            nodes += [
                Node(doc_node_id("PUB-2"), "Document", {"title": extra.title, "access": "all"}),
                Node(chunk_node_id(chunk.chunk_id), "Chunk", {"text": chunk.text, "access": "all"}),
            ]
            _build(
                writer, docs=DOCS + [extra], chunks=CHUNKS + [chunk], nodes=nodes, edges=edges,
                vectors=np.eye(4, 4, dtype=np.float32),
            )  # fmt: skip
            assert reader.keyword_search("追加情報", "営業")[0][0] == chunk_node_id("PUB-2#000")
            with pytest.raises(Exception):
                _build(reader)  # read-only connections cannot write


def test_read_only_requires_existing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        GraphStore(tmp_path / "missing.sqlite", read_only=True)
