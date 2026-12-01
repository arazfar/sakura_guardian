"""Knowledge graph store: one property graph per client, each in its own SQLite file.

Client isolation is physical: a graph is built from one client's folder and
written to ``<data_dir>/<client>.sqlite``. A ``GraphStore`` wraps exactly one
file and nothing here opens or joins two, so one client's data cannot appear
in another client's results.

Layout
    nodes        id, label, access, props (JSON)      -- every graph node
    edges        src, type, dst, props (JSON)         -- directed, typed
    doc_bodies   doc_id, body                         -- full text for the source viewer
    embeddings   node_id, vec (float32 LE)            -- one L2-normalised vector per Chunk node
    chunk_terms  FTS5 over character-bigram terms     -- BM25 keyword search
    meta         key, value                           -- client, embedder name/dim, build time, people directory

Role-based access control lives here, not in the callers: every read takes the caller's
``role`` and filters in SQL *before* ranking, so a restricted chunk can never
be returned, scored into a top-k, or reached by a graph hop. It fails closed:
a node whose label is not explicitly unrestricted must carry an ``access``
level, and an unknown role or level reads nothing.

One ``GraphStore`` wraps one connection; use one instance per thread.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from kb.access import normalize_access, readable_levels
from kb.embedder import Embedder
from kb.graph_extract import directory_for_role
from kb.models import Chunk, Document, Edge, Node

SCHEMA_VERSION = "1"

# Labels that are visible to every role. Any other label must carry `access`.
UNRESTRICTED_LABELS = frozenset({"Person", "Project"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nodes (
    id     TEXT PRIMARY KEY,
    label  TEXT NOT NULL,
    access TEXT,            -- NULL only for UNRESTRICTED_LABELS
    props  TEXT NOT NULL    -- JSON object
);
CREATE INDEX IF NOT EXISTS nodes_label ON nodes(label);
CREATE TABLE IF NOT EXISTS edges (
    src   TEXT NOT NULL REFERENCES nodes(id),
    type  TEXT NOT NULL,
    dst   TEXT NOT NULL REFERENCES nodes(id),
    props TEXT NOT NULL,    -- JSON object
    PRIMARY KEY (src, type, dst)
);
CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst, type);
CREATE TABLE IF NOT EXISTS doc_bodies (
    doc_id TEXT PRIMARY KEY,
    body   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    node_id TEXT PRIMARY KEY REFERENCES nodes(id),
    vec     BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_terms USING fts5(
    node_id UNINDEXED,
    terms,
    tokenize = "unicode61 remove_diacritics 0"
);
"""

_DATA_TABLES = ("chunk_terms", "embeddings", "doc_bodies", "edges", "nodes", "meta")

# Japanese has no word spaces, so keyword search runs on character bigrams
# (brief.md, "Retrieval (v0)"). Latin/digit runs stay whole: "GPU", "200V".
_CJK = (
    r"ぁ-ゖゝ-ゟ"  # hiragana
    r"ァ-ヺー-ヿ"  # katakana, incl. the long-vowel mark
    r"㐀-䶿一-鿿々〆"  # kanji, 々, 〆
)
_TERM_RUN = re.compile(rf"[a-z0-9]+|[{_CJK}]+")


def client_db_path(data_dir: str | Path, client: str) -> Path:
    """The file holding one client's graph.

    ``client`` must be a bare folder name: anything that could address a path
    outside ``data_dir`` (separators, ``..``) is rejected.
    """
    if client in ("", ".", "..") or client != Path(client).name:
        raise ValueError(f"invalid client name: {client!r}")
    return Path(data_dir) / f"{client}.sqlite"


def doc_node_id(doc_id: str) -> str:
    return f"doc:{doc_id}"


def chunk_node_id(chunk_id: str) -> str:
    return f"chunk:{chunk_id}"


def search_terms(text: str) -> list[str]:
    """Split text into the terms the keyword index is built on."""
    terms: list[str] = []
    for run in _TERM_RUN.findall(unicodedata.normalize("NFKC", text).lower()):
        if run[0].isascii() or len(run) == 1:
            terms.append(run)
        else:
            terms.extend(run[i : i + 2] for i in range(len(run) - 1))
    return terms


class GraphStore:
    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        if read_only:
            if not self.path.exists():
                raise FileNotFoundError(f"knowledge base not found: {self.path} (run ingest first)")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: no implicit transactions; rebuild() manages its own.
        if read_only:
            self._conn = sqlite3.connect(
                f"{self.path.resolve().as_uri()}?mode=ro",
                uri=True,
                isolation_level=None,
            )
        else:
            self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.execute("PRAGMA foreign_keys = ON")
        if read_only:
            self._conn.execute("PRAGMA query_only = ON")
        else:
            # WAL lets a reader (the retrieval server) keep answering from the
            # previous snapshot while a re-index transaction is in flight.
            self._conn.execute("PRAGMA journal_mode = WAL")
            try:
                self._conn.executescript(_SCHEMA)
            except sqlite3.OperationalError as exc:
                raise RuntimeError(
                    f"could not create the knowledge base schema ({exc}); "
                    "this Python's SQLite must include the FTS5 extension"
                ) from exc

    @classmethod
    def open_client(cls, data_dir: str | Path, client: str) -> GraphStore:
        """Open one client's graph read-only, refusing a file built for another client."""
        store = cls(client_db_path(data_dir, client), read_only=True)
        built_for = store.meta().get("client")
        if built_for != client:
            store.close()
            raise ValueError(f"{store.path} was built for client {built_for!r}, not {client!r}")
        return store

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> GraphStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def read_snapshot(self):
        """Keep hybrid rankings and later node reads on one SQLite snapshot."""
        self._conn.execute("BEGIN")
        try:
            yield self
        finally:
            self._conn.rollback()

    # ------------------------------------------------------------------ write

    def rebuild(
        self,
        *,
        client: str,
        docs: Sequence[Document],
        chunks: Sequence[Chunk],
        nodes: Sequence[Node],
        edges: Sequence[Edge],
        vectors: np.ndarray,
        embedder_name: str,
        people: Sequence[dict[str, Any]] = (),
    ) -> None:
        """Replace the whole knowledge base in one transaction.

        Either everything is replaced or, on any error, the previous contents
        stay untouched. ``vectors[i]`` is the embedding of ``chunks[i]``.
        """
        vectors = np.ascontiguousarray(vectors, dtype="<f4")
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError(
                f"expected one vector per chunk: {len(chunks)} chunks, vectors shape {vectors.shape}"
            )
        node_rows = [_node_row(node) for node in nodes]
        node_ids = {row[0] for row in node_rows}
        missing = [doc_node_id(d.id) for d in docs if doc_node_id(d.id) not in node_ids]
        missing += [chunk_node_id(c.chunk_id) for c in chunks if chunk_node_id(c.chunk_id) not in node_ids]
        if missing:
            raise ValueError(f"graph has no node for: {', '.join(missing[:5])} ({len(missing)} missing)")
        dangling = [e for e in edges if e.src not in node_ids or e.dst not in node_ids]
        if dangling:
            shown = ", ".join(f"{e.src} -[{e.type}]-> {e.dst}" for e in dangling[:5])
            raise ValueError(f"{len(dangling)} edge(s) point at missing nodes: {shown}")

        meta = {
            "schema_version": SCHEMA_VERSION,
            "client": client,
            "embedder": embedder_name,
            "dim": str(vectors.shape[1]),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "people": json.dumps(list(people), ensure_ascii=False),
        }
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            for table in _DATA_TABLES:
                conn.execute(f"DELETE FROM {table}")
            conn.executemany("INSERT INTO nodes (id, label, access, props) VALUES (?, ?, ?, ?)", node_rows)
            conn.executemany(
                "INSERT INTO edges (src, type, dst, props) VALUES (?, ?, ?, ?)",
                [(e.src, e.type, e.dst, json.dumps(e.props, ensure_ascii=False)) for e in edges],
            )
            conn.executemany(
                "INSERT INTO doc_bodies (doc_id, body) VALUES (?, ?)", [(d.id, d.body) for d in docs]
            )
            conn.executemany(
                "INSERT INTO embeddings (node_id, vec) VALUES (?, ?)",
                [(chunk_node_id(c.chunk_id), vec.tobytes()) for c, vec in zip(chunks, vectors)],
            )
            conn.executemany(
                "INSERT INTO chunk_terms (node_id, terms) VALUES (?, ?)",
                [(chunk_node_id(c.chunk_id), " ".join(search_terms(c.embed_text))) for c in chunks],
            )
            conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta.items())
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------------- read

    def meta(self) -> dict[str, str]:
        """Build facts: ``schema_version``, ``client``, ``embedder``, ``dim``, ``built_at``."""
        rows = self._conn.execute("SELECT key, value FROM meta WHERE key != 'people'")
        return dict(rows.fetchall())

    def stats(self) -> dict[str, dict[str, int]]:
        """Node counts by label and edge counts by type (not access-filtered)."""
        conn = self._conn
        return {
            "nodes": dict(conn.execute("SELECT label, COUNT(*) FROM nodes GROUP BY label ORDER BY label")),
            "edges": dict(conn.execute("SELECT type, COUNT(*) FROM edges GROUP BY type ORDER BY type")),
        }

    def get_node(self, node_id: str, role: str) -> Node | None:
        """The node, or ``None`` if it does not exist or the role may not read it."""
        sql, params = _visible("n", role)
        row = self._conn.execute(
            f"SELECT n.id, n.label, n.props FROM nodes n WHERE n.id = ? AND {sql}", (node_id, *params)
        ).fetchone()
        return _node(row) if row else None

    def neighbors(
        self,
        node_id: str,
        role: str,
        *,
        edge_type: str | None = None,
        direction: str = "both",
    ) -> list[tuple[Edge, Node]]:
        """Edges touching ``node_id`` with the node at the other end.

        ``direction`` is ``"out"``, ``"in"`` or ``"both"``. An edge is returned
        only when the role may read both of its endpoints.
        """
        if direction not in ("out", "in", "both"):
            raise ValueError(f"direction must be 'out', 'in' or 'both', got {direction!r}")
        if self.get_node(node_id, role) is None:
            return []
        visible, visible_params = _visible("n", role)
        results: list[tuple[Edge, Node]] = []
        for here, there in (("src", "dst"), ("dst", "src")):
            if direction == ("in" if here == "src" else "out"):
                continue
            params: list[Any] = [node_id]
            type_filter = ""
            if edge_type is not None:
                type_filter = "AND e.type = ?"
                params.append(edge_type)
            rows = self._conn.execute(
                f"""SELECT e.src, e.type, e.dst, e.props, n.id, n.label, n.props
                    FROM edges e JOIN nodes n ON n.id = e.{there}
                    WHERE e.{here} = ? {type_filter} AND {visible}
                    ORDER BY e.type, n.id""",
                (*params, *visible_params),
            ).fetchall()
            for src, etype, dst, eprops, *node_row in rows:
                results.append((Edge(src, dst, etype, json.loads(eprops)), _node(node_row)))
        return results

    def document(self, doc_id: str, role: str) -> dict[str, Any] | None:
        """A document's metadata plus its full ``body``, if the role may read it."""
        node = self.get_node(doc_node_id(doc_id), role)
        if node is None:
            return None
        body = self._conn.execute("SELECT body FROM doc_bodies WHERE doc_id = ?", (doc_id,)).fetchone()
        return {**node.props, "body": body[0] if body else ""}

    def keyword_search(self, query: str, role: str, k: int = 20) -> list[tuple[str, float]]:
        """BM25 over character bigrams. Returns ``(chunk node id, score)``, best first."""
        terms = list(dict.fromkeys(search_terms(query)))
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        visible, visible_params = _visible("n", role)
        rows = self._conn.execute(
            f"""SELECT chunk_terms.node_id, -bm25(chunk_terms) AS score
                FROM chunk_terms JOIN nodes n ON n.id = chunk_terms.node_id
                WHERE chunk_terms MATCH ? AND {visible}
                ORDER BY score DESC, chunk_terms.node_id
                LIMIT ?""",
            (match, *visible_params, k),
        )
        return [(node_id, float(score)) for node_id, score in rows]

    def chunk_vectors(self, role: str) -> tuple[list[str], np.ndarray]:
        """Chunk node ids and their embedding matrix ``(n, dim)`` for readable chunks."""
        visible, visible_params = _visible("n", role)
        rows = self._conn.execute(
            f"""SELECT e.node_id, e.vec FROM embeddings e JOIN nodes n ON n.id = e.node_id
                WHERE {visible} ORDER BY e.node_id""",
            visible_params,
        ).fetchall()
        ids = [node_id for node_id, _ in rows]
        if not ids:
            return [], np.zeros((0, self._dim()), dtype="<f4")
        matrix = np.frombuffer(b"".join(vec for _, vec in rows), dtype="<f4")
        return ids, matrix.reshape(len(ids), -1)

    def vector_search(self, query: str, role: str, embedder: Embedder, k: int = 20) -> list[tuple[str, float]]:
        """Cosine similarity against readable chunks. Returns ``(chunk node id, score)``, best first.

        Raises if ``embedder`` is not the one the index was built with: vectors
        from different models are not comparable, even at the same dimension.
        """
        built_with = self.meta().get("embedder")
        if embedder.name != built_with:
            raise ValueError(
                f"{self.path} was indexed with {built_with!r} but the query embedder is "
                f"{embedder.name!r}; re-run ingest or fix EMBED_MODEL"
            )
        ids, matrix = self.chunk_vectors(role)
        if not ids:
            return []
        scores = matrix @ embedder.embed_query(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(ids[i], float(scores[i])) for i in order]

    def people(self, role: str) -> list[dict[str, Any]]:
        """The who-to-ask directory, without the documents the role may not read.

        People are always listed, so a manager can still be suggested for a
        question whose answer the role cannot see.
        """
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'people'").fetchone()
        return directory_for_role(json.loads(row[0]) if row else [], role)

    def _dim(self) -> int:
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'dim'").fetchone()
        if row is None:
            raise RuntimeError(f"knowledge base {self.path} is empty (run ingest first)")
        return int(row[0])


def _node_row(node: Node) -> tuple[str, str, str | None, str]:
    access = node.props.get("access")
    if access is None:
        if node.label not in UNRESTRICTED_LABELS:
            raise ValueError(
                f"node {node.id} ({node.label}) has no 'access' prop; only "
                f"{sorted(UNRESTRICTED_LABELS)} nodes may be unrestricted"
            )
    else:
        access = normalize_access(access)
    return node.id, node.label, access, json.dumps(node.props, ensure_ascii=False)


def _node(row: Sequence[Any]) -> Node:
    node_id, label, props = row
    return Node(node_id, label, json.loads(props))


def _visible(alias: str, role: str) -> tuple[str, tuple[str, ...]]:
    """SQL predicate (and its parameters) selecting nodes the role may read."""
    levels = sorted(readable_levels(role))
    if not levels:
        # Unknown role: nothing is visible, not even unrestricted nodes.
        return "0", ()
    placeholders = ", ".join("?" * len(levels))
    return f"({alias}.access IS NULL OR {alias}.access IN ({placeholders}))", tuple(levels)
