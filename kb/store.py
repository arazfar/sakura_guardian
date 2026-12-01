"""The knowledge base: one SQLite file.

    documents    id, title, source, date, access    -- one row per file
    chunks       id, doc_id, text, vector           -- one row per passage; vector is float32, length 1
    chunk_terms  chunk_id, terms (FTS5)             -- keyword index over character bigrams
    meta         key, value                         -- which embedder made the vectors

The role filter lives here, not in the callers. Every read takes the asker's
role and filters in SQL before anything is ranked, so a passage the role may
not read is never a candidate. An unknown role reads nothing.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from kb.access import readable_levels
from kb.models import Chunk, Document, Passage

DEFAULT_PATH = Path("data/kb.sqlite")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id     TEXT PRIMARY KEY,
    title  TEXT NOT NULL,
    source TEXT NOT NULL,
    date   TEXT NOT NULL,
    access TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id     TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(id),
    text   TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_terms USING fts5(
    chunk_id UNINDEXED,
    terms,
    tokenize = "unicode61 remove_diacritics 0"
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Japanese has no spaces between words, so keyword search runs on character
# bigrams (納期は -> 納期, 期は). Latin and digit runs stay whole: "GPU", "200V".
_CJK = (
    r"ぁ-ゖゝ-ゟ"  # hiragana
    r"ァ-ヺー-ヿ"  # katakana, incl. the long-vowel mark
    r"㐀-䶿一-鿿々〆"  # kanji, 々, 〆
)
_TERM_RUN = re.compile(rf"[a-z0-9]+|[{_CJK}]+")


def search_terms(text: str) -> list[str]:
    """Split text into the terms the keyword index is built on."""
    terms: list[str] = []
    for run in _TERM_RUN.findall(unicodedata.normalize("NFKC", text).lower()):
        if run[0].isascii() or len(run) == 1:
            terms.append(run)
        else:
            terms.extend(run[i : i + 2] for i in range(len(run) - 1))
    return terms


def _readable_by(role: str) -> tuple[str, list[str]]:
    """SQL condition (and its parameters) keeping only documents ``d`` the role may read."""
    levels = sorted(readable_levels(role))
    # An unknown role has no levels: "IN ()" matches no row.
    return f"d.access IN ({', '.join('?' * len(levels))})", levels


class Store:
    """One connection to the knowledge-base file. Use one per thread."""

    def __init__(self, path: str | Path = DEFAULT_PATH, *, create: bool = False) -> None:
        self.path = Path(path)
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.exists():
            raise FileNotFoundError(f"no knowledge base at {self.path}; build it with: python -m kb.ingest <folder>")
        self._conn = sqlite3.connect(self.path)
        self._conn.execute("PRAGMA foreign_keys = ON")  # a chunk must belong to a stored document
        if create:
            self._conn.executescript(_SCHEMA)

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ write

    def rebuild(
        self, docs: Sequence[Document], chunks: Sequence[Chunk], vectors: np.ndarray, embedder_name: str
    ) -> None:
        """Replace everything, in one transaction: on any error the old contents stay.

        ``vectors[i]`` is the embedding of ``chunks[i]``.
        """
        vectors = np.ascontiguousarray(vectors, dtype="<f4")
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError(f"expected one vector per chunk: {len(chunks)} chunks, vectors shape {vectors.shape}")
        conn = self._conn
        with conn:  # commits at the end, rolls back if anything below raises
            for table in ("chunk_terms", "chunks", "documents", "meta"):
                conn.execute(f"DELETE FROM {table}")
            conn.executemany(
                "INSERT INTO documents (id, title, source, date, access) VALUES (?, ?, ?, ?, ?)",
                [(d.id, d.title, d.source, d.date, d.access) for d in docs],
            )
            conn.executemany(
                "INSERT INTO chunks (id, doc_id, text, vector) VALUES (?, ?, ?, ?)",
                [(c.chunk_id, c.doc_id, c.text, vector.tobytes()) for c, vector in zip(chunks, vectors)],
            )
            conn.executemany(
                "INSERT INTO chunk_terms (chunk_id, terms) VALUES (?, ?)",
                [(c.chunk_id, " ".join(search_terms(c.embed_text))) for c in chunks],
            )
            conn.execute("INSERT INTO meta (key, value) VALUES ('embedder', ?)", (embedder_name,))

    # ------------------------------------------------------------------- read

    def check_embedder(self, name: str) -> None:
        """Raise unless the vectors were made by the embedder called ``name``.

        Vectors from different embedders are not comparable, even at the same size.
        """
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
        built_with = row[0] if row else None
        if built_with != name:
            raise ValueError(
                f"{self.path} was built with the embedder {built_with!r}, not {name!r}; "
                "run kb.ingest again, or set EMBED_BACKEND to match"
            )

    def vector_search(self, query_vector: np.ndarray, role: str, k: int) -> list[str]:
        """Ids of the ``k`` readable chunks whose vectors are nearest the query's, best first."""
        readable, levels = _readable_by(role)
        rows = self._conn.execute(
            f"""SELECT c.id, c.vector FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE {readable} ORDER BY c.id""",
            levels,
        ).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(vector for _, vector in rows), dtype="<f4").reshape(len(rows), -1)
        scores = matrix @ query_vector  # cosine similarity: every vector has length 1
        return [rows[i][0] for i in np.argsort(-scores, kind="stable")[:k]]

    def keyword_search(self, query: str, role: str, k: int) -> list[str]:
        """Ids of the ``k`` readable chunks that best match the query's terms (BM25), best first."""
        terms = list(dict.fromkeys(search_terms(query)))
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        readable, levels = _readable_by(role)
        rows = self._conn.execute(
            f"""SELECT chunk_terms.chunk_id
                FROM chunk_terms
                JOIN chunks c ON c.id = chunk_terms.chunk_id
                JOIN documents d ON d.id = c.doc_id
                WHERE chunk_terms MATCH ? AND {readable}
                ORDER BY bm25(chunk_terms), chunk_terms.chunk_id
                LIMIT ?""",
            (match, *levels, k),
        )
        return [chunk_id for (chunk_id,) in rows]

    def passage(self, chunk_id: str, role: str) -> Passage | None:
        """The chunk with its document's title, source and date; ``None`` if the role may not read it."""
        readable, levels = _readable_by(role)
        row = self._conn.execute(
            f"""SELECT c.id, c.doc_id, d.title, d.source, d.date, c.text
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE c.id = ? AND {readable}""",
            (chunk_id, *levels),
        ).fetchone()
        return Passage(*row) if row else None
