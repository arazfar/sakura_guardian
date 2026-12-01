"""The knowledge base: one SQLite file.

    documents    id, title, source, date     -- one row per file
    chunks       id, doc_id, text, vector    -- one row per passage; vector is float32, length 1
    chunk_terms  chunk_id, terms (FTS5)      -- keyword index over character bigrams
    meta         key, value                  -- which embedder made the vectors

There is no access rule in here: whoever is handed the file may read all of it.
Which file a caller gets is decided outside (one file per client).
"""

from __future__ import annotations

import os
import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np

from kb.models import Chunk, Document, Passage

_SCHEMA = """
CREATE TABLE documents (
    id     TEXT PRIMARY KEY,
    title  TEXT NOT NULL,
    source TEXT NOT NULL,
    date   TEXT NOT NULL
);
CREATE TABLE chunks (
    id     TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(id),
    text   TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE VIRTUAL TABLE chunk_terms USING fts5(
    chunk_id UNINDEXED,
    terms,
    tokenize = "unicode61 remove_diacritics 0"
);
CREATE TABLE meta (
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


class Store:
    """Read one knowledge-base file. One instance per thread: it wraps one SQLite connection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"no knowledge base at {self.path}")
        # Read-only: a search can never write to the file or create one beside it.
        self._conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)

    @staticmethod
    def build(
        path: str | Path, docs: Sequence[Document], chunks: Sequence[Chunk], vectors: np.ndarray, embedder_name: str
    ) -> None:
        """Write a new knowledge-base file, then put it in place of the old one in one step.

        ``vectors[i]`` is the embedding of ``chunks[i]``. On any error the old file stays as it was.
        """
        path = Path(path)
        vectors = np.ascontiguousarray(vectors, dtype="<f4")
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError(f"expected one vector per chunk: {len(chunks)} chunks, vectors shape {vectors.shape}")
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(path.name + ".building")
        unfinished.unlink(missing_ok=True)
        try:
            with closing(sqlite3.connect(unfinished)) as conn, conn:  # commit, then close
                conn.execute("PRAGMA foreign_keys = ON")  # a chunk must belong to a stored document
                conn.executescript(_SCHEMA)
                conn.executemany(
                    "INSERT INTO documents (id, title, source, date) VALUES (?, ?, ?, ?)",
                    [(d.id, d.title, d.source, d.date) for d in docs],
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
        except BaseException:
            unfinished.unlink(missing_ok=True)
            raise
        # A file in another format may have left a journal beside it; SQLite would apply it to the new file.
        for leftover in ("-wal", "-shm", "-journal"):
            path.with_name(path.name + leftover).unlink(missing_ok=True)
        os.replace(unfinished, path)

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self._conn.close()

    def check_embedder(self, name: str) -> None:
        """Raise unless the vectors were made by the embedder called ``name``.

        Vectors from different embedders are not comparable, even at the same size.
        """
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
        built_with = row[0] if row else None
        if built_with != name:
            raise ValueError(f"{self.path} was built with the embedder {built_with!r}, not {name!r}; build it again")

    def vector_search(self, query_vector: np.ndarray, k: int) -> list[str]:
        """Ids of the ``k`` chunks whose vectors are nearest the query's, best first."""
        rows = self._conn.execute("SELECT id, vector FROM chunks ORDER BY id").fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(vector for _, vector in rows), dtype="<f4").reshape(len(rows), -1)
        scores = matrix @ query_vector  # cosine similarity: every vector has length 1
        return [rows[i][0] for i in np.argsort(-scores, kind="stable")[:k]]

    def keyword_search(self, query: str, k: int) -> list[str]:
        """Ids of the ``k`` chunks that best match the query's terms (BM25), best first."""
        terms = list(dict.fromkeys(search_terms(query)))
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        rows = self._conn.execute(
            "SELECT chunk_id FROM chunk_terms WHERE chunk_terms MATCH ? ORDER BY bm25(chunk_terms), chunk_id LIMIT ?",
            (match, k),
        )
        return [chunk_id for (chunk_id,) in rows]

    def passage(self, chunk_id: str) -> Passage:
        """The chunk's text with its document's title, source and date."""
        row = self._conn.execute(
            """SELECT c.id, c.doc_id, d.title, d.source, d.date, c.text
               FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id = ?""",
            (chunk_id,),
        ).fetchone()
        return Passage(*row)
