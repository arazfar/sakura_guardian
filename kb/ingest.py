"""Build a knowledge base: a folder of Markdown documents -> one SQLite file."""

from __future__ import annotations

from pathlib import Path

from kb.chunker import chunk_document
from kb.embedder import Embedder, get_embedder
from kb.metadata import load_corpus
from kb.store import Store


def ingest(folder: Path, db_path: Path, embedder: Embedder | None = None) -> tuple[int, int]:
    """Read every ``*.md`` under ``folder``, split it into passages, embed and index them.

    Replaces the file at ``db_path`` and returns ``(documents, passages)``. A
    folder with no documents gives an empty knowledge base. A document with
    bad front-matter raises ``ValueError`` and leaves the old file as it was.
    """
    docs = load_corpus(folder)
    chunks = [chunk for doc in docs for chunk in chunk_document(doc)]
    embedder = embedder or get_embedder()
    vectors = embedder.embed_passages([chunk.embed_text for chunk in chunks])
    Store.build(db_path, docs, chunks, vectors, embedder.name)
    return len(docs), len(chunks)
