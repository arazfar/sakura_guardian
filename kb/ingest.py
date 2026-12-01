"""Build the knowledge base: a folder of Markdown documents -> one SQLite file.

    uv run python -m kb.ingest tests/fixtures/corpus

Every ``*.md`` under the folder is read, split into passages, embedded and
indexed. Running it again replaces the whole knowledge base.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from kb.chunker import chunk_document
from kb.embedder import Embedder, get_embedder
from kb.metadata import load_corpus
from kb.store import DEFAULT_PATH, Store


def ingest(folder: Path, db_path: Path = DEFAULT_PATH, embedder: Embedder | None = None) -> tuple[int, int]:
    """Rebuild the knowledge base from the documents under ``folder``.

    Returns ``(documents, chunks)``. Raises ``ValueError`` for a document with
    bad front-matter or a folder with no documents; the old file is then left as it was.
    """
    docs = load_corpus(folder)
    if not docs:
        raise ValueError(f"no documents found under {folder}")
    chunks = [chunk for doc in docs for chunk in chunk_document(doc)]
    embedder = embedder or get_embedder()
    vectors = embedder.embed_passages([chunk.embed_text for chunk in chunks])
    with Store(db_path, create=True) as store:
        store.rebuild(docs, chunks, vectors, embedder.name)
    return len(docs), len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="folder of Markdown documents with front-matter")
    parser.add_argument("--db", type=Path, default=DEFAULT_PATH, help=f"file to write (default: {DEFAULT_PATH})")
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        docs, chunks = ingest(args.folder, args.db)
    except ValueError as exc:
        sys.exit(f"ingest failed, {args.db} left as it was\n{exc}")
    print(f"{docs} documents, {chunks} passages -> {args.db} in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
