"""Build one knowledge graph per client: <root>/<client>/**/*.md -> <data>/<client>.sqlite

    uv run python -m kb.ingest                    # every client folder under corpus/
    uv run python -m kb.ingest --client 架空商事    # re-index one client

Each graph is built only from its own client's folder, so client data is never
mixed. Safe to re-run while the retrieval server is reading: a client's graph
is replaced in one transaction (see ``GraphStore.rebuild``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from kb.chunker import chunk_document
from kb.embedder import Embedder, get_embedder
from kb.graph_extract import build_graph, build_people_directory
from kb.metadata import load_corpus
from kb.store import GraphStore, client_db_path

DEFAULT_ROOT = Path("corpus")
DEFAULT_DATA = Path("data")


def ingest(client_dir: Path, data_dir: Path, embedder: Embedder | None = None) -> dict:
    """Rebuild one client's graph from the documents under ``client_dir`` only."""
    client = client_dir.name
    db_path = client_db_path(data_dir, client)
    docs = load_corpus(client_dir)
    if not docs:
        raise ValueError(f"no documents found under {client_dir}")
    chunks = [chunk for doc in docs for chunk in chunk_document(doc)]
    nodes, edges = build_graph(docs, chunks)
    embedder = embedder or get_embedder()
    vectors = embedder.embed_passages([chunk.embed_text for chunk in chunks])
    with GraphStore(db_path) as store:
        store.rebuild(
            client=client,
            docs=docs,
            chunks=chunks,
            nodes=nodes,
            edges=edges,
            vectors=vectors,
            embedder_name=embedder.name,
            people=build_people_directory(docs),
        )
        return {"documents": len(docs), "chunks": len(chunks), **store.stats(), **store.meta()}


def client_dirs(root: Path, client: str | None = None) -> list[Path]:
    """The client folders to index: the named one, or every sub-folder of ``root``."""
    if client is not None:
        client_db_path(".", client)  # rejects names that are not a bare folder name
        if not (root / client).is_dir():
            raise ValueError(f"no folder for client {client!r} under {root}")
        return [root / client]
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="folder with one sub-folder per client")
    parser.add_argument("--client", help="index only this client (default: all)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="where the per-client graphs are written")
    args = parser.parse_args()

    try:
        targets = client_dirs(args.root, args.client)
    except ValueError as exc:
        parser.error(str(exc))
    embedder = get_embedder()  # loaded once; it holds no client data
    failed = False
    for client_dir in targets:
        started = time.perf_counter()
        try:
            result = ingest(client_dir, args.data, embedder)
        except ValueError as exc:  # bad or empty corpus: report it, keep indexing the other clients
            failed = True
            print(f"{client_dir.name}: FAILED, previous graph left as it was\n  {exc}", file=sys.stderr)
            continue
        elapsed = time.perf_counter() - started
        print(f"{client_dir.name}: {result['documents']} docs, {result['chunks']} chunks in {elapsed:.1f}s")
        print(f"  nodes: {result['nodes']}")
        print(f"  edges: {result['edges']}")
    print(f"embedder: {embedder.name}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
