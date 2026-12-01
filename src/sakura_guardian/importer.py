"""One-client rebuild orchestration."""

from __future__ import annotations

from kb.embedder import Embedder
from kb.ingest import ingest

from .config import ClientPaths
from .extraction import extract_graph
from .graph import Graph
from .source import read_local_folder, refuse_symlinks
from .store import rebuild_database


def rebuild_client(client: ClientPaths) -> Graph:
    """Read only this client's folder, then replace only this client's DB."""

    graph = extract_graph(read_local_folder(client.source_dir))
    rebuild_database(client.database_path, graph)
    return graph


def rebuild_knowledge(
    client: ClientPaths, embedder: Embedder | None = None
) -> tuple[int, int]:
    """Read only this client's documents, then replace only its knowledge base.

    Returns ``(documents, passages)``. On any failure the previous knowledge
    base stays as it was.
    """

    refuse_symlinks(client.documents_dir)
    return ingest(client.documents_dir, client.knowledge_path, embedder)
