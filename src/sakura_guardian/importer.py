"""One-client rebuild orchestration."""

from __future__ import annotations

from .config import ClientPaths
from .extraction import extract_graph
from .graph import Graph
from .source import read_local_folder
from .store import rebuild_database


def rebuild_client(client: ClientPaths) -> Graph:
    """Read only this client's folder, then replace only this client's DB."""

    graph = extract_graph(read_local_folder(client.source_dir))
    rebuild_database(client.database_path, graph)
    return graph
