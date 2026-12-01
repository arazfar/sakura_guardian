"""All SQLite writes and snapshot reads for knowledge graphs."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .graph import Graph, Node

SEARCH_RESULT_CAP = 25

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS nodes (
        node_type TEXT NOT NULL,
        node_id TEXT NOT NULL,
        name TEXT NOT NULL,
        PRIMARY KEY (node_type, node_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS edges (
        from_type TEXT NOT NULL,
        from_id TEXT NOT NULL,
        relationship TEXT NOT NULL,
        to_type TEXT NOT NULL,
        to_id TEXT NOT NULL,
        PRIMARY KEY (from_type, from_id, relationship, to_type, to_id),
        FOREIGN KEY (from_type, from_id)
            REFERENCES nodes (node_type, node_id) ON DELETE CASCADE,
        FOREIGN KEY (to_type, to_id)
            REFERENCES nodes (node_type, node_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS edge_sources (
        from_type TEXT NOT NULL,
        from_id TEXT NOT NULL,
        relationship TEXT NOT NULL,
        to_type TEXT NOT NULL,
        to_id TEXT NOT NULL,
        filename TEXT NOT NULL,
        PRIMARY KEY (
            from_type, from_id, relationship, to_type, to_id, filename
        ),
        FOREIGN KEY (
            from_type, from_id, relationship, to_type, to_id
        ) REFERENCES edges (
            from_type, from_id, relationship, to_type, to_id
        ) ON DELETE CASCADE
    )
    """,
)

_EDGE_JOINS = """
    FROM edges AS e
    JOIN edge_sources AS s
      ON s.from_type = e.from_type
     AND s.from_id = e.from_id
     AND s.relationship = e.relationship
     AND s.to_type = e.to_type
     AND s.to_id = e.to_id
"""


class GraphUnavailable(RuntimeError):
    """The selected graph cannot be opened or queried."""


class NodeNotFound(LookupError):
    """The selected graph does not contain this source ID."""


class AmbiguousNodeID(LookupError):
    """The source ID occurs under more than one type in the selected graph."""


@dataclass(frozen=True)
class Neighbor:
    direction: str
    relationship: str
    node: Node
    sources: tuple[str, ...]


def rebuild_database(database_path: Path, graph: Graph) -> None:
    """Replace one graph atomically after extraction has fully succeeded."""

    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, isolation_level=None)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("BEGIN IMMEDIATE")
        try:
            for statement in _SCHEMA:
                connection.execute(statement)
            # Cascades clear edges and edge sources; inserts then rebuild state.
            connection.execute("DELETE FROM nodes")
            connection.executemany(
                "INSERT INTO nodes (node_type, node_id, name) VALUES (?, ?, ?)",
                [(n.type, n.id, n.name) for n in graph.ordered_nodes()],
            )
            connection.executemany(
                """
                INSERT INTO edges (
                    from_type, from_id, relationship, to_type, to_id
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [key for key, _ in graph.ordered_edges()],
            )
            connection.executemany(
                """
                INSERT INTO edge_sources (
                    from_type, from_id, relationship, to_type, to_id, filename
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (*key, filename)
                    for key, filenames in graph.ordered_edges()
                    for filename in filenames
                ],
            )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
    finally:
        connection.close()


def _open_readonly(database_path: Path) -> sqlite3.Connection:
    connection: sqlite3.Connection | None = None
    try:
        # mode=ro prohibits both writes and creation of a missing database.
        uri = database_path.absolute().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA query_only = ON")
        return connection
    except sqlite3.Error as exc:
        if connection is not None:
            connection.close()
        raise GraphUnavailable("The graph is unavailable") from exc


def search_nodes(database_path: Path, query: str) -> list[Node]:
    connection = _open_readonly(database_path)
    try:
        escaped = (
            query.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        pattern = f"%{escaped}%"
        rows = connection.execute(
            """
            SELECT node_type, node_id, name
            FROM nodes
            WHERE name LIKE ? ESCAPE '\\' OR node_id LIKE ? ESCAPE '\\'
            ORDER BY name COLLATE NOCASE, node_type, node_id
            LIMIT ?
            """,
            (pattern, pattern, SEARCH_RESULT_CAP),
        ).fetchall()
        return [
            Node(type=row["node_type"], id=row["node_id"], name=row["name"])
            for row in rows
        ]
    except sqlite3.Error as exc:
        raise GraphUnavailable("The graph is unavailable") from exc
    finally:
        connection.close()


def read_neighbors(
    database_path: Path, source_id: str
) -> tuple[Node, list[Neighbor]]:
    """Read a node, its edges, and sources in one consistent read snapshot."""

    connection = _open_readonly(database_path)
    try:
        connection.execute("BEGIN")
        candidates = connection.execute(
            """
            SELECT node_type, node_id, name
            FROM nodes WHERE node_id = ?
            ORDER BY node_type
            """,
            (source_id,),
        ).fetchall()
        if not candidates:
            raise NodeNotFound(source_id)
        if len(candidates) > 1:
            raise AmbiguousNodeID(source_id)

        selected = candidates[0]
        node = Node(
            type=selected["node_type"],
            id=selected["node_id"],
            name=selected["name"],
        )
        rows = connection.execute(
            """
            SELECT
                'outgoing' AS direction,
                e.relationship AS relationship,
                n.node_type AS neighbor_type,
                n.node_id AS neighbor_id,
                n.name AS neighbor_name,
                s.filename AS filename
            """
            + _EDGE_JOINS
            + """
            JOIN nodes AS n
              ON n.node_type = e.to_type AND n.node_id = e.to_id
            WHERE e.from_type = ? AND e.from_id = ?
            UNION ALL
            SELECT
                'incoming' AS direction,
                e.relationship AS relationship,
                n.node_type AS neighbor_type,
                n.node_id AS neighbor_id,
                n.name AS neighbor_name,
                s.filename AS filename
            """
            + _EDGE_JOINS
            + """
            JOIN nodes AS n
              ON n.node_type = e.from_type AND n.node_id = e.from_id
            WHERE e.to_type = ? AND e.to_id = ?
            ORDER BY direction, relationship, neighbor_type, neighbor_id, filename
            """,
            (node.type, node.id, node.type, node.id),
        ).fetchall()
        connection.execute("COMMIT")

        grouped: dict[tuple[str, str, str, str, str], list[str]] = {}
        for row in rows:
            key = (
                row["direction"],
                row["relationship"],
                row["neighbor_type"],
                row["neighbor_id"],
                row["neighbor_name"],
            )
            grouped.setdefault(key, []).append(row["filename"])
        neighbors = [
            Neighbor(
                direction=key[0],
                relationship=key[1],
                node=Node(type=key[2], id=key[3], name=key[4]),
                sources=tuple(sources),
            )
            for key, sources in grouped.items()
        ]
        return node, neighbors
    except (NodeNotFound, AmbiguousNodeID):
        raise
    except sqlite3.Error as exc:
        raise GraphUnavailable("The graph is unavailable") from exc
    finally:
        connection.close()
