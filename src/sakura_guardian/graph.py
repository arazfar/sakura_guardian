"""Small in-memory representation used between extraction and SQLite."""

from __future__ import annotations

from dataclasses import dataclass, field

NodeKey = tuple[str, str]
EdgeKey = tuple[str, str, str, str, str]


@dataclass(frozen=True)
class Node:
    type: str
    id: str
    name: str

    @property
    def key(self) -> NodeKey:
        return (self.type, self.id)


@dataclass
class Graph:
    nodes: dict[NodeKey, Node] = field(default_factory=dict)
    # The set contains distinct relative source filenames for one merged edge.
    edges: dict[EdgeKey, set[str]] = field(default_factory=dict)

    def ordered_nodes(self) -> list[Node]:
        return [self.nodes[key] for key in sorted(self.nodes)]

    def ordered_edges(self) -> list[tuple[EdgeKey, list[str]]]:
        return [(key, sorted(self.edges[key])) for key in sorted(self.edges)]
