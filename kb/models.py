"""Shared data contract for the knowledge-base pipeline.

    corpus/*.md --metadata--> Document --chunker--> Chunk --embedder--> vectors
                                  \\________ graph_extract ________/
                                              Node / Edge  --> knowledge graph store

Every stage exchanges only these types, so the stages can be built and tested
independently. Change this file only by agreement: all stages depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Front-matter keys every corpus file must carry (see brief.md, "Corpus").
REQUIRED_FRONT_MATTER = (
    "id",
    "source",
    "doc_type",
    "date",
    "author",
    "author_role",
    "project",
    "access",
)


@dataclass(frozen=True)
class Document:
    """One corpus file: its front-matter plus the untouched body text."""

    id: str
    source: str  # normalised: "email" | "document" | "chat" | "minutes"
    doc_type: str  # e.g. "email", "minutes", "chat", "proposal", "spec", "memo"
    date: str  # ISO 8601 calendar date, "YYYY-MM-DD"
    author: str
    author_role: str
    project: str
    access: str  # access level required to read this doc, e.g. "all", "manager"
    title: str  # front-matter `title`, else first heading / subject, else id
    body: str  # everything after the front-matter block, byte-for-byte
    path: str  # POSIX path relative to the corpus root
    extra: dict[str, Any] = field(default_factory=dict)  # other front-matter keys


@dataclass(frozen=True)
class Chunk:
    """A contiguous span of a Document body.

    Invariant: ``text == document.body[char_start:char_end]``. The UI relies on
    it to highlight quotes in the source document.
    """

    chunk_id: str  # f"{doc_id}#{seq:03d}"
    doc_id: str
    seq: int  # 0-based position within the document
    text: str
    char_start: int
    char_end: int
    section: str  # heading path / subject / speaker context; "" when none
    embed_text: str  # what the embedding model sees: context header + text (no model prefixes)


@dataclass(frozen=True)
class Node:
    """A knowledge-graph node.

    ``id`` is unique within one client's graph and prefixed by kind:
    ``doc:<doc_id>``, ``chunk:<chunk_id>``, ``person:<key>``, ``project:<key>``,
    ``decision:<doc_id>#NN``, ``action:<doc_id>#NN``.

    Every node except Person and Project carries ``props["access"]``, the access
    level of the document it came from; the store refuses to load one without it.
    """

    id: str
    label: str  # "Document" | "Chunk" | "Person" | "Project" | "Decision" | "ActionItem"
    props: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    """A directed, typed knowledge-graph edge between two node ids."""

    src: str
    dst: str
    type: str  # HAS_CHUNK, NEXT, AUTHORED, PART_OF, MENTIONS, SENT_TO, ATTENDED, POSTED_IN,
    #            REFERENCES, DECIDED, HAS_ACTION, ASSIGNED_TO, IN_CHUNK (see kb/graph_extract.py)
    props: dict[str, Any] = field(default_factory=dict)
