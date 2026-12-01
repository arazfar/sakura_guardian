"""The three shapes the pipeline passes around.

    folder/*.md --metadata--> Document --chunker--> Chunk --embedder--> vector
                                                      \\_______ store _______/
    question --retrieve--> Passage (a chunk plus the facts about its document)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Front-matter keys every document file must carry (see brief.md, "Corpus").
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
    """One file: its front-matter plus the untouched body text."""

    id: str
    source: str  # normalised: "email" | "document" | "chat" | "minutes"
    doc_type: str  # e.g. "email", "minutes", "chat", "proposal", "spec", "memo"
    date: str  # ISO 8601 calendar date, "YYYY-MM-DD"
    author: str
    author_role: str
    project: str
    access: str  # who may read it: "all" or "manager" (see kb/access.py)
    title: str  # front-matter `title`, else first heading / subject, else id
    body: str  # everything after the front-matter block, byte-for-byte
    path: str  # POSIX path relative to the folder that was ingested
    extra: dict[str, Any] = field(default_factory=dict)  # other front-matter keys


@dataclass(frozen=True)
class Chunk:
    """A contiguous span of a Document body: the unit that is searched.

    Invariant: ``text == document.body[char_start:char_end]``.
    """

    chunk_id: str  # f"{doc_id}#{seq:03d}"
    doc_id: str
    seq: int  # 0-based position within the document
    text: str
    char_start: int
    char_end: int
    section: str  # heading path / subject / channel; "" when none
    embed_text: str  # what gets indexed: a short context header + text


@dataclass(frozen=True)
class Passage:
    """One search result: a chunk's text and where it came from."""

    chunk_id: str
    doc_id: str
    title: str
    source: str  # "email" | "document" | "chat" | "minutes"
    date: str
    text: str
