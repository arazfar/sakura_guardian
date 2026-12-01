"""The three shapes the pipeline passes around.

    folder/*.md --metadata--> Document --chunker--> Chunk --embedder--> vector
                                                      \\_______ store _______/
    question --retrieve--> Passage (a chunk plus the facts about its document)
"""

from __future__ import annotations

from dataclasses import dataclass

# Front-matter keys every document file must carry. Other keys are allowed and ignored.
REQUIRED_FRONT_MATTER = ("id", "source", "date", "project")


@dataclass(frozen=True)
class Document:
    """One file: what its front-matter says about it, plus the untouched body text."""

    id: str
    source: str  # normalised: "email" | "document" | "chat" | "minutes"
    date: str  # ISO 8601 calendar date, "YYYY-MM-DD"
    project: str
    title: str  # front-matter `title`, else the mail subject, else the first heading, else the id
    body: str  # everything after the front-matter block, as written
    path: str  # POSIX path relative to the folder that was read


@dataclass(frozen=True)
class Chunk:
    """A passage of a Document: the unit that is searched."""

    chunk_id: str  # f"{doc_id}#{seq:03d}", seq counting the document's passages from 0
    doc_id: str
    text: str  # what is shown
    embed_text: str  # what is indexed: one line saying where the passage is from, then the text


@dataclass(frozen=True)
class Passage:
    """One search result: a chunk's text and where it came from."""

    chunk_id: str
    doc_id: str
    title: str
    source: str  # "email" | "document" | "chat" | "minutes"
    date: str
    text: str
