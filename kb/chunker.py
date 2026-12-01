"""Split a document into passages: the unit that is searched and shown.

A new passage starts at each Markdown heading, so a passage is usually one
section. Paragraphs, lists and tables are kept whole. A section longer than
``MAX_CHARS`` is split between paragraphs, and a single paragraph longer than
that between its lines or sentences. (brief.md: "chunks of ~300-500 characters,
on paragraph boundaries where possible".)
"""

from __future__ import annotations

import re

from kb.models import Chunk, Document

MAX_CHARS = 500
MIN_CHARS = 80  # a heading does not start a new passage while the current one is shorter than this

_BLANK_LINES = re.compile(r"\n\s*\n")
_HEADING = re.compile(r"(#{2,6})\s+(.+)")  # a single "#" is the document's own title
_AFTER_SENTENCE_OR_LINE = re.compile(r"(?<=[。！？\n])")


def chunk_document(doc: Document) -> list[Chunk]:
    """The passages of ``doc``, in order. Together they hold all of its text."""
    passages: list[tuple[str, str]] = []  # (text, the headings it sits under)
    current = ""
    headings: dict[int, str] = {}  # heading level -> the heading now open at that level
    for block in _BLANK_LINES.split(doc.body.strip()):
        for piece in _pieces(block.strip()):
            new_section = piece.startswith("#") and len(current) >= MIN_CHARS
            if current and (new_section or len(current) + len(piece) + 2 > MAX_CHARS):
                passages.append((current, " > ".join(headings.values())))
                current = piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
            if heading := _HEADING.match(piece):
                level = len(heading[1])
                headings = {above: name for above, name in headings.items() if above < level} | {level: heading[2]}
    if current:
        passages.append((current, " > ".join(headings.values())))

    # What is indexed is the passage under one line saying where it is from, so a
    # passage that never names its project, document or section can be found by them.
    title = "" if doc.title == doc.id else doc.title  # a title that is only the id says nothing
    project = "" if doc.project in title else doc.project  # the title of minutes usually names the project already
    return [
        Chunk(
            chunk_id=f"{doc.id}#{seq:03d}",
            doc_id=doc.id,
            text=text,
            embed_text=" | ".join(part for part in (project, title, section) if part) + "\n" + text,
        )
        for seq, (text, section) in enumerate(passages)
    ]


def _pieces(block: str) -> list[str]:
    """The block itself or, if it is longer than ``MAX_CHARS``, its lines and sentences packed into pieces that fit."""
    if len(block) <= MAX_CHARS:
        return [block] if block else []
    pieces: list[str] = []
    current = ""
    for part in _AFTER_SENTENCE_OR_LINE.split(block):
        for start in range(0, len(part), MAX_CHARS):  # a run with no sentence end at all is cut where it must be
            bit = part[start : start + MAX_CHARS]
            if len(current) + len(bit) > MAX_CHARS:
                pieces.append(current.strip())
                current = ""
            current += bit
    return [piece for piece in (*pieces, current.strip()) if piece]
