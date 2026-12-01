"""Document chunker: ``Document`` -> ``list[Chunk]``.

Every chunk is an exact, whitespace-trimmed span of ``doc.body``; spans are in
order, never overlap, and together cover every non-whitespace character.

Pipeline, shared by all sources:

    body -> units (smallest pieces we do not want to break: a paragraph, a list,
            a table, a heading glued to its first block, one chat message)
         -> oversize units are split (sentence end > line break > hard cut)
         -> consecutive units are packed into chunks of about ``target_chars``,
            never above ``max_chars``

What differs per ``doc.source`` is only how units and sections are found:

* ``document`` / ``minutes`` / anything unrecognised: markdown blocks grouped by
  heading; packing never crosses a section boundary. With no headings this is
  the generic paragraph splitter.
* ``email``: paragraphs of the whole mail (header block first); section = Subject.
* ``chat``: one unit per message; section = channel + time range.

``embed_text`` is ``"<project> | <title> | <section>\\n<text>"`` (empty and
duplicate parts dropped, see ``_header``). The header is paid for out of
``max_chars``: ``len(embed_text) <= max_chars`` always holds, so the cap bounds
what the embedding model actually sees.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from kb.models import Chunk, Document

# The embed_text context header takes at most 80 characters and at most a fifth
# of max_chars, so it cannot dominate the vector.
_HEADER_MAX = 80
_HEADER_SHARE = 5
_STUB_CHARS = 80  # content shorter than this is a fragment, not a chunk of its own

_HEADING = re.compile(r"^(#{1,6})[ \t\u3000]+(\S.*?)[ \t\u3000#]*$")
# Heading conventions common in Japanese business text: "■ 決定事項", "【決定事項】", "**決定事項**"
_PSEUDO_HEADING = re.compile(
    r"^(?:[■◆▼][ \t\u3000]*([^。:\uff1a]{1,30})|【([^】]{1,30})】|\*\*([^*]{1,40})\*\*[:\uff1a]?)$"
)
_PSEUDO_LEVEL = 7  # below every markdown heading level
_LIST_ITEM = re.compile(r"^(?:[-*+][ \t]|\d+[.)][ \t]|[・①-⑳])")
_FENCE = re.compile(r"^\s*(?:```|~~~)")

# Split points, each cut is made right after the match.
_SENTENCE_END = re.compile(
    r"(?:[。！？]|[!?](?![A-Za-z0-9=&/])|\.(?=\s+[A-Z]))[」』)）】\]\"”’]*"
)
_LINE_END = re.compile(r"\n+")
_ITEM_BREAK = re.compile(r"\n+(?=[ \t\u3000]*(?:[-*+][ \t]|\d+[.)][ \t]|[・①-⑳]))")
_FIRST_SPLIT = {"table": _LINE_END, "code": _LINE_END, "list": _ITEM_BREAK}

_SUBJECT = re.compile(r"^(?:Subject|件名)[ \t\u3000]*[:\uff1a][ \t\u3000]*(\S.*?)\s*$", re.I | re.M)

_CHAT_TIME = re.compile(r"\d{1,2}:\d{2}")
# A message starts with a timestamp, optionally preceded by a bullet/bracket and
# up to three name tokens: "[2026-11-19 10:32] 田中 美咲: ...", "10:32 田中: ...",
# "**田中 美咲** 10:32", "- 田中 (10:32): ...".
_CHAT_START = re.compile(
    r"^\W*(?:[^\s\d]\S*\s+){0,3}?\W*(?:\d{4}\D\d{1,2}\D\d{1,2}\D{0,3})?\d{1,2}:\d{2}"
)
_CHAT_SPEAKER = re.compile(r"[^\w\n]*(?:[^\s:\uff1a]{1,15}[ \u3000]?){1,2}[:\uff1a]")


@dataclass
class _Block:
    """A run of same-kind lines in a markdown-ish body."""

    start: int
    end: int
    kind: str  # "heading" | "table" | "list" | "code" | "text"
    level: int = 0  # headings only
    title: str = ""  # headings only


@dataclass
class _Unit:
    """A span that is kept whole unless it is longer than ``max_chars``."""

    start: int
    end: int
    kind: str = "text"
    # Repeated in embed_text when a chunk holds a later piece of this unit
    # without its beginning: a table's header row, a chat message's speaker.
    ctx: str = ""


@dataclass
class _Segment:
    """Blocks that share one heading path; packing never crosses segments."""

    path: str
    level: int
    blocks: list[_Block]
    content: int = 0  # characters of non-heading content


def chunk_document(
    doc: Document, *, target_chars: int = 400, max_chars: int = 500
) -> list[Chunk]:
    """Split ``doc.body`` into ordered, non-overlapping chunks.

    ``len(chunk.embed_text) <= max_chars`` (and therefore ``len(chunk.text)`` too).
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    target_chars = max(1, min(target_chars, max_chars))
    body = doc.body
    if not body.strip():
        return []

    if doc.source == "email":
        grouped = _email(doc, target_chars, max_chars)
    elif doc.source == "chat":
        grouped = _chat(doc, target_chars, max_chars)
    else:
        grouped = _markdown(doc, target_chars, max_chars)

    chunks = []
    for seq, (group, section, header) in enumerate(grouped):
        start, end = group[0].start, group[-1].end
        text = body[start:end]
        carried = list(dict.fromkeys(u.ctx for u in group if u.ctx and u.ctx not in text))
        chunks.append(
            Chunk(
                chunk_id=f"{doc.id}#{seq:03d}",
                doc_id=doc.id,
                seq=seq,
                text=text,
                char_start=start,
                char_end=end,
                section=section,
                embed_text=_embed_text(header, carried, text, max_chars),
            )
        )
    return chunks


# --------------------------------------------------------------------------- sources

_Grouped = list[tuple[list[_Unit], str, str]]  # (units of one chunk, section, embed header)


def _markdown(doc: Document, target: int, max_chars: int) -> _Grouped:
    body = doc.body
    grouped = []
    for segment in _segments(_blocks(body)):
        header = _header(doc, segment.path, max_chars)
        units = _units(body, segment.blocks)
        for group in _pack(body, units, target, _text_cap(header, max_chars)):
            grouped.append((group, segment.path, header))
    return grouped


def _email(doc: Document, target: int, max_chars: int) -> _Grouped:
    body = doc.body
    match = _SUBJECT.search(body)
    subject = _squash(match[1]) if match else _title(doc)
    header = _header(doc, subject, max_chars)
    units = _units(body, _blocks(body))
    groups = _pack(body, units, target, _text_cap(header, max_chars))
    return [(group, subject, header) for group in groups]


def _chat(doc: Document, target: int, max_chars: int) -> _Grouped:
    body = doc.body
    channel = _squash(str(doc.extra.get("channel") or ""))
    header = _header(doc, channel, max_chars)  # the time range stays out of the vector
    grouped = []
    for group in _pack(body, _chat_units(body), target, _text_cap(header, max_chars)):
        times = [m[0] for u in group if (m := _CHAT_TIME.search(u.ctx))]
        span = "" if not times else times[0] if times[0] == times[-1] else f"{times[0]}-{times[-1]}"
        grouped.append((group, " ".join(p for p in (channel, span) if p), header))
    return grouped


def _chat_units(body: str) -> list[_Unit]:
    """One unit per message; lines that do not start a message continue the previous one."""
    lines = []
    pos = 0
    for raw in body.splitlines(keepends=True):
        start, end = _trim(body, pos, pos + len(raw))
        pos += len(raw)
        if start < end:
            lines.append((start, end, body[start:end]))
    # Unfamiliar export format: treat every line as a message.
    has_starts = any(_CHAT_START.match(line) for _, _, line in lines)

    units: list[_Unit] = []
    for start, end, line in lines:
        is_start = not has_starts or _CHAT_START.match(line) or _HEADING.match(line)
        if units and not is_start:
            units[-1].end = end
        else:
            units.append(_Unit(start, end, ctx=_message_prefix(line)))
    return units


def _message_prefix(line: str) -> str:
    """Timestamp and speaker of a message line, e.g. ``[2026-11-19 10:32] 田中 美咲:``."""
    match = _CHAT_START.match(line)
    if not match:
        return ""
    end = match.end()
    if speaker := _CHAT_SPEAKER.match(line, end):
        end = speaker.end()
    return line[:end].strip()


# --------------------------------------------------------------------------- markdown structure


def _blocks(body: str) -> list[_Block]:
    blocks: list[_Block] = []
    prev: _Block | None = None  # block the next line may extend; None after a blank line
    in_fence = False
    pos = 0
    for raw in body.splitlines(keepends=True):
        start, end = _trim(body, pos, pos + len(raw))
        pos += len(raw)
        if in_fence:  # everything up to the closing fence is one block, blank lines included
            if start < end:
                blocks[-1].end = end
                in_fence = not _FENCE.match(raw)
            continue
        if start == end:
            prev = None
            continue
        kind, level, title = _classify(body[start:end])
        continues_list = prev is not None and prev.kind == "list" and kind == "text" and raw[0].isspace()
        if prev is not None and kind not in ("heading", "code") and (prev.kind == kind or continues_list):
            prev.end = end
        else:
            prev = _Block(start, end, kind, level, title)
            blocks.append(prev)
        in_fence = kind == "code"
    return blocks


def _classify(line: str) -> tuple[str, int, str]:
    if _FENCE.match(line):
        return "code", 0, ""
    if match := _HEADING.match(line):
        return "heading", len(match[1]), match[2]
    if match := _PSEUDO_HEADING.match(line):
        return "heading", _PSEUDO_LEVEL, next(g for g in match.groups() if g).strip()
    if line.startswith("|"):
        return "table", 0, ""
    if _LIST_ITEM.match(line):
        return "list", 0, ""
    return "text", 0, ""


def _segments(blocks: list[_Block]) -> list[_Segment]:
    """Group blocks under their heading path.

    A heading with nothing under it, or with only a short stub before its first
    sub-heading, is merged into the section that follows instead of standing alone.
    """
    headings = [b for b in blocks if b.kind == "heading"]
    top_level = [b for b in headings if b.level == 1]
    # A single leading H1 is the document title, not a section: keep it out of the path.
    doc_title = top_level[0] if len(top_level) == 1 and top_level[0] is headings[0] else None

    segments: list[_Segment] = []
    stack: list[_Block] = []
    for block in blocks:
        if block.kind != "heading":
            if not segments:
                segments.append(_Segment("", 0, []))
            segments[-1].blocks.append(block)
            segments[-1].content += block.end - block.start
            continue
        while stack and stack[-1].level >= block.level:
            stack.pop()
        stack.append(block)
        path = " > ".join(h.title for h in stack if h is not doc_title)
        last = segments[-1] if segments else None
        if last and (last.content == 0 or (last.content < _STUB_CHARS and block.level > last.level)):
            last.path, last.level = path, block.level
            last.blocks.append(block)
        else:
            segments.append(_Segment(path, block.level, [block]))
    return segments


def _units(body: str, blocks: list[_Block]) -> list[_Unit]:
    """One unit per block, with headings glued to the block that follows them."""
    units: list[_Unit] = []
    heading_start: int | None = None
    heading_end = 0
    for block in blocks:
        if block.kind == "heading":
            if heading_start is None:
                heading_start = block.start
            heading_end = block.end
            continue
        header_row = body[block.start : block.end].split("\n", 1)[0].strip() if block.kind == "table" else ""
        start = block.start if heading_start is None else heading_start
        units.append(_Unit(start, block.end, block.kind, header_row))
        heading_start = None
    if heading_start is not None:  # heading(s) at the very end with nothing after them
        units.append(_Unit(heading_start, heading_end))
    return units


# --------------------------------------------------------------------------- packing


def _pack(body: str, units: list[_Unit], target: int, max_chars: int) -> list[list[_Unit]]:
    target = min(target, max_chars)
    pieces: list[_Unit] = []
    for unit in units:
        if unit.end - unit.start > max_chars:
            pieces.extend(_split(body, unit, target, max_chars))
        else:
            pieces.append(unit)
    return _group(pieces, target, max_chars)


def _group(units: list[_Unit], target: int, max_chars: int) -> list[list[_Unit]]:
    """Pack consecutive units (each <= max_chars) into groups of about ``target`` chars.

    Everything that fits in ``max_chars`` stays together. Otherwise the sizes are
    evened out: with n = ceil(total / target) groups, group k ends at the unit
    boundary nearest to k/n of the way through, so no small leftover remains.
    """
    if not units:
        return []
    origin = units[0].start
    total = units[-1].end - origin
    if total <= max_chars:
        return [units]
    budget = total / math.ceil(total / target)
    groups = [[units[0]]]
    for unit in units[1:]:
        current = groups[-1]
        goal = origin + budget * len(groups)  # where the current group should end
        stop_is_nearer = goal - current[-1].end < unit.end - goal
        if stop_is_nearer or unit.end - current[0].start > max_chars:
            groups.append([unit])
        else:
            current.append(unit)
    if len(groups) > 1:  # a fragment left at the end joins the previous group if it fits
        last, before = groups[-1], groups[-2]
        if last[-1].end - last[0].start < _STUB_CHARS and last[-1].end - before[0].start <= max_chars:
            before.extend(groups.pop())
    return groups


def _split(body: str, unit: _Unit, target: int, max_chars: int) -> list[_Unit]:
    """Break an oversize unit into pieces <= max_chars at the best boundary available.

    Tables split between rows and lists between items first; then sentence ends,
    then line breaks, then (a single run of text longer than the cap) even hard cuts.
    """
    spans = [(unit.start, unit.end)]
    for pattern in filter(None, (_FIRST_SPLIT.get(unit.kind), _SENTENCE_END, _LINE_END)):
        spans = [
            piece
            for start, end in spans
            for piece in ([(start, end)] if end - start <= max_chars else _cut(body, start, end, pattern))
        ]
    atoms = []
    for start, end in spans:
        size = math.ceil((end - start) / math.ceil((end - start) / max_chars))
        for cut in range(start, end, size):
            piece = _trim(body, cut, min(cut + size, end))
            if piece[0] < piece[1]:
                atoms.append(_Unit(*piece))
    return [
        _Unit(group[0].start, group[-1].end, unit.kind, unit.ctx)
        for group in _group(atoms, target, max_chars)
    ]


def _cut(body: str, start: int, end: int, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """Split [start, end) after every match of ``pattern``; spans come back trimmed."""
    spans = []
    pos = start
    for match in pattern.finditer(body, start, end):
        spans.append(_trim(body, pos, match.end()))
        pos = match.end()
    spans.append(_trim(body, pos, end))
    return [(s, e) for s, e in spans if s < e]


def _trim(body: str, start: int, end: int) -> tuple[int, int]:
    while start < end and body[start].isspace():
        start += 1
    while end > start and body[end - 1].isspace():
        end -= 1
    return start, end


# --------------------------------------------------------------------------- embed_text


def _header(doc: Document, context: str, max_chars: int) -> str:
    """Context line for embed_text: ``"<project> | <title> | <context>"``.

    Parts already contained in the title are dropped (a minutes title usually
    contains the project, an email's section is its subject). If the line is too
    long the least specific parts go first: project, title, outer headings.
    """
    limit = min(_HEADER_MAX, max_chars // _HEADER_SHARE)
    title = _title(doc)
    project = _squash(doc.project)
    parts = []
    if project and project not in title:
        parts.append(project)
    if title:
        parts.append(title)
    if context and context not in title:
        parts.append(context)
    while len(parts) > 1 and len(" | ".join(parts)) > limit:
        parts.pop(0)
    header = " | ".join(parts)
    while len(header) > limit and " > " in header:
        header = header.split(" > ", 1)[1]
    return header[:limit]


def _text_cap(header: str, max_chars: int) -> int:
    """Longest chunk text that still leaves room for ``header`` and a newline."""
    return max_chars - len(header) - 1 if header else max_chars


def _embed_text(header: str, carried: list[str], text: str, max_chars: int) -> str:
    """Header line, carried lines (table header row, chat speaker), then the chunk text."""
    room = max_chars - len(text)
    lines = []
    for line in carried:
        line = line[: max(0, min(_HEADER_MAX, room - 1))]
        if line:
            lines.append(line)
            room -= len(line) + 1
    header = header[: max(0, room - 1)]  # only shortened when carried lines took its room
    if header:
        lines.insert(0, header)
    return "\n".join([*lines, text])


def _title(doc: Document) -> str:
    """The document title, unless it is only the id fallback (noise for retrieval)."""
    return "" if doc.title == doc.id else _squash(doc.title)


def _squash(text: str) -> str:
    return " ".join(text.split())
