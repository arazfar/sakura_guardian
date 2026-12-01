"""Parse and validate corpus files: YAML front-matter + untouched markdown body."""

from __future__ import annotations

import datetime as _dt
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import yaml

from kb.access import ACCESS_LEVELS, normalize_access
from kb.models import REQUIRED_FRONT_MATTER, Document

logger = logging.getLogger(__name__)

SOURCES: tuple[str, ...] = ("email", "document", "chat", "minutes")

_SOURCE_ALIASES: dict[str, str] = {
    "email": "email",
    "emails": "email",
    "e-mail": "email",
    "mail": "email",
    "mails": "email",
    "メール": "email",
    "document": "document",
    "documents": "document",
    "doc": "document",
    "docs": "document",
    "文書": "document",
    "資料": "document",
    "chat": "chat",
    "chats": "chat",
    "チャット": "chat",
    "minutes": "minutes",
    "minute": "minutes",
    "議事録": "minutes",
}

# Leading blank lines are tolerated; the block ends at the next `---` (or `...`) line.
_FRONT_MATTER_RE = re.compile(
    r"\A(?:[ \t]*\n)*---[ \t]*\n(.*?)^(?:---|\.\.\.)[ \t]*(?:\n|\Z)",
    re.DOTALL | re.MULTILINE,
)
_DATE_RE = re.compile(
    r"^(\d{4})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*日?"
    r"(?:\s*\([^)]{1,3}\))?"  # weekday, e.g. (火)
    r"(?:[T\s]\s*\d{1,2}:\d{2}.*)?$"  # optional time of day
)
_COMPACT_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_SUBJECT_RE = re.compile(r"^\s*\**(?:subject|件名)\**\s*[:：]\**\s*(.+?)\s*$", re.IGNORECASE)
_HEADING_RE = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_SUBJECT_SCAN_LINES = 15


class _TypedLoader(yaml.SafeLoader):
    """SafeLoader that leaves dates as written.

    PyYAML turns ``2026-11-10`` into a ``date`` and raises a bare ``ValueError``
    on a typo such as ``2026-02-30``; dates are validated here instead.
    """


_TypedLoader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:timestamp"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


class MetadataError(ValueError):
    """One or more corpus files have unusable front-matter.

    ``problems`` holds ``(relative_path, reason)`` pairs, one per problem, so a
    caller can report every bad file in a single pass.
    """

    def __init__(self, problems: list[tuple[str, str]] | str):
        if isinstance(problems, str):
            problems = [("", problems)]
        self.problems: list[tuple[str, str]] = list(problems)
        lines = [f"{path}: {reason}" if path else reason for path, reason in self.problems]
        if len(lines) == 1:
            message = lines[0]
        else:
            message = f"{len(lines)} metadata problems:\n" + "\n".join(f"  - {line}" for line in lines)
        super().__init__(message)


def _normalize_date(value: str) -> str | None:
    text = unicodedata.normalize("NFKC", value).strip()
    match = _DATE_RE.match(text) or _COMPACT_DATE_RE.match(text)
    if not match:
        return None
    try:
        return _dt.date(*(int(part) for part in match.groups())).isoformat()
    except ValueError:
        return None


def _normalize_source(value: str) -> str | None:
    return _SOURCE_ALIASES.get(unicodedata.normalize("NFKC", value).strip().lower())


def _json_safe(value: Any) -> Any:
    """Explicitly tagged YAML dates become ISO strings so ``extra`` can be serialised as JSON."""
    if isinstance(value, (_dt.date, _dt.datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _derive_title(front_matter_title: Any, body: str, doc_id: str) -> str:
    if front_matter_title is not None and str(front_matter_title).strip():
        return str(front_matter_title).strip()
    for line in body.lstrip("\n").split("\n", _SUBJECT_SCAN_LINES)[:_SUBJECT_SCAN_LINES]:
        match = _SUBJECT_RE.match(line)
        if match:
            return match.group(1)
    match = _HEADING_RE.search(body)
    if match:
        return match.group(1).strip()
    return doc_id


def _relative_path(path: Path, corpus_root: Path) -> str:
    try:
        return path.relative_to(corpus_root).as_posix()
    except ValueError:
        return path.as_posix()


def parse_document(path: Path, corpus_root: Path) -> Document:
    """Parse one corpus file. Raises ``MetadataError`` naming every problem in it."""
    path, corpus_root = Path(path), Path(corpus_root)
    rel = _relative_path(path, corpus_root)

    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MetadataError([(rel, f"not valid UTF-8 ({exc.reason} at byte {exc.start})")]) from exc
    except OSError as exc:
        raise MetadataError([(rel, f"cannot read file ({exc.strerror or exc})")]) from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    match = _FRONT_MATTER_RE.match(text)
    if not match:
        raise MetadataError([(rel, "no front-matter block (file must start with '---' and close it with '---')")])
    body = text[match.end() :]

    try:
        # BaseLoader keeps scalars exactly as written (an id such as 0123 is not
        # re-typed to a number); the typed load gives natural types for extra keys.
        as_written = yaml.load(match.group(1), Loader=yaml.BaseLoader)
        typed = yaml.load(match.group(1), Loader=_TypedLoader)
    except (yaml.YAMLError, ValueError) as exc:
        reason = " ".join(str(exc).split())
        raise MetadataError([(rel, f"front-matter is not valid YAML ({reason})")]) from exc
    if not isinstance(as_written, dict) or not isinstance(typed, dict):
        raise MetadataError([(rel, "front-matter must be a YAML mapping of key: value lines")])

    reasons: list[str] = []
    fields: dict[str, str] = {}
    missing: list[str] = []
    for key in REQUIRED_FRONT_MATTER:
        raw = as_written.get(key)
        if key not in as_written or typed.get(key) is None:
            missing.append(key)
        elif isinstance(raw, (dict, list)):
            reasons.append(f"'{key}' must be a single value, not a list or mapping")
        elif not str(raw).strip():
            missing.append(key)
        else:
            fields[key] = str(raw).strip()
    if missing:
        reasons.append("missing or empty required key(s): " + ", ".join(missing))

    if "date" in fields:
        iso = _normalize_date(fields["date"])
        if iso is None:
            reasons.append(f"unparseable date {fields['date']!r} (use YYYY-MM-DD)")
        else:
            fields["date"] = iso
    if "source" in fields:
        source = _normalize_source(fields["source"])
        if source is None:
            reasons.append(f"unknown source {fields['source']!r} (use one of: {', '.join(SOURCES)})")
        else:
            fields["source"] = source
    if "access" in fields:
        fields["access"] = normalize_access(fields["access"])

    if reasons:
        raise MetadataError([(rel, reason) for reason in reasons])

    extra = {
        str(key): _json_safe(value)
        for key, value in typed.items()
        if str(key) not in REQUIRED_FRONT_MATTER and str(key) != "title"
    }
    return Document(
        **fields,
        title=_derive_title(as_written.get("title") if typed.get("title") is not None else None, body, fields["id"]),
        body=body,
        path=rel,
        extra=extra,
    )


def load_corpus(corpus_root: Path, *, strict: bool = True) -> list[Document]:
    """Load every ``*.md`` under ``corpus_root`` (recursively), sorted by id.

    Ids must be unique. ``strict=True`` raises one ``MetadataError`` listing every
    problem file; ``strict=False`` logs a warning per bad file and skips it (for
    a duplicated id, the first file in path order is kept).
    """
    corpus_root = Path(corpus_root)
    if not corpus_root.is_dir():
        raise MetadataError([(corpus_root.as_posix(), "corpus root is not a directory")])

    problems: list[tuple[str, str]] = []
    by_id: dict[str, Document] = {}
    for path in sorted(corpus_root.rglob("*.md")):
        if not path.is_file():
            continue
        try:
            doc = parse_document(path, corpus_root)
        except MetadataError as exc:
            problems.extend(exc.problems)
            continue
        first = by_id.get(doc.id)
        if first is not None:
            problems.append((doc.path, f"duplicate id {doc.id!r} (already used by {first.path})"))
            continue
        by_id[doc.id] = doc

    if problems and strict:
        raise MetadataError(problems)
    for rel, reason in problems:
        logger.warning("skipping %s: %s", rel, reason)

    docs = sorted(by_id.values(), key=lambda doc: doc.id)
    for doc in docs:
        if doc.access not in ACCESS_LEVELS:
            logger.warning(
                "%s: access level %r is not in the access policy, so no role can read this document",
                doc.path,
                doc.access,
            )
    return docs
