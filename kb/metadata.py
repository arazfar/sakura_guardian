"""Read document files: YAML front-matter (validated) + the untouched Markdown body."""

from __future__ import annotations

import datetime as _dt
import re
import unicodedata
from pathlib import Path
import yaml

from kb.models import REQUIRED_FRONT_MATTER, Document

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


def _derive_title(front_matter_title: object, body: str, doc_id: str) -> str:
    """The front-matter ``title``, else the mail subject, else the first heading, else the id."""
    if isinstance(front_matter_title, str) and front_matter_title.strip():
        return front_matter_title.strip()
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
        # BaseLoader reads every value as the text that was written: an id such as
        # 0123 stays "0123", a date stays a string to be checked below.
        front_matter = yaml.load(match.group(1), Loader=yaml.BaseLoader)
    except yaml.YAMLError as exc:
        reason = " ".join(str(exc).split())
        raise MetadataError([(rel, f"front-matter is not valid YAML ({reason})")]) from exc
    if not isinstance(front_matter, dict):
        raise MetadataError([(rel, "front-matter must be a YAML mapping of key: value lines")])

    reasons: list[str] = []
    fields: dict[str, str] = {}
    missing: list[str] = []
    for key in REQUIRED_FRONT_MATTER:
        raw = front_matter.get(key)
        if raw is None:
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

    if reasons:
        raise MetadataError([(rel, reason) for reason in reasons])

    # Any other key in the front-matter is allowed and ignored.
    return Document(**fields, title=_derive_title(front_matter.get("title"), body, fields["id"]), body=body, path=rel)


def load_corpus(corpus_root: Path) -> list[Document]:
    """Load every ``*.md`` under ``corpus_root`` (recursively), sorted by id.

    Ids must be unique. Raises one ``MetadataError`` listing every problem file.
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

    if problems:
        raise MetadataError(problems)

    return sorted(by_id.values(), key=lambda doc: doc.id)
