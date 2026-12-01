"""Turn documents + chunks into knowledge-graph nodes and edges.

Everything that reads a document *body* is pattern-driven and tolerant: when a
pattern is absent the result is fewer edges, never an exception and never a
guess. Person resolution favours precision: a missing edge is acceptable, a
wrong merge or a wrong MENTIONS edge is not.

Node ids: ``doc:<id>``, ``chunk:<chunk_id>``, ``person:<key>``, ``project:<key>``,
``decision:<doc_id>#<n>``, ``action:<doc_id>#<n>``.
"""

from __future__ import annotations

import datetime as _dt
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Sequence

from kb.access import can_read, normalize_role
from kb.models import Chunk, Document, Edge, Node

# `org` value for people on our own side (the vendor writing these documents).
OUR_ORG = "自社"

# ---------------------------------------------------------------------------
# Small vocabularies (extend here, not in the code below)
# ---------------------------------------------------------------------------

_TITLES = (
    "代表取締役", "取締役", "事業部長", "本部長", "副部長", "部長代理", "部長", "次長",
    "課長代理", "課長", "係長", "主任", "主査", "室長", "所長", "支店長", "副社長", "社長",
    "専務", "常務", "会長", "マネージャー", "マネージャ", "リーダー",
)  # fmt: skip
_HONORIFICS = ("様", "さま", "さん", "氏", "殿", "くん", "君")
_SUFFIXES = tuple(sorted(_TITLES + _HONORIFICS, key=len, reverse=True))
_AMBIGUOUS_TITLE = "本部長"  # glued to a name it can also be "<...本>" + "部長"
_MAX_TITLED_SURNAME_CHARS = 3

# Tokens that are never a person's name ...
_NOT_NAMES = frozenset(
    {
        "営業", "技術", "管理職", "開発", "総務", "経理", "人事", "設備", "法務", "購買", "品質",
        "製造", "企画", "広報", "運用", "保守", "顧客", "先方", "当社", "弊社", "自社", "御社",
        "貴社", "各社", "各位", "担当", "担当者", "全員", "一同", "関係者", "メーカー", "事務局",
        "他", "ほか", "以上", "欠席", "なし", "未定",
    }
    | set(_TITLES)
    | set(_HONORIFICS)
)  # fmt: skip
# ... and fragments that mark a group, a company or a function rather than a person.
_NOT_NAME_PARTS = (
    "チーム", "グループ", "各位", "一同", "御中", "事務局", "会社", "商事", "担当", "関係者",
    "メンバー", "窓口", "サポート", "全員", "皆様", "皆さま", "システム", "センター",
)  # fmt: skip
_NOT_NAME_LATIN = frozenset(
    {"all", "team", "info", "admin", "support", "sales", "dev", "bot", "system", "noreply", "no-reply", "http", "https"}
)
_ORG_UNIT_SUFFIXES = ("本部", "部", "課", "室", "係", "局", "チーム", "グループ", "センター")
_SURNAMES_LIKE_ORG_UNITS = frozenset({"長谷部", "日下部", "曽我部", "長宗我部"})
_COMPANY_MARKERS = ("株式会社", "有限会社", "合同会社", "(株)", "(有)", "商事", "会社", "工業", "電機", "産業", "銀行", "製作所")
_COMPANY_AFFIXES = ("株式会社", "有限会社", "合同会社", "(株)", "(有)")
_OUR_SIDE_WORDS = frozenset({"当社", "弊社", "自社"})
# A bare surname may directly follow these words ("弊社佐藤より...").
_OK_PREFIXES = ("弊社", "当社", "担当")

_ATTENDEE_LABELS = ("出席者", "参加者", "出席メンバー", "参加メンバー", "attendees", "participants")
_DECISION_HEADINGS = ("決定事項", "合意事項", "決定内容", "decisions")
_ACTION_HEADINGS = ("アクションアイテム", "アクション", "宿題", "todo", "to do", "action items")
_MAX_SECTION_HEADING_CHARS = 20  # longer headings are titles, not "決定事項"-style section names
_ASSIGNEE_COLUMNS = ("担当", "owner", "assignee", "誰が")
_TASK_COLUMNS = ("内容", "タスク", "アクション", "項目", "task", "action", "宿題", "やること")
_DUE_COLUMNS = ("期限", "期日", "締切", "〆切", "due", "いつまで")

_HEADER_KEYS = {
    "from": "from", "差出人": "from", "送信者": "from",
    "to": "to", "宛先": "to",
    "cc": "cc",
}  # fmt: skip
_HEADER_SCAN_LINES = 15

# ---------------------------------------------------------------------------
# Character classes and regexes
# ---------------------------------------------------------------------------

_KANJI = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆ヶ"  # CJK ideographs
_HIRA = "\u3041-\u3096"
_KATA = "\u30a1-\u30fa\u30fc"  # excludes the middle dot ・
_WORD = _KANJI + _KATA + "A-Za-z0-9"  # characters that glue a surname into a longer word

_NAME_TOKEN_RE = re.compile(rf"^(?:[{_KANJI}{_HIRA}{_KATA}]{{1,8}}|[A-Za-z][A-Za-z.'\-]{{0,19}})$")
_EMAIL_RE = re.compile(r"<?\b([\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+)>?")
_PAREN_RE = re.compile(r"\(([^()]*)\)")
_SUFFIX_RE = re.compile(r"[ ]?(?:" + "|".join(map(re.escape, _SUFFIXES)) + ")")
_WORD_CHAR_RE = re.compile(rf"[{_WORD}]")
# What may follow a bare surname: a particle, punctuation, or the end of the line.
_BARE_OK_RE = re.compile(rf"[{_HIRA}]|[ \t]*(?:\Z|\n|[^\w\s])")
_HEADER_LINE_RE = re.compile(rf"^\s*\**([A-Za-z]{{2,4}}|[{_KANJI}]{{2,3}})\**\s*:\**\s*(.*)$")
_LABEL_LINE_RE = re.compile(
    r"^\s*(?:[-*+・]\s*)?\**(" + "|".join(_ATTENDEE_LABELS) + r")\**\s*(?:\(([^)]*)\))?\s*\**\s*:\**\s*(.*)$",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*(?:[-*+]\s+|・\s*|\d+[.)]\s+)(.*)$")
_MD_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_ALT_HEADING_RE = re.compile(r"^[ \t]*(?:[■□●◆◇▼]\s*(.+?)|【(.+?)】|\[(.+?)\])[ \t]*$")
_HEADING_NUMBER_RE = re.compile(r"^\s*\d+(?:\.\d+)*[.)、]?\s*")
_CHAT_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?"
    r"(?:\[[^\]\n]{1,40}\]\s*|(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T])?\d{1,2}:\d{2}(?::\d{2})?\s+)?"
    r"\**([^:\[\]\n]{1,30}?)\**\s*(?:\(\d{1,2}:\d{2}(?::\d{2})?\))?\s*:\s*\S"
)
_CHAT_NAME_TIME_RE = re.compile(r"^\s*\**([^:\[\]\n\d]{1,30}?)\**\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AP]M)?\s*$", re.IGNORECASE)
_CHECKBOX_RE = re.compile(r"^\[[ xX]\]\s*")
_DUE_INLINE_RE = re.compile(
    r"(?:期限|期日|締切|〆切|due)\s*:?\s*((?:\d{4}[-/年])?\d{1,2}[-/月]\d{1,2}日?)"
    r"|((?:\d{4}[-/年])?\d{1,2}[-/月]\d{1,2}日?)\s*(?:まで|迄|〆)",
    re.IGNORECASE,
)
_ASSIGNEE_INLINE_RE = re.compile(r"担当者?\s*:\s*([^)、,;。]+)")
_DUE_PARTS_RE = re.compile(r"^(?:(\d{4})[-/年])?(\d{1,2})[-/月](\d{1,2})日?$")


def _nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _squash(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Parsing one written name ("山本 部長(架空商事 情報システム部) <y@example>")
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ref:
    """One occurrence of a name in a structured field, split into its parts."""

    surname: str  # the family name, or the whole token when the name is unsplit
    given: str = ""
    title: str = ""
    role: str = ""
    org: str = ""
    dept: str = ""
    email: str = ""
    surface: str = ""  # as written, without e-mail and parentheses
    signal: bool = False  # written in a way that marks a person (given name, title, honorific)
    alt_surname: str = ""  # "田中本部長" reads as 田中本+部長 or 田中+本部長; this is the second reading

    @property
    def domain(self) -> str:
        return self.email.rpartition("@")[2]


def _org_of(token: str) -> str:
    """Normalised organisation name if the token names one, else ''."""
    if token in _OUR_SIDE_WORDS:
        return OUR_ORG
    if not any(marker in token for marker in _COMPANY_MARKERS):
        return ""
    for affix in _COMPANY_AFFIXES:
        token = token.replace(affix, "")
    return token.strip()


def _is_org_unit(token: str) -> bool:
    """営業部, 総務課, ... Two-character names such as 阿部 and 服部 are family names."""
    return len(token) >= 3 and token.endswith(_ORG_UNIT_SUFFIXES) and token not in _SURNAMES_LIKE_ORG_UNITS


def _role_of(token: str, known_roles: frozenset[str]) -> str:
    return normalize_role(token) or (token if token in known_roles else "")


def _parse_affiliation(content: str, known_roles: frozenset[str]) -> dict[str, str]:
    """Split "架空商事 情報システム部" / "営業" into role / org / dept / title."""
    out = {"role": "", "org": "", "dept": "", "title": ""}
    tokens = [tok for tok in re.split(r"[\s・/,、]+", content) if tok]
    for index, token in enumerate(tokens):
        role = _role_of(token, known_roles)
        if role:
            out["role"] = out["role"] or role
        elif token in _TITLES:
            out["title"] = out["title"] or token
        elif _org_of(token):
            out["org"] = out["org"] or _org_of(token)
        elif _is_org_unit(token):
            out["dept"] = out["dept"] or token
        elif index == 0 and len(tokens) > 1 and _is_org_unit(tokens[1]):
            out["org"] = out["org"] or token  # "<company> <department>"
    if not out["org"] and normalize_role(out["role"]):
        out["org"] = OUR_ORG  # an internal role with no company named means our side
    return out


def _is_name_token(token: str) -> bool:
    if not _NAME_TOKEN_RE.match(token) or token in _NOT_NAMES or token.lower() in _NOT_NAME_LATIN:
        return False
    return not any(part in token for part in _NOT_NAME_PARTS)


def _parse_person(raw: object, known_roles: frozenset[str] = frozenset()) -> _Ref | None:
    """Parse a written name; ``None`` when it does not look like one person."""
    if not isinstance(raw, str):
        return None
    text = _nfkc(raw).strip().strip("\"'「」")
    email = ""
    match = _EMAIL_RE.search(text)
    if match:
        email = match.group(1).lower()
        text = text[: match.start()] + " " + text[match.end() :]
    affiliation = {"role": "", "org": "", "dept": "", "title": ""}
    for paren in _PAREN_RE.finditer(text):
        for key, value in _parse_affiliation(paren.group(1), known_roles).items():
            affiliation[key] = affiliation[key] or value
    text = _squash(_PAREN_RE.sub(" ", text).strip("<>\"' "))
    surface = text

    if text.replace(" ", "") in _NOT_NAMES:  # a bare title or role, e.g. "本部長"
        return None
    title, honorific, alt_surname = "", False, ""
    stripped = True
    while stripped:
        stripped = False
        for suffix in _SUFFIXES:
            if text.endswith(suffix) and len(text) > len(suffix):
                if suffix == _AMBIGUOUS_TITLE and not text[: -len(suffix)].endswith(" "):
                    # Glued "X本部長": surnames ending in 本 (山本, 松本, ...) are far more
                    # common than the title 本部長, so read it as X本 + 部長 by default.
                    alt_surname = text[: -len(suffix)]
                    suffix = suffix[1:]
                text = text[: -len(suffix)].rstrip()
                if suffix in _TITLES:
                    title = title or suffix
                else:
                    honorific = True
                stripped = True
                break

    tokens = text.split(" ") if text else []
    org, dept = affiliation["org"], affiliation["dept"]
    while len(tokens) > 1 and (_org_of(tokens[0]) or _is_org_unit(tokens[0])):
        # "架空商事 情報システム部 山本部長": company and department written before the name
        if _org_of(tokens[0]):
            org = org or _org_of(tokens[0])
        else:
            dept = dept or tokens[0]
        tokens = tokens[1:]
    if len(tokens) == 1:
        surname, given = tokens[0], ""
        if not _is_name_token(surname) or _is_org_unit(surname):
            return None
        if title and len(surname) > _MAX_TITLED_SURNAME_CHARS:  # "経営企画部長" is a post, not 経営企画さん
            return None
        if not _is_name_token(alt_surname):
            alt_surname = ""
    elif len(tokens) == 2:
        surname, given = tokens
        if not _is_name_token(surname) or not _is_name_token(given) or _is_org_unit(given):
            return None
    else:
        return None
    return _Ref(
        surname=surname,
        given=given,
        title=title or affiliation["title"],
        role=affiliation["role"],
        org=org,
        dept=dept,
        email=email,
        surface=surface,
        signal=bool(given or title or honorific),
        alt_surname="" if given else alt_surname,
    )


def _split_names(value: str) -> list[str]:
    """Split a list of names on 、 , ; / ・ outside parentheses and angle brackets."""
    parts, depth, current = [], 0, []
    for char in _nfkc(value):
        if char in "(<":
            depth += 1
        elif char in ")>":
            depth = max(0, depth - 1)
        if depth == 0 and char in "、,;/・":
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _as_name_list(value: Any) -> list[str]:
    """A front-matter value (string or list) as a flat list of written names."""
    if isinstance(value, str):
        return _split_names(value)
    if isinstance(value, (list, tuple)):
        return [name for item in value if isinstance(item, str) for name in _split_names(item)]
    return []


# ---------------------------------------------------------------------------
# Reading structured lines out of a body
# ---------------------------------------------------------------------------


def _email_headers(body: str) -> dict[str, list[str]]:
    """From / To / Cc names from header lines among the first lines of the body."""
    headers: dict[str, list[str]] = {}
    for line in body.lstrip("\n").split("\n")[:_HEADER_SCAN_LINES]:
        match = _HEADER_LINE_RE.match(_nfkc(line))
        if not match:
            continue
        kind = _HEADER_KEYS.get(match.group(1).lower())
        if kind:
            headers.setdefault(kind, []).extend(_split_names(match.group(2)))
    return headers


def _attendee_entries(body: str) -> list[tuple[str, str]]:
    """(written name, org implied by a group label) for every listed attendee."""
    entries: list[tuple[str, str]] = []
    lines = [_nfkc(line) for line in body.split("\n")]

    def bullets_after(start: int, stop_at_blank: bool) -> Iterator[str]:
        for line in lines[start:]:
            if _MD_HEADING_RE.match(line) or _ALT_HEADING_RE.match(line):
                return
            if not line.strip():
                if stop_at_blank:
                    return
                continue
            bullet = _BULLET_RE.match(line)
            if not bullet:
                return
            yield bullet.group(1)

    def add(value: str, org: str) -> None:
        group, sep, rest = value.partition(":")
        if sep and _org_of(group.strip()):  # "架空商事: 山本部長、小林様"
            org, value = _org_of(group.strip()), rest
        entries.extend((name, org) for name in _split_names(value))

    for index, line in enumerate(lines):
        label = _LABEL_LINE_RE.match(line)
        if label:
            org = _org_of((label.group(2) or "").strip())  # "出席者(架空商事): ..."
            if label.group(3).strip():
                add(label.group(3), org)
            else:
                for item in bullets_after(index + 1, stop_at_blank=True):
                    add(item, org)
            continue
        heading = _MD_HEADING_RE.match(line)
        if heading and _HEADING_NUMBER_RE.sub("", heading.group(2)).strip().lower() in _ATTENDEE_LABELS:
            for item in bullets_after(index + 1, stop_at_blank=False):
                add(item, "")
    return entries


def _chat_speakers(body: str) -> list[str]:
    speakers: list[str] = []
    for line in body.split("\n"):
        line = _nfkc(line)
        match = _CHAT_NAME_TIME_RE.match(line) or _CHAT_LINE_RE.match(line)
        if match:
            speakers.append(match.group(1).strip())
    return speakers


# ---------------------------------------------------------------------------
# People: collect every structured name, then resolve them to identities
# ---------------------------------------------------------------------------


@dataclass
class _Person:
    key: str
    surname: str
    given: str = ""
    roles: Counter = field(default_factory=Counter)
    orgs: Counter = field(default_factory=Counter)
    depts: Counter = field(default_factory=Counter)
    titles: Counter = field(default_factory=Counter)
    emails: Counter = field(default_factory=Counter)
    surfaces: set[str] = field(default_factory=set)

    def absorb(self, ref: _Ref) -> None:
        for counter, value in (
            (self.roles, ref.role),
            (self.orgs, ref.org),
            (self.depts, ref.dept),
            (self.titles, ref.title),
            (self.emails, ref.email),
        ):
            if value:
                counter[value] += 1
        if ref.surface:
            self.surfaces.add(ref.surface)

    @staticmethod
    def _top(counter: Counter) -> str | None:
        return min(counter, key=lambda value: (-counter[value], value)) if counter else None

    @property
    def title(self) -> str | None:
        return self._top(self.titles)

    @property
    def name(self) -> str:
        if self.given:
            return f"{self.surname} {self.given}"
        return f"{self.surname} {self.title}" if self.title else self.surname

    @property
    def node_id(self) -> str:
        return f"person:{self.key}"

    def props(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self._top(self.roles),
            "org": self._top(self.orgs),
            "dept": self._top(self.depts),
            "title": self.title,
            "email": self._top(self.emails),
            "surname": self.surname,
            "given": self.given or None,
            "aliases": sorted(self.surfaces - {self.name}),
        }


@dataclass(frozen=True)
class _Decl:
    doc_id: str
    relation: str  # authored | from | to | cc | attended | posted
    ref: _Ref
    trusted: bool  # the field can only hold a person (front-matter author, attendee list)


def _evidence_conflicts(orgs: set[str], domains: set[str], other_orgs: set[str], other_domains: set[str]) -> bool:
    return bool(orgs and other_orgs and not orgs & other_orgs) or bool(
        domains and other_domains and not domains & other_domains
    )


class _People:
    """Every person the corpus declares, plus name resolution against them."""

    def __init__(self, docs: Sequence[Document]):
        docs = sorted(docs, key=lambda doc: doc.id)
        self._known_roles = frozenset(_nfkc(doc.author_role).strip() for doc in docs)
        decls = [decl for doc in docs for decl in self._declarations(doc)]

        self.persons: dict[str, _Person] = {}
        self._by_surname: dict[str, list[str]] = defaultdict(list)  # full-name persons per surname
        self._concat: dict[str, str | None] = {}  # "佐藤健" -> key of "佐藤 健"
        self._heads: dict[str, str | None] = {}  # bare surname / unsplit name -> key, None = ambiguous
        assigned: list[str | None] = [None] * len(decls)

        # 1. Everyone written with a family and a given name is an identity.
        for index, decl in enumerate(decls):
            ref = decl.ref
            if not ref.given:
                continue
            key = f"{ref.surname}_{ref.given}"
            if key not in self.persons:
                self.persons[key] = _Person(key=key, surname=ref.surname, given=ref.given)
                self._by_surname[ref.surname].append(key)
                concat = ref.surname + ref.given
                self._concat[concat] = None if concat in self._concat else key
            self.persons[key].absorb(ref)
            assigned[index] = key
        email_owner = self._email_owners()

        # 2. Single-token names: an e-mail or exact unsplit match first, else the surname.
        decls = [replace(decl, ref=self._settle_reading(decl.ref)) for decl in decls]
        pending: dict[str, list[int]] = defaultdict(list)
        for index, decl in enumerate(decls):
            ref = decl.ref
            if ref.given:
                continue
            if email_owner.get(ref.email):
                assigned[index] = email_owner[ref.email]
            elif self._concat.get(ref.surname):
                assigned[index] = self._concat[ref.surname]
            else:
                pending[ref.surname].append(index)

        for surname in sorted(pending):
            indexes = pending[surname]
            refs = [decls[i].ref for i in indexes]
            orgs = {ref.org for ref in refs if ref.org}
            domains = {ref.domain for ref in refs if ref.domain}
            candidates = self._by_surname.get(surname, [])
            if len(candidates) == 1:
                person = self.persons[candidates[0]]
                their_domains = {email.rpartition("@")[2] for email in person.emails}
                if any(
                    _evidence_conflicts({r.org} - {""}, {r.domain} - {""}, set(person.orgs), their_domains)
                    for r in refs
                ):
                    self._heads[surname] = None  # same surname, evidently someone else: ambiguous
                    continue
                for i in indexes:
                    assigned[i] = person.key
            elif not candidates:
                titles = {ref.title for ref in refs if ref.title}
                creatable = any(decls[i].ref.signal or decls[i].trusted for i in indexes)
                if not creatable or len(orgs) > 1 or len(domains) > 1 or len(titles) > 1:
                    self._heads[surname] = None
                    continue
                self.persons[surname] = _Person(key=surname, surname=surname)
                self._heads[surname] = surname
                for i in indexes:
                    assigned[i] = surname
            # two or more full-name candidates: a bare surname resolves to nobody

        for surname, keys in self._by_surname.items():
            self._heads.setdefault(surname, keys[0] if len(keys) == 1 else None)
        for index, decl in enumerate(decls):
            if assigned[index] and not decl.ref.given:
                self.persons[assigned[index]].absorb(decl.ref)

        self.relations: list[tuple[str, str, str]] = sorted(
            {(assigned[i], decl.doc_id, decl.relation) for i, decl in enumerate(decls) if assigned[i]}
        )

        scan_heads = sorted(set(self._heads) | set(self._by_surname), key=len, reverse=True)
        self._scan_re = re.compile("|".join(map(re.escape, scan_heads))) if scan_heads else None

        # Aliases: spellings seen in running text, plus the bare surname when it is unambiguous.
        for doc in docs:
            for key, surfaces in self.mentions(doc.body).items():
                self.persons[key].surfaces |= surfaces
        for head, key in self._heads.items():
            if key:
                self.persons[key].surfaces.add(head)

    def _email_owners(self) -> dict[str, str]:
        owners: dict[str, set[str]] = defaultdict(set)
        for person in self.persons.values():
            for email in person.emails:
                owners[email].add(person.key)
        return {email: next(iter(keys)) for email, keys in owners.items() if len(keys) == 1}

    def _declarations(self, doc: Document) -> Iterator[_Decl]:
        def parse(raw: object) -> _Ref | None:
            return _parse_person(raw, self._known_roles)

        author = parse(doc.author)
        if author:
            role = _role_of(_nfkc(doc.author_role).strip(), self._known_roles)
            org = author.org or (OUR_ORG if normalize_role(role) else "")
            author = replace(author, role=author.role or role, org=org)
            yield _Decl(doc.id, "authored", author, trusted=True)

        headers = _email_headers(doc.body)
        for kind in ("to", "cc"):
            headers.setdefault(kind, []).extend(_as_name_list(doc.extra.get(kind)))
        for kind in ("from", "to", "cc"):
            for raw in headers.get(kind, []):
                ref = parse(raw)
                if ref:
                    yield _Decl(doc.id, kind, ref, trusted=False)

        attendees = _attendee_entries(doc.body)
        for key in ("attendees", "participants"):
            attendees.extend((raw, "") for raw in _as_name_list(doc.extra.get(key)))
        for raw, group_org in attendees:
            ref = parse(raw)
            if ref:
                if group_org and not ref.org:
                    ref = replace(ref, org=group_org)
                yield _Decl(doc.id, "attended", ref, trusted=True)

        if doc.source == "chat":
            for raw in _chat_speakers(doc.body):
                ref = parse(raw)
                if ref:
                    yield _Decl(doc.id, "posted", ref, trusted=False)

    def _settle_reading(self, ref: _Ref) -> _Ref:
        """Pick 田中 + 本部長 over 田中本 + 部長 only when 田中 is a known family name and 田中本 is not."""
        if ref.alt_surname and ref.surname not in self._by_surname and ref.alt_surname in self._by_surname:
            return replace(ref, surname=ref.alt_surname, title=_AMBIGUOUS_TITLE, alt_surname="")
        return ref

    # -- resolution ---------------------------------------------------------

    def resolve(self, raw: object) -> str | None:
        """Key of the known person a written name refers to, or ``None``."""
        ref = _parse_person(raw, self._known_roles)
        if ref is None:
            return None
        if ref.given:
            key = f"{ref.surname}_{ref.given}"
            return key if key in self.persons else None
        ref = self._settle_reading(ref)
        return self._concat.get(ref.surname) or self._heads.get(ref.surname)

    def mentions(self, text: str) -> dict[str, set[str]]:
        """Known people named in running text: ``{person key: spellings found}``."""
        found: dict[str, set[str]] = defaultdict(set)
        if self._scan_re is None:
            return found
        text = _nfkc(text)
        for match in self._scan_re.finditer(text):
            head, start, end = match.group(0), match.start(), match.end()
            if start and _WORD_CHAR_RE.match(text[start - 1]):
                # glued to a preceding word ("小" + "林"), unless that word is 弊社 / 当社 / 担当
                if len(head) < 2 or not text[:start].endswith(_OK_PREFIXES):
                    continue
            rest = text[end:]

            full = self._match_full_name(head, rest)
            if full:
                key, length = full
                found[key].add(_squash(text[start : end + length]))
                continue
            key = self._heads.get(head)
            if not key:
                continue
            suffix = _SUFFIX_RE.match(rest)
            if suffix:
                found[key].add(_squash(head + suffix.group(0)))
            elif len(head) >= 2 and _BARE_OK_RE.match(rest):
                found[key].add(head)
        return found

    def _match_full_name(self, surname: str, rest: str) -> tuple[str, int] | None:
        """Match "<surname>[space]<given>" for a known person; returns (key, chars consumed)."""
        candidates = sorted(self._by_surname.get(surname, []), key=lambda key: -len(self.persons[key].given))
        for key in candidates:
            match = re.match(r"[ ]?" + re.escape(self.persons[key].given), rest)
            if not match:
                continue
            after = rest[match.end() :]
            if _WORD_CHAR_RE.match(after) and not _SUFFIX_RE.match(after):
                continue  # the given name runs on ("健" + "太"): somebody else
            suffix = _SUFFIX_RE.match(after)
            return key, match.end() + (suffix.end() if suffix else 0)
        return None


# ---------------------------------------------------------------------------
# Decisions and action items (minutes)
# ---------------------------------------------------------------------------


def _sections(body: str) -> Iterator[tuple[str, int, int]]:
    """(normalised heading text, content start, content end) for every section heading.

    The document title (a leading H1) and long headings are not section names.
    """
    heads: list[tuple[int, str, int, int]] = []  # level, text, line start, content start
    offset = 0
    for line in body.split("\n"):
        md = _MD_HEADING_RE.match(line)
        alt = None if md else _ALT_HEADING_RE.match(line)
        if md:
            heads.append((len(md.group(1)), md.group(2), offset, offset + len(line) + 1))
        elif alt:
            heads.append((7, next(g for g in alt.groups() if g), offset, offset + len(line) + 1))
        offset += len(line) + 1
    for index, (level, text, _, content_start) in enumerate(heads):
        name = _HEADING_NUMBER_RE.sub("", _nfkc(text)).strip().lower()
        if (index == 0 and level == 1) or len(name) > _MAX_SECTION_HEADING_CHARS:
            continue
        end = next((start for lvl, _, start, _ in heads[index + 1 :] if lvl <= level), len(body))
        yield name, min(content_start, len(body)), end


def _table_cells(line: str) -> list[str] | None:
    line = line.strip()
    if not line.startswith("|"):
        return None
    return [cell.strip() for cell in line.strip("|").split("|")]


def _column(header: list[str], names: tuple[str, ...]) -> int | None:
    for index, cell in enumerate(header):
        if any(name in cell.lower() for name in names):
            return index
    return None


def _due_date(due: str, doc_date: str) -> str | None:
    """ISO date for a written due date, or ``None`` when it is not a plain date.

    A date written without a year ("11/17") is the occurrence closest to the
    meeting date, so "1/15" in November minutes is next January and an overdue
    "11/5" carried over into 11/10 minutes stays in the same month.
    """
    match = _DUE_PARTS_RE.match(due.strip())
    if not match:
        return None
    year, month, day = match.group(1), int(match.group(2)), int(match.group(3))
    try:
        if year:
            return _dt.date(int(year), month, day).isoformat()
        meeting = _dt.date.fromisoformat(doc_date)
    except ValueError:
        return None
    candidates = []
    for candidate_year in (meeting.year - 1, meeting.year, meeting.year + 1):
        try:
            candidates.append(_dt.date(candidate_year, month, day))
        except ValueError:  # 2/29 outside a leap year
            continue
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: abs((candidate - meeting).days)).isoformat()


def _section_items(body: str, start: int, end: int) -> Iterator[tuple[int, str, dict[str, str] | None]]:
    """(offset, text, table row by column role or None) for each bullet / table row in a section."""
    offset = start
    header: list[str] | None = None
    for line in body[start:end].split("\n"):
        line_start, norm = offset, _nfkc(line)
        offset += len(line) + 1
        cells = _table_cells(norm)
        if cells is not None:
            if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell) and any(cells):
                continue  # separator row
            if header is None:
                header = cells
                continue
            row: dict[str, str] = {}
            for role, names in (("assignee", _ASSIGNEE_COLUMNS), ("task", _TASK_COLUMNS), ("due", _DUE_COLUMNS)):
                index = _column(header, names)
                if index is not None and index < len(cells) and cells[index]:
                    row[role] = cells[index]
            if any(cells):
                yield line_start, " | ".join(cell for cell in cells if cell), row
            continue
        header = None
        bullet = _BULLET_RE.match(norm)
        if bullet:
            text = _CHECKBOX_RE.sub("", bullet.group(1)).strip()
            if text:
                yield line_start, text, None


def _minutes_items(doc: Document, people: _People) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decisions and action items found under the known headings; empty when there are none."""
    decisions: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    seen_offsets: set[int] = set()
    for heading, start, end in _sections(doc.body):
        is_decision = any(name in heading for name in _DECISION_HEADINGS)
        is_action = not is_decision and any(name in heading for name in _ACTION_HEADINGS)
        if not (is_decision or is_action):
            continue
        for offset, text, row in _section_items(doc.body, start, end):
            if offset in seen_offsets:  # a nested heading already yielded this line
                continue
            seen_offsets.add(offset)
            if is_decision:
                decisions.append({"text": text, "offset": offset})
                continue
            task, assignee, due = text, "", ""
            if row is not None:
                task, assignee, due = row.get("task") or text, row.get("assignee", ""), row.get("due", "")
            else:
                owner, sep, remainder = text.partition(":")
                owners = _split_names(owner)
                if sep and remainder.strip() and owners and all(people.resolve(n) for n in owners):
                    assignee, task = owner.strip(), remainder.strip()  # "佐藤: 再見積もりを提出"
                else:
                    inline = _ASSIGNEE_INLINE_RE.search(text)
                    assignee = inline.group(1).strip() if inline else ""
                due_match = _DUE_INLINE_RE.search(text)
                due = (due_match.group(1) or due_match.group(2)) if due_match else ""
            assignee_keys = [key for key in map(people.resolve, _split_names(assignee)) if key]
            actions.append(
                {
                    "text": text,
                    "task": task,
                    "assignee": assignee or None,
                    "due": due or None,
                    "due_date": _due_date(due, doc.date) if due else None,
                    "offset": offset,
                    "assignee_keys": sorted(set(assignee_keys)),
                }
            )
    return decisions, actions


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_NODE_ORDER = ("Document", "Chunk", "Person", "Project", "Decision", "ActionItem")


def _repeated(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def _project_key(name: str) -> str:
    return "".join(_nfkc(name).split())


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _doc_props(doc: Document) -> dict[str, Any]:
    core = {
        "id": doc.id,
        "title": doc.title,
        "date": doc.date,
        "source": doc.source,
        "doc_type": doc.doc_type,
        "access": doc.access,
        "project": doc.project,
        "author": doc.author,
        "author_role": doc.author_role,
        "path": doc.path,
    }
    extra = {str(key): _json_safe(value) for key, value in doc.extra.items() if str(key) not in core}
    return {**extra, **core}


def _references(docs: Sequence[Document]) -> Iterator[tuple[str, str, str]]:
    """(citing doc id, cited doc id, where) for every other document id found in a doc."""
    ids = sorted((doc.id for doc in docs), key=len, reverse=True)
    if not ids:
        return
    id_re = re.compile(r"(?<![A-Za-z0-9_\-])(?:" + "|".join(map(re.escape, ids)) + r")(?![A-Za-z0-9_\-])")
    for doc in docs:
        in_body = set(id_re.findall(doc.body))
        in_front_matter = set(id_re.findall(str(_json_safe(doc.extra))))
        for cited in sorted((in_body | in_front_matter) - {doc.id}):
            yield doc.id, cited, "body" if cited in in_body else "front_matter"


def build_graph(docs: Sequence[Document], chunks: Sequence[Chunk]) -> tuple[list[Node], list[Edge]]:
    """Nodes and edges for the knowledge graph. Deterministic, no duplicates.

    Raises ``ValueError`` for duplicate ids or a chunk whose document is not in
    ``docs`` (its access level would be unknown, so it must not be loaded).
    """
    docs = sorted(docs, key=lambda doc: doc.id)
    chunks = sorted(chunks, key=lambda chunk: (chunk.doc_id, chunk.seq, chunk.chunk_id))
    by_id = {doc.id: doc for doc in docs}
    if len(by_id) != len(docs):
        raise ValueError("duplicate document ids: " + ", ".join(_repeated(doc.id for doc in docs)))
    if _repeated(chunk.chunk_id for chunk in chunks):
        raise ValueError("duplicate chunk ids: " + ", ".join(_repeated(chunk.chunk_id for chunk in chunks)))
    orphans = sorted({chunk.doc_id for chunk in chunks if chunk.doc_id not in by_id})
    if orphans:
        raise ValueError("chunks refer to documents that were not given: " + ", ".join(orphans))

    people = _People(docs)
    nodes: dict[str, Node] = {}
    edges: dict[tuple[str, str, str], Edge] = {}

    def add_node(node_id: str, label: str, props: dict[str, Any]) -> None:
        nodes.setdefault(node_id, Node(id=node_id, label=label, props=props))

    def add_edge(src: str, dst: str, edge_type: str, **props: Any) -> None:
        edges.setdefault((edge_type, src, dst), Edge(src=src, dst=dst, type=edge_type, props=props))

    project_names: dict[str, Counter] = defaultdict(Counter)
    for doc in docs:
        project_names[_project_key(doc.project)][_squash(doc.project)] += 1
    for key, names in project_names.items():
        add_node(f"project:{key}", "Project", {"name": min(names, key=lambda name: (-names[name], name))})

    for doc in docs:
        add_node(f"doc:{doc.id}", "Document", _doc_props(doc))
        add_edge(f"doc:{doc.id}", f"project:{_project_key(doc.project)}", "PART_OF")

    for person in people.persons.values():
        add_node(person.node_id, "Person", person.props())
    relation_edges = {"authored": "AUTHORED", "attended": "ATTENDED", "posted": "POSTED_IN"}
    for key, doc_id, relation in people.relations:  # sorted, so "cc" precedes "to"
        person_id, doc_node = f"person:{key}", f"doc:{doc_id}"
        if relation in relation_edges:
            add_edge(person_id, doc_node, relation_edges[relation])
        elif relation == "to":
            edges[("SENT_TO", doc_node, person_id)] = Edge(doc_node, person_id, "SENT_TO", {"kind": "to"})
        elif relation == "cc":
            add_edge(doc_node, person_id, "SENT_TO", kind="cc")

    chunks_by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        doc = by_id[chunk.doc_id]
        chunks_by_doc[doc.id].append(chunk)
        chunk_node = f"chunk:{chunk.chunk_id}"
        add_node(
            chunk_node,
            "Chunk",
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "seq": chunk.seq,
                "section": chunk.section,
                "text": chunk.text,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "date": doc.date,
                "source": doc.source,
                "doc_type": doc.doc_type,
                "project": doc.project,
                "access": doc.access,
                "title": doc.title,
                "author": doc.author,
                "author_role": doc.author_role,
            },
        )
        add_edge(f"doc:{doc.id}", chunk_node, "HAS_CHUNK")
        for key in people.mentions(chunk.text):
            add_edge(chunk_node, f"person:{key}", "MENTIONS")
    for doc_chunks in chunks_by_doc.values():
        for previous, following in zip(doc_chunks, doc_chunks[1:]):
            add_edge(f"chunk:{previous.chunk_id}", f"chunk:{following.chunk_id}", "NEXT")

    for citing, cited, where in _references(docs):
        add_edge(f"doc:{citing}", f"doc:{cited}", "REFERENCES", via=where)

    for doc in docs:
        if "minutes" not in (doc.source, doc.doc_type):
            continue
        decisions, actions = _minutes_items(doc, people)
        shared = {"doc_id": doc.id, "date": doc.date, "project": doc.project, "access": doc.access}

        def link_to_chunk(node_id: str, offset: int, doc_chunks: list[Chunk] = chunks_by_doc.get(doc.id, [])) -> None:
            for chunk in doc_chunks:
                if chunk.char_start <= offset < chunk.char_end:
                    add_edge(node_id, f"chunk:{chunk.chunk_id}", "IN_CHUNK")
                    return

        for seq, item in enumerate(decisions):
            node_id = f"decision:{doc.id}#{seq:02d}"
            add_node(node_id, "Decision", {"text": item["text"], "seq": seq, **shared})
            add_edge(f"doc:{doc.id}", node_id, "DECIDED")
            link_to_chunk(node_id, item["offset"])
        for seq, item in enumerate(actions):
            node_id = f"action:{doc.id}#{seq:02d}"
            props = {k: item[k] for k in ("task", "assignee", "due", "due_date", "text")}
            add_node(node_id, "ActionItem", {**props, "seq": seq, **shared})
            add_edge(f"doc:{doc.id}", node_id, "HAS_ACTION")
            for key in item["assignee_keys"]:
                add_edge(node_id, f"person:{key}", "ASSIGNED_TO")
            link_to_chunk(node_id, item["offset"])

    node_list = sorted(nodes.values(), key=lambda node: (_NODE_ORDER.index(node.label), node.id))
    edge_list = [edges[key] for key in sorted(edges)]
    return node_list, edge_list


_DIRECTORY_RELATIONS = ("authored", "attended", "to", "cc", "posted")


def build_people_directory(docs: Sequence[Document]) -> list[dict]:
    """One entry per person for the "who to ask" feature, built from ALL documents.

    ``topics`` has one entry per (document, relation) and every entry carries the
    ``access`` level of the document it came from. ``doc_ids`` and ``topics`` are
    unfiltered: pass the result through ``directory_for_role`` before showing it
    to a user or an LLM.
    """
    people = _People(docs)
    by_id = {doc.id: doc for doc in docs}
    topics: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, doc_id, relation in people.relations:
        if relation not in _DIRECTORY_RELATIONS:
            continue
        doc = by_id[doc_id]
        topics[key].append(
            {
                "doc_id": doc.id,
                "relation": relation,
                "project": doc.project,
                "title": doc.title,
                "doc_type": doc.doc_type,
                "date": doc.date,
                "access": doc.access,
            }
        )
    directory = []
    for key in sorted(people.persons):
        person = people.persons[key]
        entry = {"person_id": person.node_id, **person.props()}
        entry["topics"] = sorted(topics[key], key=lambda t: (t["date"], t["doc_id"], t["relation"]))
        entry["doc_ids"] = sorted({topic["doc_id"] for topic in entry["topics"]})
        directory.append(entry)
    return directory


def directory_for_role(directory: Iterable[dict], role: str) -> list[dict]:
    """The directory as one role may see it: unreadable documents are removed from
    every person's ``topics`` and ``doc_ids``. People themselves are kept, so a
    manager can still be suggested for a question the role cannot read about.
    """
    visible = []
    for entry in directory:
        topics = [topic for topic in entry["topics"] if can_read(topic["access"], role)]
        visible.append({**entry, "topics": topics, "doc_ids": sorted({topic["doc_id"] for topic in topics})})
    return visible
