"""Access policy: the single source of truth for "may this role read this level?".

Retrieval must apply this *before* ranking so restricted chunks never reach the
LLM (brief.md, "Retrieval" and "Permissions"). Every Chunk node carries its
document's ``access`` level, so the filter is ``can_read(chunk.access, role)``
or, for an index-side filter, ``chunk.access in readable_levels(role)``.

The policy fails closed: an unknown access level or an unknown role reads
nothing.
"""

from __future__ import annotations

import unicodedata

# Canonical role names, as shown in the UI role selector.
ROLES: tuple[str, ...] = ("営業", "技術", "管理職")

_ROLE_ALIASES: dict[str, str] = {
    "営業": "営業",
    "sales": "営業",
    "技術": "技術",
    "tech": "技術",
    "technical": "技術",
    "engineer": "技術",
    "engineering": "技術",
    "管理職": "管理職",
    "manager": "管理職",
    "management": "管理職",
}

# The whole policy: access level -> roles allowed to read it.
# To add a level, add one row. Anything not listed here is unreadable.
_POLICY: dict[str, frozenset[str]] = {
    "all": frozenset(ROLES),
    "manager": frozenset({"管理職"}),
}

ACCESS_LEVELS: tuple[str, ...] = tuple(_POLICY)


def _clean(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return unicodedata.normalize("NFKC", value).strip().lower()


def normalize_access(access: object) -> str:
    """Canonical spelling of an access level (NFKC, stripped, lower-case).

    Does not validate: an unknown level stays unknown, and is unreadable.
    """
    return _clean(access)


def normalize_role(role: object) -> str | None:
    """Canonical role name (one of ``ROLES``), or ``None`` if not recognised."""
    return _ROLE_ALIASES.get(_clean(role))


def readable_levels(role: str) -> frozenset[str]:
    """Access levels the role may read. Empty for an unknown role."""
    canonical = normalize_role(role)
    if canonical is None:
        return frozenset()
    return frozenset(level for level, roles in _POLICY.items() if canonical in roles)


def can_read(access: str, role: str) -> bool:
    """True only when the role is known and explicitly allowed for this level."""
    return normalize_access(access) in readable_levels(role)
