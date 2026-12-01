"""Who may read what. The whole policy is the small table below.

A document's front-matter says ``access: all`` or ``access: manager``. A search
is made as one of three roles. ``kb.store`` turns ``readable_levels(role)`` into
a SQL filter that runs before ranking, so a passage the role may not read is
never a candidate.

The policy fails closed: an unknown access level is readable by nobody, and an
unknown role reads nothing.
"""

from __future__ import annotations

import unicodedata

ROLES: tuple[str, ...] = ("営業", "技術", "管理職")  # sales, engineering, manager

# Access level -> roles allowed to read it. To add a level, add one row.
_POLICY: dict[str, frozenset[str]] = {
    "all": frozenset(ROLES),
    "manager": frozenset({"管理職"}),
}

ACCESS_LEVELS: tuple[str, ...] = tuple(_POLICY)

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


def readable_levels(role: object) -> frozenset[str]:
    """Access levels the role may read. Empty for an unknown role."""
    canonical = normalize_role(role)
    if canonical is None:
        return frozenset()
    return frozenset(level for level, roles in _POLICY.items() if canonical in roles)
