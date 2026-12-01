from pathlib import Path

import pytest

from kb.access import ACCESS_LEVELS, ROLES, can_read, normalize_access, normalize_role, readable_levels
from kb.metadata import load_corpus
from sakura_guardian.config import DEMO_CORPUS_ROOT

CORPUS = DEMO_CORPUS_ROOT / "acme"


@pytest.mark.parametrize(
    ("access", "role", "expected"),
    [
        ("all", "営業", True),
        ("all", "技術", True),
        ("all", "管理職", True),
        ("manager", "営業", False),
        ("manager", "技術", False),
        ("manager", "管理職", True),
    ],
)
def test_policy_matrix(access, role, expected):
    assert can_read(access, role) is expected


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("sales", "営業"), ("Sales", "営業"), ("tech", "技術"), ("engineer", "技術"), ("manager", "管理職"), (" Manager ", "管理職")],
)
def test_role_aliases(alias, canonical):
    assert normalize_role(alias) == canonical
    assert readable_levels(alias) == readable_levels(canonical)


def test_readable_levels():
    assert readable_levels("営業") == frozenset({"all"})
    assert readable_levels("技術") == frozenset({"all"})
    assert readable_levels("管理職") == frozenset({"all", "manager"})
    assert set(ROLES) == {"営業", "技術", "管理職"}


@pytest.mark.parametrize("access", ["secret", "managers", "", "  ", "管理職", None, 1])
def test_unknown_access_level_is_unreadable_for_everyone(access):
    for role in ROLES:
        assert can_read(access, role) is False


@pytest.mark.parametrize("role", ["guest", "admin", "", "  ", "all", "役員", None, 1])
def test_unknown_role_reads_nothing(role):
    assert readable_levels(role) == frozenset()
    for access in ACCESS_LEVELS:
        assert can_read(access, role) is False


def test_access_spelling_is_normalised_the_same_way_as_in_metadata():
    assert normalize_access("  Manager ") == "manager"
    assert can_read("  Manager ", "管理職") is True
    assert can_read("ALL", "営業") is True
    assert can_read("  Manager ", "営業") is False


def test_restricted_fixture_memo_is_manager_only():
    docs = {doc.id: doc for doc in load_corpus(CORPUS)}
    memo = docs["MEM-20261120-01"]
    assert memo.access == "manager"
    assert can_read(memo.access, "営業") is False
    assert can_read(memo.access, "技術") is False
    assert can_read(memo.access, "管理職") is True
    assert memo.access not in readable_levels("技術")


def test_every_fixture_access_level_is_in_the_policy():
    assert {doc.access for doc in load_corpus(CORPUS)} <= set(ACCESS_LEVELS)
