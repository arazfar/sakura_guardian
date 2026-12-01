"""kb.access: the policy table, and that it fails closed."""

from pathlib import Path

import pytest

from kb.access import ACCESS_LEVELS, ROLES, normalize_access, normalize_role, readable_levels
from kb.metadata import load_corpus

CORPUS = Path(__file__).parent / "fixtures" / "corpus"


def test_the_policy():
    assert readable_levels("営業") == frozenset({"all"})
    assert readable_levels("技術") == frozenset({"all"})
    assert readable_levels("管理職") == frozenset({"all", "manager"})
    assert set(ROLES) == {"営業", "技術", "管理職"}
    assert set(ACCESS_LEVELS) == {"all", "manager"}


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("sales", "営業"), ("Sales", "営業"), ("tech", "技術"), ("engineer", "技術"), ("manager", "管理職"), (" Manager ", "管理職")],
)
def test_role_aliases(alias, canonical):
    assert normalize_role(alias) == canonical
    assert readable_levels(alias) == readable_levels(canonical)


@pytest.mark.parametrize("role", ["guest", "admin", "", "  ", "all", "役員", "社長", None, 1])
def test_an_unknown_role_reads_nothing(role):
    assert normalize_role(role) is None
    assert readable_levels(role) == frozenset()


@pytest.mark.parametrize("access", ["secret", "managers", "", "  ", "管理職", None, 1])
def test_an_unknown_access_level_is_readable_by_nobody(access):
    for role in ROLES:
        assert normalize_access(access) not in readable_levels(role)


def test_access_spelling_is_normalised():
    assert normalize_access("  Manager ") == "manager"
    assert normalize_access("ALL") == "all"


def test_the_restricted_fixture_memo_is_manager_only():
    memo = {doc.id: doc for doc in load_corpus(CORPUS)}["MEM-20261120-01"]
    assert memo.access == "manager"
    assert memo.access not in readable_levels("営業")
    assert memo.access not in readable_levels("技術")
    assert memo.access in readable_levels("管理職")


def test_every_fixture_access_level_is_in_the_policy():
    assert {doc.access for doc in load_corpus(CORPUS)} <= set(ACCESS_LEVELS)
