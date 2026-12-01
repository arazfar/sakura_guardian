from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from sakura_guardian.demo import _brief
from sakura_guardian.extraction import ExtractionError
from sakura_guardian.importer import rebuild_client
from sakura_guardian.source import SourceReadError


def _atlas(harness, client="acme"):
    return harness.get(client, "/nodes/p-17/neighbors").json()


def _database_hash(harness, client: str) -> str:
    return hashlib.sha256(harness.client(client).database_path.read_bytes()).hexdigest()


def test_identical_rebuilds_are_idempotent_and_merge_distinct_sources(harness):
    before = _atlas(harness)
    first = rebuild_client(harness.client("acme"))
    second = rebuild_client(harness.client("acme"))
    assert _atlas(harness) == before
    assert len(first.nodes) == len(second.nodes) == 3
    assert len(first.edges) == len(second.edges) == 2

    source = harness.client("acme").source_dir
    (source / "atlas-copy.json").write_bytes((source / "atlas.json").read_bytes())
    rebuild_client(harness.client("acme"))
    merged = _atlas(harness)
    assert merged["neighbors"][0]["sources"] == ["atlas-copy.json", "atlas.json"]
    assert harness.get("acme", "/search?q=Atlas").json()["results"] == [
        {"id": "p-17", "type": "Project", "name": "Atlas"}
    ]


def test_edits_and_deletions_take_effect_without_touching_harbor(harness):
    harbor_before = {
        "atlas": _atlas(harness, "harbor"),
        "unique": harness.get("harbor", "/search?q=Harbor%20Only").json(),
        "database_hash": _database_hash(harness, "harbor"),
    }
    source = harness.client("acme").source_dir
    brief = json.loads((source / "atlas.json").read_text(encoding="utf-8"))
    brief["project"]["name"] = "Atlas Revised"
    (source / "atlas.json").write_text(json.dumps(brief), encoding="utf-8")
    (source / "acme-beacon.json").unlink()
    rebuild_client(harness.client("acme"))

    assert _atlas(harness)["node"]["name"] == "Atlas Revised"
    assert harness.get("acme", "/search?q=Acme%20Beacon").json() == {"results": []}
    assert harness.get("acme", "/nodes/p-88/neighbors").status_code == 404
    owner = harness.get("acme", "/nodes/u-1/neighbors").json()
    assert len(owner["neighbors"]) == 1
    assert owner["neighbors"][0]["sources"] == ["atlas.json"]

    assert _atlas(harness, "harbor") == harbor_before["atlas"]
    assert harness.get("harbor", "/search?q=Harbor%20Only").json() == harbor_before["unique"]
    assert _database_hash(harness, "harbor") == harbor_before["database_hash"]


def test_empty_folder_successfully_clears_only_that_graph(harness):
    harbor_hash = _database_hash(harness, "harbor")
    source = harness.client("acme").source_dir
    for path in source.iterdir():
        path.unlink()
    rebuild_client(harness.client("acme"))
    assert harness.get("acme", "/search?q=Atlas").json() == {"results": []}
    assert harness.get("acme", "/nodes/p-17/neighbors").status_code == 404
    assert _atlas(harness, "harbor")["neighbors"][0]["node"]["name"] == "Noah Reed"
    assert _database_hash(harness, "harbor") == harbor_hash


def test_malformed_brief_preserves_last_good_graph(harness):
    before = _atlas(harness)
    (harness.client("acme").source_dir / "broken.json").write_bytes(b"{not-json")
    with pytest.raises(ExtractionError):
        rebuild_client(harness.client("acme"))
    assert _atlas(harness) == before
    assert harness.get("acme", "/search?q=not-json").json() == {"results": []}


def test_conflicting_name_preserves_last_good_graph(harness):
    before = _atlas(harness)
    conflict = _brief("p-17", "Different Atlas", "u-1", "Mira Chen")
    (harness.client("acme").source_dir / "conflict.json").write_bytes(conflict)
    with pytest.raises(ExtractionError, match="Conflicting names"):
        rebuild_client(harness.client("acme"))
    assert _atlas(harness) == before


def test_unreadable_folder_preserves_last_good_graph(harness):
    before = _atlas(harness)
    source = harness.client("acme").source_dir
    moved = source.with_name("acme-moved")
    source.rename(moved)
    try:
        with pytest.raises(SourceReadError):
            rebuild_client(harness.client("acme"))
        assert _atlas(harness) == before
    finally:
        moved.rename(source)


def test_symlinked_file_cannot_import_outside_data(harness, tmp_path):
    before = _atlas(harness)
    outside = tmp_path / "outside.json"
    outside.write_bytes(_brief("secret", "Outside Secret", "spy", "Outside Owner"))
    (harness.client("acme").source_dir / "leak.json").symlink_to(outside)
    with pytest.raises(SourceReadError, match="symlink"):
        rebuild_client(harness.client("acme"))
    assert _atlas(harness) == before
    assert harness.get("acme", "/search?q=Outside").json() == {"results": []}


def test_symlinked_source_folder_cannot_import_outside_data(harness, tmp_path):
    before = _atlas(harness)
    outside = tmp_path / "outside-folder"
    outside.mkdir()
    (outside / "secret.json").write_bytes(
        _brief("secret", "Folder Secret", "spy", "Outside Owner")
    )
    source = harness.client("acme").source_dir
    moved = source.with_name("acme-real")
    source.rename(moved)
    source.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(SourceReadError, match="symlink"):
            rebuild_client(harness.client("acme"))
        assert _atlas(harness) == before
        assert harness.get("acme", "/search?q=Folder%20Secret").json() == {"results": []}
    finally:
        source.unlink()
        moved.rename(source)


def test_sqlite_constraints_and_foreign_keys_are_active(harness):
    uri = harness.client("acme").database_path.as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute(
            "SELECT COUNT(DISTINCT id) FROM pragma_foreign_key_list('edges')"
        ).fetchone()[0] == 2
        assert connection.execute(
            "SELECT COUNT(DISTINCT id) FROM pragma_foreign_key_list('edge_sources')"
        ).fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("INSERT INTO nodes VALUES ('Project', 'x', 'No')")
    finally:
        connection.close()
