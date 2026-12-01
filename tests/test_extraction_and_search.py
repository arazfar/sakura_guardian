from __future__ import annotations

import pytest

from sakura_guardian.extraction import ExtractionError, extract_graph


def test_non_utf8_and_non_flat_briefs_are_rejected():
    with pytest.raises(ExtractionError):
        extract_graph([("bad.json", b"\xff")])
    with pytest.raises(ExtractionError):
        extract_graph([("bad.json", b'{"project": {"id": "p", "name": "P"}}')])
    with pytest.raises(ExtractionError):
        extract_graph(
            [
                (
                    "bad.json",
                    b'{"project":{"id":"p","name":"P"},'
                    b'"owner":{"id":"u","name":"U"},"extra":true}',
                )
            ]
        )
    with pytest.raises(ExtractionError):
        extract_graph(
            [
                (
                    "duplicate.json",
                    b'{"project":{"id":"p","id":"other","name":"P"},'
                    b'"owner":{"id":"u","name":"U"}}',
                )
            ]
        )


def test_search_is_stably_ordered_capped_and_treats_wildcards_literally(harness):
    source = harness.client("acme").source_dir
    for old_file in source.iterdir():
        old_file.unlink()
    from sakura_guardian.demo import _brief
    from sakura_guardian.importer import rebuild_client

    for index in range(30):
        (source / f"{index:02}.json").write_bytes(
            _brief(f"page-{index:02}", f"Paged {29 - index:02}", f"user-{index}", "Owner")
        )
    (source / "literal.json").write_bytes(
        _brief("literal", "100%_Literal", "literal-owner", "Owner")
    )
    rebuild_client(harness.client("acme"))

    body = harness.get("acme", "/search?q=Paged").json()["results"]
    assert len(body) == 25
    ordering = [(item["name"].lower(), item["type"], item["id"]) for item in body]
    assert ordering == sorted(ordering)
    assert harness.get("acme", "/search?q=%25%5F").json()["results"] == [
        {"id": "literal", "type": "Project", "name": "100%_Literal"}
    ]
