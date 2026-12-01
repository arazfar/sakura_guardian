from __future__ import annotations

import json

from sakura_guardian.demo import _brief
from sakura_guardian.importer import rebuild_client


def test_same_atlas_requests_return_only_the_authenticated_client(harness):
    acme_search = harness.get("acme", "/search?q=Atlas")
    harbor_search = harness.get("harbor", "/search?q=Atlas")

    expected_search = {
        "results": [{"id": "p-17", "type": "Project", "name": "Atlas"}]
    }
    assert acme_search.status_code == harbor_search.status_code == 200
    assert acme_search.json() == harbor_search.json() == expected_search

    acme = harness.get("acme", "/nodes/p-17/neighbors")
    harbor = harness.get("harbor", "/nodes/p-17/neighbors")
    assert acme.status_code == harbor.status_code == 200
    assert acme.json() == {
        "node": {"id": "p-17", "type": "Project", "name": "Atlas"},
        "neighbors": [
            {
                "direction": "outgoing",
                "relationship": "OWNED_BY",
                "node": {"id": "u-1", "type": "Person", "name": "Mira Chen"},
                "sources": ["atlas.json"],
            }
        ],
    }
    assert harbor.json() == {
        "node": {"id": "p-17", "type": "Project", "name": "Atlas"},
        "neighbors": [
            {
                "direction": "outgoing",
                "relationship": "OWNED_BY",
                "node": {"id": "u-1", "type": "Person", "name": "Noah Reed"},
                "sources": ["atlas.json"],
            }
        ],
    }
    assert "Noah" not in acme.text and "Mira" not in harbor.text
    assert "harbor" not in acme.text.lower()
    assert "acme" not in harbor.text.lower()


def test_shared_acme_owner_connects_two_documents(harness):
    response = harness.get("acme", "/nodes/u-1/neighbors")
    assert response.status_code == 200
    body = response.json()
    assert body["node"] == {"id": "u-1", "type": "Person", "name": "Mira Chen"}
    assert [
        (edge["node"]["id"], edge["sources"])
        for edge in body["neighbors"]
    ] == [
        ("p-17", ["atlas.json"]),
        ("p-88", ["acme-beacon.json"]),
    ]
    assert all(edge["direction"] == "incoming" for edge in body["neighbors"])
    assert all(edge["relationship"] == "OWNED_BY" for edge in body["neighbors"])

    harbor = harness.get("harbor", "/nodes/u-1/neighbors").json()
    assert harbor["node"]["name"] == "Noah Reed"
    assert len(harbor["neighbors"]) == 1
    assert "Mira" not in json.dumps(harbor)
    assert "Acme Beacon" not in json.dumps(harbor)


def test_unique_records_and_missing_ids_never_cross_graphs(harness):
    assert harness.get("acme", "/search?q=Acme%20Beacon").json() == {
        "results": [{"id": "p-88", "type": "Project", "name": "Acme Beacon"}]
    }
    assert harness.get("harbor", "/search?q=Acme%20Beacon").json() == {"results": []}
    assert harness.get("harbor", "/search?q=Harbor%20Only").json() == {
        "results": [{"id": "p-70", "type": "Project", "name": "Harbor Only"}]
    }
    assert harness.get("acme", "/search?q=Harbor%20Only").json() == {"results": []}
    assert harness.get("acme", "/search?q=Noah").json() == {"results": []}
    assert harness.get("harbor", "/search?q=Mira").json() == {"results": []}

    other_client_id = harness.get("acme", "/nodes/p-70/neighbors")
    actually_missing = harness.get("acme", "/nodes/not-present/neighbors")
    assert other_client_id.status_code == actually_missing.status_code == 404
    assert other_client_id.json() == actually_missing.json() == {"detail": "Node not found"}
    assert "Harbor" not in other_client_id.text
    assert harness.get("harbor", "/nodes/p-88/neighbors").status_code == 404


def test_missing_invalid_and_malformed_credentials_are_401(harness):
    for headers in (
        {},
        {"Authorization": "Bearer invalid-token"},
        {"Authorization": "Basic anything"},
        {"Authorization": "Bearer"},
    ):
        for url in ("/search?q=Atlas", "/nodes/p-17/neighbors"):
            response = harness.http.get(url, headers=headers)
            assert response.status_code == 401
            assert response.json() == {"detail": "Invalid or missing credentials"}
            assert "Mira" not in response.text and "Noah" not in response.text


def test_caller_client_paths_and_headers_cannot_change_scope(harness):
    hints = {
        "q": "Atlas",
        "client": "harbor",
        "client_id": "harbor",
        "folder": "/tmp/harbor",
        "database": "/tmp/harbor.sqlite3",
    }
    acme = harness.get(
        "acme",
        "/search",
        params=hints,
        headers={"X-Client": "harbor", "X-Client-Folder": "/tmp/harbor"},
    )
    assert acme.json()["results"] == [
        {"id": "p-17", "type": "Project", "name": "Atlas"}
    ]

    acme_neighbors = harness.get(
        "acme",
        "/nodes/p-17/neighbors?client=harbor&database=/tmp/harbor.sqlite3",
        headers={"X-Client": "harbor"},
    )
    harbor_neighbors = harness.get(
        "harbor",
        "/nodes/p-17/neighbors?client=acme&database=/tmp/acme.sqlite3",
        headers={"X-Client": "acme"},
    )
    assert acme_neighbors.json()["neighbors"][0]["node"]["name"] == "Mira Chen"
    assert harbor_neighbors.json()["neighbors"][0]["node"]["name"] == "Noah Reed"


def test_importer_never_scans_the_common_source_parent(harness):
    common_file = harness.settings.data_dir / "sources" / "common.json"
    common_file.write_bytes(_brief("outside", "Common Secret", "out", "Out Sider"))
    rebuild_client(harness.client("acme"))
    response = harness.get("acme", "/search?q=Common")
    assert response.json() == {"results": []}


def test_api_does_not_create_a_missing_database(harness):
    database = harness.client("acme").database_path
    database.unlink()
    response = harness.get("acme", "/search?q=Atlas")
    assert response.status_code == 503
    assert response.json() == {"detail": "Graph unavailable"}
    assert not database.exists()
