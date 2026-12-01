"""GET /me: a token names its own client and nothing in the request can change that."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize("client", ["acme", "harbor"])
def test_each_token_maps_to_its_own_client(harness, client):
    response = harness.get(client, "/me")
    assert response.status_code == 200
    # `answer` is False: no ai& settings in a test, so the page keeps showing passages.
    assert response.json() == {"client": client, "answer": False}
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer not-a-real-token"},
        {"Authorization": "Bearer "},
        {"Authorization": "acme"},
    ],
)
def test_a_missing_or_wrong_token_is_refused(harness, headers):
    response = harness.http.get("/me", headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert "client" not in response.json()


def test_a_client_hint_in_the_query_changes_nothing(harness):
    assert harness.get("acme", "/me?client=harbor").json() == {"client": "acme", "answer": False}
    assert harness.get("harbor", "/me?client=acme").json() == {"client": "harbor", "answer": False}
    assert harness.http.get("/me?client=acme").status_code == 401
