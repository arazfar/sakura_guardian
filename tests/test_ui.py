from __future__ import annotations


def test_ui_and_assets_are_available_without_graph_credentials(harness):
    index = harness.http.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")
    assert index.headers["cache-control"] == "no-cache"
    assert "default-src 'self'" in index.headers["content-security-policy"]
    assert index.headers["referrer-policy"] == "no-referrer"
    assert 'id="access-form"' in index.text
    assert 'id="search-form"' in index.text
    assert 'id="answer-form"' in index.text
    assert 'id="evidence-list"' in index.text
    assert "探す時間ゼロ" in index.text
    assert 'data-demo="false"' in index.text
    assert "Mock data" not in index.text
    assert "presenter-workspace" not in index.text
    assert 'src="/static/logo-mark.svg"' in index.text
    assert "https://" not in index.text

    script = harness.http.get("/static/app.js")
    styles = harness.http.get("/static/styles.css")
    logo = harness.http.get("/static/logo-mark.svg")
    assert script.status_code == styles.status_code == logo.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert "text/css" in styles.headers["content-type"]
    assert "image/svg+xml" in logo.headers["content-type"]
    assert "/auth/check" in script.text
    assert "/knowledge/answer" in script.text
    assert "AbortController" in script.text
    assert "sessionStorage" in script.text
    assert "localStorage" not in script.text
    assert 'aria-label="Sakura Guardian"' in logo.text
    assert harness.http.get("/static/not-present.js").status_code == 404
    assert harness.http.post(
        "/demo/session", json={"workspace": "acme"}
    ).status_code == 404
    assert harness.http.post("/demo/credentials", json={}).status_code == 404

    for token in harness.tokens.values():
        assert token not in index.text
        assert token not in script.text


def test_auth_check_validates_only_the_token_without_opening_a_graph(harness):
    # Authentication remains usable when graph builds are unavailable.
    for client in ("acme", "harbor"):
        harness.client(client).database_path.unlink()

    assert harness.http.get("/auth/check").status_code == 401
    assert harness.http.get(
        "/auth/check", headers={"Authorization": "Bearer invalid"}
    ).status_code == 401
    for client in ("acme", "harbor"):
        response = harness.get(
            client, "/auth/check", headers={"X-Client": "harbor"}
        )
        assert response.status_code == 204
        assert response.content == b""
        assert response.headers["cache-control"] == "no-store"
