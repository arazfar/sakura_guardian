"""The knowledge search test page: static files that hold no data and run no foreign code."""

from __future__ import annotations

import pytest

PAGE_FILES = ("", "ui.js", "ui.css")  # "" is the page itself
POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


def _get(harness, name: str = ""):
    return harness.http.get(f"/knowledge/ui/{name}")


def test_the_page_and_its_files_are_served_without_credentials(harness):
    page = _get(harness)
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert '<script src="ui.js" defer></script>' in page.text
    assert '<link rel="stylesheet" href="ui.css">' in page.text
    assert _get(harness, "ui.js").status_code == 200
    assert _get(harness, "ui.css").status_code == 200
    assert harness.http.get("/knowledge/ui").status_code == 200  # no trailing slash: redirected to the page


def test_the_page_holds_no_token_and_no_client_data(harness):
    served = "".join(_get(harness, name).text for name in PAGE_FILES)
    for secret in (*harness.tokens.values(), "Mira Chen", "Noah Reed", "Harbor Only"):
        assert secret not in served


@pytest.mark.parametrize("name", PAGE_FILES)
def test_every_file_is_served_with_headers_that_keep_the_page_inert(harness, name):
    headers = _get(harness, name).headers
    assert headers["content-security-policy"] == POLICY
    assert headers["cache-control"] == "no-store"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"


def test_the_page_has_nothing_inline_for_the_policy_to_block(harness):
    page = _get(harness).text
    for inline in ("<style", "style=", "onclick=", "onsubmit=", "javascript:"):
        assert inline not in page


def test_document_text_is_never_written_into_the_page_as_html(harness):
    # Chunk text comes from client documents: it must only ever be set as text.
    script = _get(harness, "ui.js").text
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "Function("):
        assert sink not in script


def test_the_token_goes_out_only_as_a_header_and_is_never_stored(harness):
    script = _get(harness, "ui.js").text
    assert 'Authorization: "Bearer " + token' in script
    for store in ("localStorage", "sessionStorage", "document.cookie", "indexedDB"):
        assert store not in script
    assert "token" not in script.split("new URLSearchParams(")[1].split(")")[0]  # not in the query string


def test_stale_requests_cannot_replace_newer_role_or_token_results(harness):
    script = _get(harness, "ui.js").text
    assert "new AbortController()" in script
    assert "signal: controller.signal" in script
    assert script.count("sequence !== requestSequence") >= 3
    assert 'tokenInput.addEventListener("input"' in script
    assert 'questionInput.addEventListener("input", invalidatePendingRequest)' in script


def test_only_the_page_files_are_served_and_the_api_is_not_shadowed(harness):
    assert _get(harness, "nope.js").status_code == 404
    assert _get(harness, "%2e%2e/api.py").status_code == 404
    assert _get(harness, "../knowledge.py").status_code == 404
    assert harness.http.get("/knowledge/search").status_code == 401
