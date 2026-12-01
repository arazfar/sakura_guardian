"""The demo page at /knowledge/ui/: static files that hold no data and run no foreign code."""

from __future__ import annotations

import pytest

PAGE_FILES = ("", "ui.js", "ui.css")  # "" is the page itself
POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
DEMO_QUESTIONS = (
    "架空商事案件の納期は？",
    "顧客の電源要件は？",
    "前回の会議の決定事項と次のアクションは？",
    "保守契約の条件は誰に聞けばいい？",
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


def test_the_page_offers_a_token_the_demo_questions_and_a_graph_lookup_and_no_role(harness):
    page = _get(harness).text
    for control in ('id="token"', 'id="q"', 'id="node-q"', "送信", "検索"):
        assert control in page
    for question in DEMO_QUESTIONS:
        assert page.count(question) == 1
    assert page.count('class="chip"') == len(DEMO_QUESTIONS)
    for removed in ("値引き率", "営業", "技術", "管理職", 'type="radio"', "<select"):
        assert removed not in page


def test_the_script_asks_only_for_what_the_page_shows(harness):
    script = _get(harness, "ui.js").text
    for route in ('"/me"', '"/knowledge/search?"', '"/knowledge/answer/stream"', '"/search?"', '"/nodes/"'):
        assert route in script
    assert "new URLSearchParams({ q: question, k: 5 })" in script  # no role, at most five passages
    assert "getReader()" in script  # the answer is read as a stream, not waited for whole
    # A passage shows its source kind, date, title and text: no ranks, scores, ids, authors or sections.
    for hidden in ("role", "rank", "score", "chunk_id", "doc_id", "author", "section"):
        assert hidden not in script


def test_the_page_has_an_answer_card_template_above_the_sources(harness):
    page = _get(harness).text
    # The conversation: one turn per question, cloned from this template, piling up as asked.
    assert '<template id="turn">' in page and 'id="conversation"' in page
    for part in ('class="bubble"', 'class="synthesis"', "注意点", "<h2>出典</h2>", 'class="passages"'):
        assert part in page
    assert page.index('class="synthesis"') < page.index("<h2>出典</h2>") < page.index('class="passages"')
    script = _get(harness, "ui.js").text
    # Each reply lands in its own turn, and everything the server returns (answer, cautions,
    # citations, streamed text) is set as text there, never parsed as markup.
    for part in ("addTurn", '$("conversation").append(turn)', ".synth-text", ".cautions", ".passages", "回答を生成中…"):
        assert part in script
    # A token change starts the conversation over: nothing of the previous client stays.
    assert script.count("startConversation()") == 3  # the definition, and a call on each token outcome


def test_the_page_holds_no_token_and_no_client_data(harness):
    served = "".join(_get(harness, name).text for name in PAGE_FILES)
    for secret in (*harness.tokens.values(), "Mira Chen", "Noah Reed", "Harbor Only", "Atlas", "atlas.json"):
        assert secret not in served
    for client in ("acme", "harbor"):  # the client's name comes from GET /me, never from the page
        assert client not in served.lower()


@pytest.mark.parametrize("name", PAGE_FILES)
def test_every_file_is_served_with_headers_that_keep_the_page_inert(harness, name):
    headers = _get(harness, name).headers
    assert headers["content-security-policy"] == POLICY
    assert headers["cache-control"] == "no-store"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"


def test_the_page_has_nothing_inline_or_external_for_the_policy_to_block(harness):
    page = _get(harness).text
    for inline in ("<style", "style=", "onclick=", "onsubmit=", "javascript:"):
        assert inline not in page
    served = "".join(_get(harness, name).text for name in PAGE_FILES)
    for external in ("http://", "https://", "url(", "@import"):
        assert external not in served


def test_document_text_is_never_written_into_the_page_as_html(harness):
    # Passages, titles, node and file names come from client data: they must only ever be set as text.
    script = _get(harness, "ui.js").text
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "Function("):
        assert sink not in script


def test_the_token_goes_out_only_as_a_header_and_is_never_stored(harness):
    script = _get(harness, "ui.js").text
    assert script.count("fetch(") == 1  # one place talks to the server
    assert 'Authorization: "Bearer " + token' in script
    for store in ("localStorage", "sessionStorage", "document.cookie", "indexedDB", "location", "history"):
        assert store not in script
    queries = script.split("new URLSearchParams(")[1:]
    assert len(queries) == 2
    for query in queries:  # not in a query string
        assert "token" not in query.split(")")[0]
    body = _get(harness).text.split("<body>")[1]
    assert " name=" not in body  # no field has a name, so even a submitted form would carry nothing


def test_only_the_page_files_are_served_and_the_api_is_not_shadowed(harness):
    assert _get(harness, "nope.js").status_code == 404
    assert _get(harness, "%2e%2e/api.py").status_code == 404
    assert _get(harness, "../knowledge.py").status_code == 404
    assert harness.http.get("/knowledge/search").status_code == 401
