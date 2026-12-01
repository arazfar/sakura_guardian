"""POST /knowledge/answer: an answer written by a model, from the asking client's passages alone.

The model is the stand-in ai& API from ``conftest.py``: an OpenAI-compatible
server that records every request, so the tests can also see what left the
server and reached the model — the question and that client's five passages,
nothing else.
"""

from __future__ import annotations

import json

ACME_ONLY = "2027年2月15日"
HARBOR_ONLY = "2027年6月30日"
ACME_DOCS = {
    "CHT-20261119-01",
    "EML-20261112-02",
    "EML-20261118-01",
    "MIN-20261110-01",
    "SPC-20261105-01",
}
HARBOR_DOCS = {"HBR-EML-20261124-01", "HBR-MIN-20261112-01", "HBR-SPC-20261118-01"}
QUESTION = "納期は？"


def _ask(harness, client: str, question: str = QUESTION):
    return harness.post(client, "/knowledge/answer", json={"question": question})


def _stream(harness, client: str, question: str = QUESTION):
    return harness.post(client, "/knowledge/answer/stream", json={"question": question})


def _events(response) -> list[dict]:
    """The server-sent events of a stream reply, in order."""
    return [json.loads(block[6:]) for block in response.text.split("\n\n") if block.startswith("data: ")]


def _search(harness, client: str, question: str = QUESTION) -> list[dict]:
    return harness.get(client, "/knowledge/search", params={"q": question, "k": 5}).json()["results"]


def _doc_ids(hits: list[dict]) -> list[str]:
    return [hit["doc_id"] for hit in hits]


def _prompt(request: dict) -> str:
    return json.dumps(request["payload"], ensure_ascii=False)


def test_without_the_aiand_settings_the_feature_is_off_and_reads_are_unharmed(knowledge):
    response = knowledge.get("acme", "/me")
    assert response.json() == {"client": "acme", "answer": False}
    answer = _ask(knowledge, "acme")
    assert answer.status_code == 503
    assert answer.json() == {"detail": "Answer synthesis is not configured"}
    assert _search(knowledge, "acme")  # the passages still come out as before


def test_with_the_aiand_settings_the_feature_is_on(answers, harness):
    assert harness.get("acme", "/me").json() == {"client": "acme", "answer": True}


def test_the_answer_comes_back_with_its_cautions_and_citations(harness, answers):
    answers.reply = {
        "answer": "納期は" + ACME_ONLY + "です。",
        "cautions": ["設置場所の確保はまだ"],
        "cites": [1, 2],
    }
    response = _ask(harness, "acme")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"answer", "cautions", "citations"}
    assert body["answer"] == "納期は" + ACME_ONLY + "です。"
    assert body["cautions"] == ["設置場所の確保はまだ"]
    # The citations are the passages the model pointed at, in the search's own order.
    assert _doc_ids(body["citations"]) == _doc_ids(_search(harness, "acme")[:2])
    assert all(set(hit) == {"doc_id", "title", "source", "date", "text"} for hit in body["citations"])


def test_the_model_is_shown_only_the_asking_clients_passages(harness, answers):
    answers.reply = {"answer": "納期について", "cautions": [], "cites": [1]}
    acme = _ask(harness, "acme")
    harbor = _ask(harness, "harbor")
    assert acme.status_code == harbor.status_code == 200
    assert len(answers.requests) == 2
    assert ACME_ONLY in _prompt(answers.requests[0]) and HARBOR_ONLY not in _prompt(answers.requests[0])
    assert HARBOR_ONLY in _prompt(answers.requests[1]) and ACME_ONLY not in _prompt(answers.requests[1])
    assert set(_doc_ids(acme.json()["citations"])) <= ACME_DOCS
    assert set(_doc_ids(harbor.json()["citations"])) <= HARBOR_DOCS
    # The key and the model travel to the API as configured, the system sets the rules,
    # and the model is asked not to think at length before answering.
    assert answers.requests[0]["auth"] == "Bearer test-key-000"
    assert answers.requests[0]["payload"]["model"] == "stand-in-model"
    assert answers.requests[0]["payload"]["reasoning_effort"] == "none"
    assert answers.requests[0]["payload"]["messages"][0]["role"] == "system"
    assert QUESTION in answers.requests[0]["payload"]["messages"][1]["content"]


def test_caller_hints_cannot_point_the_answer_at_another_client(harness, answers):
    answers.reply = {"answer": "納期は" + ACME_ONLY + "です。", "cautions": [], "cites": [1]}
    response = harness.http.post(
        "/knowledge/answer",
        json={"question": QUESTION, "client": "harbor", "folder": str(harness.client("harbor").documents_dir)},
        headers=harness.headers("acme"),
    )
    assert response.status_code == 200
    assert HARBOR_ONLY not in _prompt(answers.requests[-1])
    assert set(_doc_ids(response.json()["citations"])) <= ACME_DOCS


def test_a_missing_or_wrong_token_is_refused_before_the_model_is_asked(harness, answers):
    for headers in ({}, {"Authorization": "Bearer not-a-real-token"}):
        response = harness.http.post("/knowledge/answer", json={"question": QUESTION}, headers=headers)
        assert response.status_code == 401
        assert response.json() == {"detail": "Invalid or missing credentials"}
    assert answers.requests == []


def test_a_bad_question_body_is_422_and_never_reaches_the_model(harness, answers):
    for body in ({}, {"question": ""}, {"question": "納" * 201}, {"question": 3}):
        response = harness.http.post("/knowledge/answer", json=body, headers=harness.headers("acme"))
        assert response.status_code == 422
    assert answers.requests == []


def test_an_unhappy_model_is_a_generic_503_and_the_passages_still_answer(harness, answers):
    answers.status = 500
    response = _ask(harness, "acme")
    assert response.status_code == 503
    assert response.json() == {"detail": "Answer synthesis unavailable"}
    assert _search(harness, "acme")  # the search never needed the model


def test_a_reply_that_is_not_the_agreed_json_is_a_generic_503(harness, answers):
    answers.raw = "これはお答えできません。"
    assert _ask(harness, "acme").json() == {"detail": "Answer synthesis unavailable"}


def test_a_reply_wrapped_in_a_code_fence_is_still_used(harness, answers):
    answers.raw = "```json\n" + json.dumps(
        {"answer": "納期は" + ACME_ONLY + "です。", "cautions": [], "cites": [1]},
        ensure_ascii=False,
    ) + "\n```"
    response = _ask(harness, "acme")
    assert response.status_code == 200
    assert response.json()["answer"] == "納期は" + ACME_ONLY + "です。"
    assert len(response.json()["citations"]) == 1


def test_cites_out_of_range_or_repeated_point_only_at_real_passages(harness, answers):
    answers.reply = {"answer": "納期について", "cautions": [], "cites": [99, 1, 1, "2"]}
    body = _ask(harness, "acme").json()
    assert _doc_ids(body["citations"]) == _doc_ids(_search(harness, "acme")[:2])


def test_a_model_that_cites_nothing_shows_the_passages_it_was_given(harness, answers):
    answers.reply = {"answer": "納期は" + ACME_ONLY + "です。", "cautions": [], "cites": []}
    body = _ask(harness, "acme").json()
    assert len(body["citations"]) == 5
    assert _doc_ids(body["citations"]) == _doc_ids(_search(harness, "acme"))


def test_the_flag_and_the_route_follow_the_settings_without_a_restart(harness, answers, monkeypatch):
    assert harness.get("acme", "/me").json()["answer"] is True
    for name in ("AIAND_BASE_URL", "AIAND_API_KEY", "AIAND_MODEL"):
        monkeypatch.delenv(name)
    assert harness.get("acme", "/me").json() == {"client": "acme", "answer": False}
    assert _ask(harness, "acme").json() == {"detail": "Answer synthesis is not configured"}
    assert _stream(harness, "acme").json() == {"detail": "Answer synthesis is not configured"}


# ---- The stream: the answer's text first, the citations when it ends


def test_the_answer_streams_its_text_and_ends_with_the_citations(harness, answers):
    answers.reply = {
        "answer": "納期は" + ACME_ONLY + "です。",
        "cautions": ["変更は未協議"],
        "cites": [1, 2],
    }
    response = _stream(harness, "acme")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    events = _events(response)
    texts = [event["text"] for event in events if event["type"] == "text"]
    (result,) = [event for event in events if event["type"] == "result"]
    # The text grows monotonically while the model writes, one piece at a time.
    assert len(texts) > 1
    assert all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:]))
    assert texts[-1] == "納期は" + ACME_ONLY + "です。"
    # The result carries the whole agreed shape, with the citations mapped to the passages.
    assert result["answer"] == "納期は" + ACME_ONLY + "です。"
    assert result["cautions"] == ["変更は未協議"]
    assert [hit["doc_id"] for hit in result["citations"]] == _doc_ids(_search(harness, "acme")[:2])
    assert all(set(hit) == {"doc_id", "title", "source", "date", "text"} for hit in result["citations"])


def test_a_streamed_reply_in_a_code_fence_is_still_streamed_and_parsed(harness, answers):
    answers.raw = "```json\n" + json.dumps(
        {"answer": "納期は" + ACME_ONLY + "です。", "cautions": [], "cites": [1]},
        ensure_ascii=False,
    ) + "\n```"
    events = _events(_stream(harness, "acme"))
    texts = [event["text"] for event in events if event["type"] == "text"]
    (result,) = [event for event in events if event["type"] == "result"]
    assert texts and texts[-1] == "納期は" + ACME_ONLY + "です。"
    assert result["answer"] == "納期は" + ACME_ONLY + "です。"
    assert len(result["citations"]) == 1


def test_a_model_that_breaks_after_partial_text_says_so_and_keeps_the_stream_open(harness, answers):
    answers.raw = '{"answer": "納期は' # the JSON never closes
    response = _stream(harness, "acme")
    assert response.status_code == 200  # the stream had opened: no status can change any more
    events = _events(response)
    assert [event["text"] for event in events if event["type"] == "text"] == ["納期は"]
    (error,) = [event for event in events if event["type"] == "error"]
    assert error == {"type": "error", "detail": "Answer synthesis unavailable"}
    assert not [event for event in events if event["type"] == "result"]


def test_the_stream_cannot_be_pointed_at_another_client_and_needs_a_token(harness, answers):
    response = harness.http.post(
        "/knowledge/answer/stream",
        json={"question": QUESTION, "client": "harbor"},
        headers=harness.headers("acme"),
    )
    assert response.status_code == 200
    assert ACME_ONLY in _events(response)[-1]["citations"][0]["text"]
    for headers in ({}, {"Authorization": "Bearer not-a-real-token"}):
        refused = harness.http.post("/knowledge/answer/stream", json={"question": QUESTION}, headers=headers)
        assert refused.status_code == 401
    assert len(answers.requests) == 1  # only acme's question ever reached the model
