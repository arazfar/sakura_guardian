from __future__ import annotations

import pytest

from sakura_guardian.demo import build_demo_knowledge
from sakura_guardian.synthesis import GeneratedAnswer, Statement, SynthesisError


@pytest.fixture
def knowledge(harness, monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "hash")
    build_demo_knowledge(harness.settings)
    return harness


def _ask(harness, client, question="架空商事案件の納期は？", role="営業"):
    return harness.http.post(
        "/knowledge/answer",
        json={"question": question, "role": role},
        headers=harness.headers(client),
    )


def _cited(hits, needle):
    return next(hit.chunk["chunk_id"] for hit in hits if needle in hit.chunk["text"])


def test_delivery_answer_uses_old_and_new_evidence_and_returns_only_cited_sources(
    knowledge, monkeypatch
):
    captured = {}

    def synthesize(question, role, hits):
        captured.update(question=question, role=role, hits=hits)
        old = _cited(hits, "納期は2027年2月15日")
        new = _cited(hits, "2027年3月1日")
        return GeneratedAnswer(
            answer=Statement(text="最新の納期は2027年3月1日です。", citations=[new]),
            decisions=[],
            cautions=[Statement(text="以前は2月15日でした。", citations=[old, new])],
            next_actions=[
                Statement(text="3月2日からの設置予定を確認します。", citations=[new])
            ],
        )

    monkeypatch.setattr(
        "sakura_guardian.knowledge.synthesize_answer", synthesize
    )
    response = _ask(knowledge, "acme")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["answer"]["text"] == "最新の納期は2027年3月1日です。"
    assert {hit["doc_id"] for hit in body["sources"]} == {
        "MIN-20261110-01",
        "EML-20261118-01",
    }
    assert len(body["sources"]) == 2
    assert captured["role"] == "営業"
    assert len(captured["hits"]) == 16


def test_restricted_documents_never_reach_the_synthesizer(knowledge, monkeypatch):
    captured = {}

    def synthesize(question, role, hits):
        captured["hits"] = hits
        return GeneratedAnswer(
            answer=Statement(text="提供された資料では確認できません。", citations=[]),
            decisions=[],
            cautions=[],
            next_actions=[],
        )

    monkeypatch.setattr(
        "sakura_guardian.knowledge.synthesize_answer", synthesize
    )
    for role in ("営業", "技術"):
        response = _ask(knowledge, "acme", question="値引き率は？", role=role)
        assert response.status_code == 200
        assert response.json()["sources"] == []
        assert "12%" not in response.text
        assert all(
            hit.chunk["doc_id"] != "MEM-20261120-01"
            and hit.chunk["access"] != "manager"
            for hit in captured["hits"]
        )
        assert all("12%" not in hit.chunk["text"] for hit in captured["hits"])


def test_token_scope_is_preserved_for_answer_synthesis(knowledge, monkeypatch):
    captured = {}

    def synthesize(question, role, hits):
        captured["hits"] = hits
        harbor = _cited(hits, "2027年6月30日")
        return GeneratedAnswer(
            answer=Statement(text="納期は2027年6月30日です。", citations=[harbor]),
            decisions=[],
            cautions=[],
            next_actions=[],
        )

    monkeypatch.setattr(
        "sakura_guardian.knowledge.synthesize_answer", synthesize
    )
    response = _ask(knowledge, "harbor", question="納期は？", role="manager")
    assert response.status_code == 200
    assert response.json()["answer"]["text"] == "納期は2027年6月30日です。"
    assert {hit["doc_id"] for hit in response.json()["sources"]} == {"HARBOR-001"}
    assert all(hit.chunk["doc_id"] == "HARBOR-001" for hit in captured["hits"])
    assert "架空商事" not in response.text


def test_answer_validation_authentication_and_safe_provider_failure(knowledge, monkeypatch):
    assert _ask(knowledge, "acme", role="社長").status_code == 422
    assert _ask(knowledge, "acme", question="   ").status_code == 422
    assert knowledge.http.post(
        "/knowledge/answer", json={"question": "納期は？", "role": "営業"}
    ).status_code == 401
    assert knowledge.http.post(
        "/knowledge/answer",
        json={"question": "納期は？", "role": "営業"},
        headers={"Authorization": "Bearer wrong"},
    ).status_code == 401

    def unavailable(*args):
        raise SynthesisError("secret provider detail")

    monkeypatch.setattr("sakura_guardian.knowledge.synthesize_answer", unavailable)
    response = _ask(knowledge, "acme")
    assert response.status_code == 503
    assert response.json() == {"detail": "Answer synthesis unavailable"}
    assert "secret provider detail" not in response.text


def test_manager_can_receive_manager_only_evidence(knowledge, monkeypatch):
    def synthesize(question, role, hits):
        memo = _cited(hits, "最大12%")
        return GeneratedAnswer(
            answer=Statement(text="値引き率は最大12%です。", citations=[memo]),
            decisions=[],
            cautions=[],
            next_actions=[],
        )

    monkeypatch.setattr(
        "sakura_guardian.knowledge.synthesize_answer", synthesize
    )
    response = _ask(knowledge, "acme", question="値引き率は？", role="管理職")
    assert response.status_code == 200
    assert response.json()["sources"][0]["doc_id"] == "MEM-20261120-01"
    assert "最大12%" in response.json()["answer"]["text"]
