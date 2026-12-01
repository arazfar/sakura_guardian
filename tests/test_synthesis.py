from __future__ import annotations

import io
import json
import urllib.error

import pytest

from kb.retrieve import Hit
from sakura_guardian import synthesis
from sakura_guardian.synthesis import (
    AIAND_MODEL,
    GeneratedAnswer,
    Statement,
    SynthesisError,
    answer_not_found,
    synthesize_answer,
)


def _hit(chunk_id: str, date: str, text: str) -> Hit:
    return Hit(
        node_id=f"chunk:{chunk_id}",
        score=0.02,
        vector_rank=1,
        keyword_rank=1,
        chunk={
            "chunk_id": chunk_id,
            "doc_id": chunk_id.split("#")[0],
            "title": chunk_id,
            "source": "email",
            "doc_type": "email",
            "date": date,
            "author": "佐藤 健",
            "section": "納期",
            "text": text,
            "char_start": 0,
            "char_end": len(text),
        },
    )


def test_aiand_request_is_strict_and_answer_citations_are_server_scoped(monkeypatch):
    monkeypatch.setenv("AIAND_API_KEY", "unit-test-secret")
    monkeypatch.delenv("AIAND_BASE_URL", raising=False)
    captured = {}
    generated = {
        "answer": {
            "text": "最新の納期は2027年3月1日です。",
            "citations": ["EMAIL#001", "NOT-RETRIEVED", "EMAIL#001"],
        },
        "decisions": [
            {"text": "根拠のない決定です。", "citations": ["NOT-RETRIEVED"]}
        ],
        "cautions": [],
        "next_actions": [
            {"text": "関係者へ共有します。", "citations": ["EMAIL#001"]}
        ],
    }

    def stub_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        payload = {
            "choices": [
                {"message": {"content": json.dumps(generated, ensure_ascii=False)}}
            ]
        }
        return io.BytesIO(json.dumps(payload, ensure_ascii=False).encode())

    monkeypatch.setattr(synthesis.urllib.request, "urlopen", stub_urlopen)
    hits = [
        _hit("EMAIL#001", "2026-11-18", "納期を2027年3月1日へ変更"),
        _hit("MINUTES#003", "2026-11-10", "納期は2027年2月15日"),
    ]
    answer = synthesize_answer("最新の納期は？", "営業", hits)

    assert answer.answer.citations == ["EMAIL#001"]
    assert answer.decisions == []  # unsupported statements are dropped, not displayed
    assert answer.next_actions[0].citations == ["EMAIL#001"]
    request = captured["request"]
    assert request.full_url == "https://api.aiand.com/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer unit-test-secret"
    assert captured["timeout"] == 90
    body = json.loads(request.data)
    assert body["model"] == AIAND_MODEL
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "unit-test-secret" not in body["messages"][1]["content"]
    prompt = body["messages"][1]["content"]
    assert prompt.index("MINUTES#003") < prompt.index("EMAIL#001")  # chronological


def test_missing_key_fails_before_a_network_call(monkeypatch):
    monkeypatch.delenv("AIAND_API_KEY", raising=False)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("network must not be called")

    monkeypatch.setattr(synthesis.urllib.request, "urlopen", unexpected_call)
    with pytest.raises(SynthesisError, match="AIAND_API_KEY"):
        synthesize_answer("納期は？", "営業", [_hit("EMAIL#001", "2026-11-18", "納期")])


def test_provider_http_error_does_not_expose_provider_body(monkeypatch):
    monkeypatch.setenv("AIAND_API_KEY", "unit-test-secret")

    def fail(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 401, "Unauthorized", {}, io.BytesIO(b"private provider detail")
        )

    monkeypatch.setattr(synthesis.urllib.request, "urlopen", fail)
    with pytest.raises(SynthesisError) as error:
        synthesize_answer("納期は？", "営業", [_hit("EMAIL#001", "2026-11-18", "納期")])
    assert "401" in str(error.value)
    assert "private provider detail" not in str(error.value)


def test_invalid_provider_json_is_rejected(monkeypatch):
    monkeypatch.setenv("AIAND_API_KEY", "unit-test-secret")
    payload = {"choices": [{"message": {"content": "not JSON"}}]}
    monkeypatch.setattr(
        synthesis.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(json.dumps(payload).encode()),
    )
    with pytest.raises(SynthesisError, match="invalid response"):
        synthesize_answer("納期は？", "営業", [_hit("EMAIL#001", "2026-11-18", "納期")])


def test_primary_answer_without_real_evidence_is_rejected():
    generated = GeneratedAnswer(
        answer=Statement(text="値引き率は15%です。", citations=["NOT-RETRIEVED"]),
        decisions=[],
        cautions=[],
        next_actions=[],
    )
    with pytest.raises(SynthesisError, match="unsupported answer"):
        generated.retain_known_citations({"EMAIL#001"})


def test_explicit_not_found_is_allowed_only_without_supporting_sections():
    generated = GeneratedAnswer(
        answer=Statement(text=answer_not_found().answer.text, citations=[]),
        decisions=[],
        cautions=[Statement(text="無根拠の注意です。", citations=[])],
        next_actions=[],
    )
    answer = generated.retain_known_citations({"EMAIL#001"})
    assert answer.answer.citations == []
    assert answer.decisions == answer.cautions == answer.next_actions == []


def test_no_evidence_has_a_deterministic_empty_answer():
    answer = answer_not_found()
    assert answer.answer.text == "提供された資料では確認できません。"
    assert answer.answer.citations == []
    assert answer.decisions == answer.cautions == answer.next_actions == []
