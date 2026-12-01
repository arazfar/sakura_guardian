"""Knowledge-base search: ``kb`` retrieval behind the bearer-token client scope.

The client comes only from the verified token, as for every other read. The
role is a request parameter: the brief's demo has a role selector, so it is a
filter the caller picks, not an authorization. Bind it to the caller's
identity before anything real depends on it.

A client's knowledge base is the file ``<data dir>/knowledge/<client>.sqlite``,
built by the operator with ``python -m kb.ingest``. This module only reads it.

``/knowledge/ui/`` is a static page for trying the search by hand. It holds no
data and needs no token to load; the token typed into it travels only as the
Authorization header of its search requests.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from kb.access import normalize_role
from kb.embedder import get_embedder
from kb.retrieve import TOP_K, Hit, hybrid_search
from kb.store import GraphStore

from .config import Settings
from .store import SEARCH_RESULT_CAP
from .synthesis import (
    GeneratedAnswer,
    SynthesisError,
    answer_not_found,
    synthesize_answer,
)

ANSWER_CONTEXT_CHUNKS = 16


class KnowledgeHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    doc_type: str
    date: str
    author: str
    section: str
    text: str
    char_start: int  # text == the document body[char_start:char_end]
    char_end: int
    score: float
    vector_rank: int | None
    keyword_rank: int | None


class KnowledgeSearchResponse(BaseModel):
    results: list[KnowledgeHit]


class KnowledgeAnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=200)
    role: str = Field(min_length=1, max_length=50)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank")
        return value


class KnowledgeAnswerResponse(GeneratedAnswer):
    sources: list[KnowledgeHit]


def knowledge_dir(settings: Settings) -> Path:
    """Where the operator keeps the per-client ``kb`` graphs."""
    return settings.data_dir / "knowledge"


_TEST_PAGE_DIR = Path(__file__).with_name("knowledge_ui")

# The page shows text taken from client documents, so it may load and call only
# this server, run only its own script file, and never be framed or cached.
_TEST_PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class _TestPageFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers.update(_TEST_PAGE_HEADERS)
        return response


def _retrieve_hits(
    settings: Settings, client: str, question: str, role: str, k: int
) -> list[Hit]:
    try:
        # One store per request: a connection is never shared across threads.
        with GraphStore.open_client(knowledge_dir(settings), client) as store:
            with store.read_snapshot():
                return hybrid_search(store, question, role, get_embedder(), k=k)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        # No graph for this client, a file built for another client or with
        # another embedder, an unreadable file, or no embedding model.
        raise HTTPException(status_code=503, detail="Knowledge base unavailable") from exc


def _knowledge_hit(hit: Hit) -> KnowledgeHit:
    return KnowledgeHit(
        **{name: hit.chunk[name] for name in _CHUNK_FIELDS},
        score=hit.score,
        vector_rank=hit.vector_rank,
        keyword_rank=hit.keyword_rank,
    )


def add_knowledge_routes(app: FastAPI, settings: Settings, authenticated_client: Callable[..., str]) -> None:
    """Register token-scoped document retrieval and grounded answer routes."""

    app.mount("/knowledge/ui", _TestPageFiles(directory=_TEST_PAGE_DIR, html=True), name="knowledge-ui")

    @app.get("/knowledge/search", response_model=KnowledgeSearchResponse)
    def knowledge_search(
        response: Response,
        q: str = Query(min_length=1, max_length=200),
        role: str = Query(min_length=1, max_length=50),
        k: int = Query(default=TOP_K, ge=1, le=SEARCH_RESULT_CAP),
        client: str = Depends(authenticated_client),
    ) -> KnowledgeSearchResponse:
        response.headers["Cache-Control"] = "no-store"
        canonical_role = normalize_role(role)
        if canonical_role is None:
            raise HTTPException(status_code=422, detail="Unknown role")
        hits = _retrieve_hits(settings, client, q, canonical_role, k)
        return KnowledgeSearchResponse(results=[_knowledge_hit(hit) for hit in hits])

    @app.post("/knowledge/answer", response_model=KnowledgeAnswerResponse)
    def knowledge_answer(
        selection: KnowledgeAnswerRequest,
        response: Response,
        client: str = Depends(authenticated_client),
    ) -> KnowledgeAnswerResponse:
        response.headers["Cache-Control"] = "no-store"
        role = normalize_role(selection.role)
        if role is None:
            raise HTTPException(status_code=422, detail="Unknown role")
        hits = _retrieve_hits(
            settings, client, selection.question, role, ANSWER_CONTEXT_CHUNKS
        )
        if hits:
            try:
                answer = synthesize_answer(selection.question, role, hits)
            except SynthesisError as exc:
                raise HTTPException(
                    status_code=503, detail="Answer synthesis unavailable"
                ) from exc
        else:
            answer = answer_not_found()
        cited_ids = {
            citation for statement in answer.statements() for citation in statement.citations
        }
        evidence = [hit for hit in hits if hit.chunk["chunk_id"] in cited_ids]
        return KnowledgeAnswerResponse(
            **answer.model_dump(), sources=[_knowledge_hit(hit) for hit in evidence]
        )


_CHUNK_FIELDS = tuple(
    name for name in KnowledgeHit.model_fields if name not in ("score", "vector_rank", "keyword_rank")
)
