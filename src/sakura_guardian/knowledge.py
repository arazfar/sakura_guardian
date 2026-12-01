"""Document search: ask a question, get the passages that answer it, with their sources.

The client comes only from the verified token, as for every other read, and it
alone decides which knowledge base is searched: ``<data dir>/knowledge/<client>.sqlite``,
built by the operator with ``sakura-guardian build <client>``. This module only
reads it. Whoever holds a client's token may read all of that client's passages.

``POST /knowledge/answer`` goes one step further: the five passages a question
retrieves are given to the configured ai& model, which writes the answer and
its cautions, and says which passages it used. The model is off
until the operator configures it (``synthesizer.py``); without it the route says
503 and the page keeps showing the passages alone.

``/knowledge/ui/`` is a static page for trying the reads by hand. It holds no
data and needs no token to load; the token typed into it travels only as the
Authorization header of its requests.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kb.embedder import get_embedder
from kb.models import Passage
from kb.retrieve import TOP_K, hybrid_search
from kb.store import Store

from .config import Settings
from .store import SEARCH_RESULT_CAP
from .synthesizer import Synthesis, Synthesizer, SynthesisError, get_synthesizer


log = logging.getLogger(__name__)


class KnowledgeHit(BaseModel):
    doc_id: str
    title: str
    source: str  # "email" | "document" | "chat" | "minutes"
    date: str
    text: str


class KnowledgeSearchResponse(BaseModel):
    results: list[KnowledgeHit]


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=200)


class AnswerResponse(BaseModel):
    answer: str
    cautions: list[str]
    citations: list[KnowledgeHit]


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


def _retrieve(settings: Settings, client: str, question: str, k: int) -> list[Passage]:
    """The ``k`` passages of this client's knowledge base that best answer the question."""
    # One store per request: it wraps one SQLite connection, which stays on its thread.
    with Store(settings.client(client).knowledge_path) as store:
        return hybrid_search(store, question, get_embedder(), k=k)


def _hit(passage: Passage) -> KnowledgeHit:
    return KnowledgeHit(
        doc_id=passage.doc_id, title=passage.title, source=passage.source, date=passage.date, text=passage.text
    )


def _cited(synthesis: Synthesis, passages: list[Passage]) -> list[Passage]:
    """The passages the model's cites point at; all of them when it pointed at none in particular."""
    cited = [passages[number - 1] for number in synthesis.cites]
    if not cited:
        # The model pointed at no passage in particular: show all the context it was given.
        cited = list(passages)
    return cited


def _event(kind: str, **fields) -> str:
    """One server-sent event: ``data: {"type": kind, ...}`` followed by the blank line."""
    return f"data: {json.dumps({'type': kind, **fields}, ensure_ascii=False)}\n\n"


def _synthesizer_or_503() -> Synthesizer:
    synthesizer = get_synthesizer()
    if synthesizer is None:
        raise HTTPException(status_code=503, detail="Answer synthesis is not configured")
    return synthesizer


def add_knowledge_routes(app: FastAPI, settings: Settings, authenticated_client: Callable[..., str]) -> None:
    """Register the document search, scoped by ``authenticated_client``, and the page that uses it."""

    app.mount("/knowledge/ui", _TestPageFiles(directory=_TEST_PAGE_DIR, html=True), name="knowledge-ui")

    @app.get("/", include_in_schema=False)
    def open_the_page() -> RedirectResponse:
        return RedirectResponse("/knowledge/ui/")

    @app.get("/knowledge/search", response_model=KnowledgeSearchResponse)
    def knowledge_search(
        response: Response,
        q: str = Query(min_length=1, max_length=200),
        k: int = Query(default=TOP_K, ge=1, le=SEARCH_RESULT_CAP),
        client: str = Depends(authenticated_client),
    ) -> KnowledgeSearchResponse:
        response.headers["Cache-Control"] = "no-store"
        try:
            passages = _retrieve(settings, client, q, k)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            # No knowledge base for this client, one built with another embedder,
            # an unreadable file, or no embedding model. The operator sees why; the caller does not.
            log.warning("knowledge search unavailable for %s: %s", client, exc)
            raise HTTPException(status_code=503, detail="Knowledge base unavailable") from exc
        return KnowledgeSearchResponse(results=[_hit(passage) for passage in passages])

    @app.post("/knowledge/answer", response_model=AnswerResponse)
    def knowledge_answer(
        request: AnswerRequest,
        response: Response,
        client: str = Depends(authenticated_client),
    ) -> AnswerResponse:
        """The written answer to one question, from this client's own passages alone."""
        response.headers["Cache-Control"] = "no-store"
        synthesizer = _synthesizer_or_503()
        try:
            passages = _retrieve(settings, client, request.question, TOP_K)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            log.warning("knowledge search unavailable for %s: %s", client, exc)
            raise HTTPException(status_code=503, detail="Knowledge base unavailable") from exc
        if not passages:
            # Nothing was found to answer from; the model is not asked.
            return AnswerResponse(answer="", cautions=[], citations=[])
        started = time.perf_counter()
        try:
            synthesis = synthesizer.synthesize(request.question, passages)
        except SynthesisError as exc:
            # The model did not answer or broke the agreed shape. The operator sees why; the caller does not.
            log.warning("answer synthesis failed for %s: %s", client, exc)
            raise HTTPException(status_code=503, detail="Answer synthesis unavailable") from exc
        # The operator can watch each answer's cost in time: the model, not the retrieval, is what takes.
        log.info("answer for %s from %d passages in %.1fs", client, len(passages), time.perf_counter() - started)
        return AnswerResponse(
            answer=synthesis.answer,
            cautions=list(synthesis.cautions),
            citations=[_hit(passage) for passage in _cited(synthesis, passages)],
        )

    @app.post("/knowledge/answer/stream")
    def knowledge_answer_stream(
        request: AnswerRequest,
        client: str = Depends(authenticated_client),
    ):
        """The same answer, written as it happens: the text first, the citations when it ends."""
        synthesizer = _synthesizer_or_503()
        try:
            passages = _retrieve(settings, client, request.question, TOP_K)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            log.warning("knowledge search unavailable for %s: %s", client, exc)
            raise HTTPException(status_code=503, detail="Knowledge base unavailable") from exc
        if not passages:
            # Nothing was found to answer from; the model is not asked.
            events = [_event("result", answer="", cautions=[], citations=[])]
            return StreamingResponse(
                iter(events), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
            )

        def stream():
            started = time.perf_counter()
            try:
                for kind, value in synthesizer.synthesize_stream(request.question, passages):
                    if kind == "text":
                        yield _event("text", text=value)
                        continue
                    synthesis = value
                    yield _event(
                        "result",
                        answer=synthesis.answer,
                        cautions=list(synthesis.cautions),
                        citations=[hit.model_dump() for hit in (_hit(passage) for passage in _cited(synthesis, passages))],
                    )
                    # The operator can watch each answer's cost in time: the model, not the retrieval, is what takes.
                    log.info(
                        "answer for %s from %d passages in %.1fs",
                        client,
                        len(passages),
                        time.perf_counter() - started,
                    )
            except SynthesisError as exc:
                # The model broke after the stream had opened: the reader is told, and keeps what arrived.
                log.warning("answer synthesis failed for %s: %s", client, exc)
                yield _event("error", detail="Answer synthesis unavailable")

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )
