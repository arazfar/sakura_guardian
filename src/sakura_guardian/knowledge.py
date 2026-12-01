"""Document search: ask a question, get the passages that answer it, with their sources.

The client comes only from the verified token, as for every other read, and it
alone decides which knowledge base is searched: ``<data dir>/knowledge/<client>.sqlite``,
built by the operator with ``sakura-guardian build <client>``. This module only
reads it. Whoever holds a client's token may read all of that client's passages.

``/knowledge/ui/`` is a static page for trying the reads by hand. It holds no
data and needs no token to load; the token typed into it travels only as the
Authorization header of its requests.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from kb.embedder import get_embedder
from kb.retrieve import TOP_K, hybrid_search
from kb.store import Store

from .config import Settings
from .store import SEARCH_RESULT_CAP


log = logging.getLogger(__name__)


class KnowledgeHit(BaseModel):
    doc_id: str
    title: str
    source: str  # "email" | "document" | "chat" | "minutes"
    date: str
    text: str


class KnowledgeSearchResponse(BaseModel):
    results: list[KnowledgeHit]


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
            # One store per request: it wraps one SQLite connection, which stays on its thread.
            with Store(settings.client(client).knowledge_path) as store:
                passages = hybrid_search(store, q, get_embedder(), k=k)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            # No knowledge base for this client, one built with another embedder,
            # an unreadable file, or no embedding model. The operator sees why; the caller does not.
            log.warning("knowledge search unavailable for %s: %s", client, exc)
            raise HTTPException(status_code=503, detail="Knowledge base unavailable") from exc
        return KnowledgeSearchResponse(
            results=[
                KnowledgeHit(doc_id=p.doc_id, title=p.title, source=p.source, date=p.date, text=p.text)
                for p in passages
            ]
        )
