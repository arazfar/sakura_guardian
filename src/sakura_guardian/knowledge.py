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
from pydantic import BaseModel

from kb.access import normalize_role
from kb.embedder import get_embedder
from kb.retrieve import TOP_K, hybrid_search
from kb.store import GraphStore

from .config import Settings
from .store import SEARCH_RESULT_CAP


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


def add_knowledge_routes(app: FastAPI, settings: Settings, authenticated_client: Callable[..., str]) -> None:
    """Register the knowledge-base search, scoped by ``authenticated_client``, and its test page."""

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
        if normalize_role(role) is None:
            raise HTTPException(status_code=422, detail="Unknown role")
        try:
            # One store per request: a GraphStore wraps one connection and is not shared across threads.
            with GraphStore.open_client(knowledge_dir(settings), client) as store:
                hits = hybrid_search(store, q, role, get_embedder(), k=k)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            # No graph for this client, a file built for another client or with
            # another embedder, an unreadable file, or no embedding model.
            raise HTTPException(status_code=503, detail="Knowledge base unavailable") from exc
        return KnowledgeSearchResponse(
            results=[
                KnowledgeHit(
                    **{name: hit.chunk[name] for name in _CHUNK_FIELDS},
                    score=hit.score,
                    vector_rank=hit.vector_rank,
                    keyword_rank=hit.keyword_rank,
                )
                for hit in hits
            ]
        )


_CHUNK_FIELDS = tuple(
    name for name in KnowledgeHit.model_fields if name not in ("score", "vector_rank", "keyword_rank")
)
