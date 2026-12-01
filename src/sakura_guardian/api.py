"""FastAPI read surface; client scope comes only from bearer verification."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import CLIENT_LABELS, Settings
from .credentials import client_for_authorization, token_for_client
from .graph import Node
from .knowledge import add_knowledge_routes
from .store import (
    AmbiguousNodeID,
    GraphUnavailable,
    NodeNotFound,
    read_neighbors,
    search_nodes,
)


class NodeResponse(BaseModel):
    id: str
    type: str
    name: str


class SearchResponse(BaseModel):
    results: list[NodeResponse]


class NeighborResponse(BaseModel):
    direction: str
    relationship: str
    node: NodeResponse
    sources: list[str]


class NeighborhoodResponse(BaseModel):
    node: NodeResponse
    neighbors: list[NeighborResponse]


class DemoSessionRequest(BaseModel):
    workspace: Literal["acme", "harbor"]


class DemoSessionResponse(BaseModel):
    workspace: Literal["acme", "harbor"]
    label: str
    token: str


def _node_response(node: Node) -> NodeResponse:
    return NodeResponse(id=node.id, type=node.type, name=node.name)


def create_app(settings: Settings | None = None, demo_mode: bool = False) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="Sakura Guardian", version="0.1.0")
    static_directory = Path(__file__).with_name("static")
    app.mount("/static", StaticFiles(directory=static_directory), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> HTMLResponse:
        page = (static_directory / "index.html").read_text(encoding="utf-8")
        if demo_mode:
            page = page.replace('data-demo="false"', 'data-demo="true"', 1)
        return HTMLResponse(
            page,
            headers={
                "Cache-Control": "no-cache",
                "Content-Security-Policy": (
                    "default-src 'self'; script-src 'self'; style-src 'self'; "
                    "img-src 'self'; connect-src 'self'; font-src 'self'; "
                    "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
                ),
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
            },
        )

    def authenticated_client(request: Request) -> str:
        client = client_for_authorization(
            request.headers.get("Authorization"), settings.credentials_path
        )
        if client is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return client

    @app.get("/auth/check", status_code=204, include_in_schema=False)
    def check_access(client: str = Depends(authenticated_client)) -> Response:
        """Validate a UI token without exposing its client or reading a graph."""

        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    if demo_mode:

        @app.post("/demo/session", response_model=DemoSessionResponse)
        def demo_session(
            selection: DemoSessionRequest, response: Response
        ) -> DemoSessionResponse:
            """Issue only a freshly generated identity from this isolated demo."""

            token = token_for_client(
                settings.credentials_path, selection.workspace
            )
            verified = client_for_authorization(
                f"Bearer {token}", settings.credentials_path
            )
            if verified != selection.workspace:
                raise HTTPException(
                    status_code=503, detail="Demo credentials unavailable"
                )
            response.headers["Cache-Control"] = "no-store"
            return DemoSessionResponse(
                workspace=verified,
                label=CLIENT_LABELS[verified],
                token=token,
            )

    @app.get("/search", response_model=SearchResponse)
    def search(
        response: Response,
        q: str = Query(min_length=1, max_length=200),
        client: str = Depends(authenticated_client),
    ) -> SearchResponse:
        response.headers["Cache-Control"] = "no-store"
        try:
            nodes = search_nodes(settings.client(client).database_path, q)
        except GraphUnavailable as exc:
            raise HTTPException(status_code=503, detail="Graph unavailable") from exc
        return SearchResponse(results=[_node_response(node) for node in nodes])

    @app.get("/nodes/{node_id}/neighbors", response_model=NeighborhoodResponse)
    def neighbors(
        node_id: str,
        response: Response,
        client: str = Depends(authenticated_client),
    ) -> NeighborhoodResponse:
        response.headers["Cache-Control"] = "no-store"
        try:
            node, adjacent = read_neighbors(
                settings.client(client).database_path, node_id
            )
        except NodeNotFound as exc:
            raise HTTPException(status_code=404, detail="Node not found") from exc
        except AmbiguousNodeID as exc:
            raise HTTPException(status_code=409, detail="Ambiguous typed ID") from exc
        except GraphUnavailable as exc:
            raise HTTPException(status_code=503, detail="Graph unavailable") from exc
        return NeighborhoodResponse(
            node=_node_response(node),
            neighbors=[
                NeighborResponse(
                    direction=neighbor.direction,
                    relationship=neighbor.relationship,
                    node=_node_response(neighbor.node),
                    sources=list(neighbor.sources),
                )
                for neighbor in adjacent
            ],
        )

    add_knowledge_routes(app, settings, authenticated_client)
    return app


app = create_app()
