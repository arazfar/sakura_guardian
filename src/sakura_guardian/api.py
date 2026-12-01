"""FastAPI read surface; client scope comes only from bearer verification."""

from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel

from .config import Settings
from .credentials import client_for_authorization
from .graph import Node
from .knowledge import add_knowledge_routes
from .me import add_me_route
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


def _node_response(node: Node) -> NodeResponse:
    return NodeResponse(id=node.id, type=node.type, name=node.name)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="Sakura Guardian", version="0.1.0")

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
    add_me_route(app, authenticated_client)
    return app


app = create_app()
