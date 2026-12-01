"""GET /me: the client a bearer token is bound to, so a page can say whose knowledge it shows."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, FastAPI, Response
from pydantic import BaseModel

from .synthesizer import llm_config


class MeResponse(BaseModel):
    client: str
    answer: bool  # whether the server also writes answers (the ai& API is configured)


def add_me_route(app: FastAPI, authenticated_client: Callable[..., str]) -> None:
    """Register ``GET /me``; the client comes only from ``authenticated_client``."""

    @app.get("/me", response_model=MeResponse)
    def me(response: Response, client: str = Depends(authenticated_client)) -> MeResponse:
        response.headers["Cache-Control"] = "no-store"
        return MeResponse(client=client, answer=llm_config() is not None)
