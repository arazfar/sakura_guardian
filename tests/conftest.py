from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kb.embedder import HashEmbedder
from sakura_guardian.api import create_app
from sakura_guardian.config import CLIENT_NAMES, ClientPaths, Settings
from sakura_guardian.credentials import create_credentials
from sakura_guardian.demo import seed_demo
from sakura_guardian.importer import rebuild_client, rebuild_knowledge


@dataclass
class Harness:
    settings: Settings
    tokens: dict[str, str] = field(repr=False)
    http: TestClient

    def client(self, name: str) -> ClientPaths:
        return self.settings.client(name)

    def headers(self, name: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.tokens[name]}"}

    def get(self, name: str, url: str, **kwargs):
        headers = dict(kwargs.pop("headers", {}))
        headers.update(self.headers(name))
        return self.http.get(url, headers=headers, **kwargs)

    def post(self, name: str, url: str, **kwargs):
        headers = dict(kwargs.pop("headers", {}))
        headers.update(self.headers(name))
        return self.http.post(url, headers=headers, **kwargs)


@pytest.fixture(autouse=True)
def _no_inherited_aiand_settings(monkeypatch: pytest.MonkeyPatch):
    """A developer's shell may carry real ai& settings: no test sees them unless it sets its own."""
    for name in ("AIAND_BASE_URL", "AIAND_API_KEY", "AIAND_MODEL", "AIAND_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Away from the repository folder: a developer's real .env must not reach a test either.
    monkeypatch.chdir(tmp_path)
    settings = Settings(tmp_path / "runtime")
    tokens = create_credentials(settings.credentials_path)
    seed_demo(settings)
    rebuild_client(settings.client("acme"))
    rebuild_client(settings.client("harbor"))
    with TestClient(create_app(settings)) as http:
        yield Harness(settings=settings, tokens=tokens, http=http)


@pytest.fixture
def hash_backend(monkeypatch: pytest.MonkeyPatch):
    """The server asks ``get_embedder()`` for its embedder: make that the HashEmbedder."""
    monkeypatch.setenv("EMBED_BACKEND", "hash")


@pytest.fixture
def knowledge(harness: Harness, hash_backend):
    """The API harness, with each client's knowledge base built from its own seeded documents."""
    for client in CLIENT_NAMES:
        rebuild_knowledge(harness.client(client), HashEmbedder())
    return harness


class StandInLLM:
    """A tiny OpenAI-compatible chat-completions server: the ai& API for tests.

    The assistant message it returns is ``reply`` rendered as JSON text, or
    ``raw`` when a test wants the model to answer with something else (a code
    fence, prose, a refusal). ``status`` makes it fail like an unhappy API.
    Every request is kept in ``requests``, for assertions about what left the
    server and reached the model.
    """

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.reply: dict = {"answer": "", "cautions": [], "cites": []}
        self.raw: str | None = None
        self.status: int = 200
        self._server: ThreadingHTTPServer | None = None

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.standin = self
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        standin = self.server.standin
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"null")
        standin.requests.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "payload": payload}
        )
        content = (
            standin.raw if standin.raw is not None else json.dumps(standin.reply, ensure_ascii=False)
        )
        if payload.get("stream"):
            self._stream_reply(standin, payload, content)
        else:
            self._whole_reply(standin, content)

    def _whole_reply(self, standin, content: str) -> None:
        completion = {
            "id": "standin",
            "object": "chat.completion",
            "created": 0,
            "model": "stand-in",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            ],
        }
        body = json.dumps(completion).encode("utf-8")
        self.send_response(standin.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream_reply(self, standin, payload, content: str) -> None:
        # Answer in small pieces, so tests see the answer grow across chunk boundaries.
        pieces = [content[place : place + 20] for place in range(0, len(content), 20)] or [""]
        self.send_response(standin.status)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()  # no Content-Length: the closed connection ends the stream
        for piece in pieces:
            chunk = {
                "id": "standin",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": payload.get("model", "stand-in"),
                "choices": [{"index": 0, "finish_reason": None, "delta": {"content": piece}}],
            }
            self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format, *args) -> None:  # keep the test output quiet
        pass


@pytest.fixture
def answers(knowledge: Harness, monkeypatch: pytest.MonkeyPatch):
    """The knowledge harness with the answer feature on, served by a stand-in ai& API."""
    server = StandInLLM()
    server.start()
    monkeypatch.setenv("AIAND_BASE_URL", server.base_url)
    monkeypatch.setenv("AIAND_API_KEY", "test-key-000")
    monkeypatch.setenv("AIAND_MODEL", "stand-in-model")
    yield server
    server.stop()
