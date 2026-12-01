from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sakura_guardian.api import create_app
from sakura_guardian.config import ClientPaths, Settings
from sakura_guardian.credentials import create_credentials
from sakura_guardian.demo import seed_demo
from sakura_guardian.importer import rebuild_client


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


@pytest.fixture
def harness(tmp_path: Path):
    settings = Settings(tmp_path / "runtime")
    tokens = create_credentials(settings.credentials_path)
    seed_demo(settings)
    rebuild_client(settings.client("acme"))
    rebuild_client(settings.client("harbor"))
    with TestClient(create_app(settings)) as http:
        yield Harness(settings=settings, tokens=tokens, http=http)
