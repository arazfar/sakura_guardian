"""Operator-owned paths and the closed client allowlist."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CLIENT_NAMES = ("acme", "harbor")
DATA_DIR_ENV = "SAKURA_DATA_DIR"


class UnknownClientError(ValueError):
    """Raised when an operator selects a client outside the allowlist."""


@dataclass(frozen=True)
class ClientPaths:
    name: str
    source_dir: Path  # project briefs (JSON) -> the project graph
    database_path: Path
    documents_dir: Path  # documents (Markdown) -> the knowledge base
    knowledge_path: Path


@dataclass(frozen=True)
class Settings:
    """Resolve every client path from one operator-controlled data directory."""

    data_dir: Path

    @classmethod
    def from_env(cls, data_dir: Path | None = None) -> "Settings":
        if data_dir is None:
            configured = os.environ.get(DATA_DIR_ENV)
            data_dir = (
                Path(configured).expanduser()
                if configured
                else Path.home() / ".local" / "share" / "sakura-guardian"
            )
        return cls(data_dir=data_dir.absolute())

    @property
    def credentials_path(self) -> Path:
        return self.data_dir / "credentials.json"

    def client(self, name: str) -> ClientPaths:
        if name not in CLIENT_NAMES:
            raise UnknownClientError(f"Unknown client: {name}")
        return ClientPaths(
            name=name,
            source_dir=self.data_dir / "sources" / name,
            database_path=self.data_dir / "databases" / f"{name}.sqlite3",
            documents_dir=self.data_dir / "documents" / name,
            knowledge_path=self.data_dir / "knowledge" / f"{name}.sqlite",
        )
