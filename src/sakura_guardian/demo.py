"""Deterministic input briefs for the local Acme and Harbor demonstration."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from kb.embedder import Embedder, get_embedder
from kb.ingest import ingest

from .config import CLIENT_NAMES, DEMO_CORPUS_ROOT, Settings
from .credentials import create_credentials
from .importer import rebuild_client
from .knowledge import knowledge_dir


class DemoSeedError(RuntimeError):
    """Seeding would overwrite an edited brief or follow a symlink."""


class DemoRunError(RuntimeError):
    """The isolated demo cannot acquire its requested loopback port."""


def _brief(project_id: str, project: str, owner_id: str, owner: str) -> bytes:
    return (
        json.dumps(
            {
                "project": {"id": project_id, "name": project},
                "owner": {"id": owner_id, "name": owner},
            },
            indent=2,
        )
        + "\n"
    ).encode("utf-8")


DEMO_FILES: dict[str, dict[str, bytes]] = {
    "acme": {
        "atlas.json": _brief("p-17", "Atlas", "u-1", "Mira Chen"),
        "acme-beacon.json": _brief("p-88", "Acme Beacon", "u-1", "Mira Chen"),
    },
    "harbor": {
        "atlas.json": _brief("p-17", "Atlas", "u-1", "Noah Reed"),
        "harbor-only.json": _brief(
            "p-70", "Harbor Only", "u-70", "Harbor Reviewer"
        ),
    },
}


def _write_if_unchanged(path: Path, contents: bytes) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise DemoSeedError(f"Refusing to seed through a symlink: {path}")
    if path.exists():
        if path.read_bytes() == contents:
            return
        raise DemoSeedError(f"Refusing to overwrite an edited demo brief: {path}")

    descriptor, temporary_name = tempfile.mkstemp(prefix=".seed-", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            output.write(contents)
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def seed_demo(settings: Settings) -> None:
    """Create fixed, separate client folders outside the code source tree."""

    for client_name in CLIENT_NAMES:
        source_dir = settings.client(client_name).source_dir
        if source_dir.is_symlink():
            raise DemoSeedError(f"Refusing to seed a symlinked folder: {source_dir}")
        source_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        for filename, contents in DEMO_FILES[client_name].items():
            _write_if_unchanged(source_dir / filename, contents)

        documents_dir = settings.client(client_name).documents_dir
        if documents_dir.is_symlink():
            raise DemoSeedError(f"Refusing to seed a symlinked folder: {documents_dir}")
        documents_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        corpus_dir = DEMO_CORPUS_ROOT / client_name
        for packaged_file in sorted(corpus_dir.rglob("*.md")):
            relative_path = packaged_file.relative_to(corpus_dir)
            destination = documents_dir / relative_path
            parent = destination.parent
            while parent != documents_dir:
                if parent.is_symlink():
                    raise DemoSeedError(f"Refusing to seed through a symlink: {parent}")
                parent = parent.parent
            destination.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            _write_if_unchanged(destination, packaged_file.read_bytes())


def build_demo_knowledge(settings: Settings, embedder: Embedder | None = None) -> None:
    """Build each client's document graph from only its own seeded folder."""
    embedder = embedder or get_embedder()
    for client_name in CLIENT_NAMES:
        ingest(
            settings.client(client_name).documents_dir,
            knowledge_dir(settings),
            embedder,
        )


@contextmanager
def isolated_demo_settings() -> Iterator[Settings]:
    """Build fresh graphs in a private root unrelated to operator settings."""

    with tempfile.TemporaryDirectory(prefix="sakura-guardian-demo-") as root:
        root_path = Path(root)
        root_path.chmod(0o700)
        settings = Settings(root_path)
        create_credentials(settings.credentials_path)
        seed_demo(settings)
        for client_name in CLIENT_NAMES:
            rebuild_client(settings.client(client_name))
        build_demo_knowledge(settings)
        yield settings
