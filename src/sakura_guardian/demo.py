"""Deterministic input briefs and documents for the local Acme and Harbor demonstration."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .config import CLIENT_NAMES, Settings


# Sample documents, one folder per client, shipped inside the package.
DEMO_DOCUMENTS = Path(__file__).with_name("demo_documents")


class DemoSeedError(RuntimeError):
    """Seeding would overwrite an edited demo file or follow a symlink."""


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
        raise DemoSeedError(f"Refusing to overwrite an edited demo file: {path}")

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
        samples = DEMO_DOCUMENTS / client_name
        for sample in sorted(samples.rglob("*.md")):
            target = documents_dir / sample.relative_to(samples)
            target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            _write_if_unchanged(target, sample.read_bytes())
