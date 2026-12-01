"""Operator credential generation and per-request bearer verification."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import tempfile
from pathlib import Path

from .config import CLIENT_NAMES


class CredentialError(RuntimeError):
    """The operator credential file is missing or invalid."""


def create_credentials(path: Path, *, force: bool = False) -> dict[str, str]:
    """Generate distinct random tokens and store the operator mapping locally."""

    if path.exists() and not force:
        raise CredentialError(
            "Credentials already exist; use --force only if replacing them is intended"
        )
    raw_tokens: dict[str, str] = {}
    while len(raw_tokens) < len(CLIENT_NAMES):
        token = secrets.token_urlsafe(32)
        if token not in raw_tokens.values():
            raw_tokens[CLIENT_NAMES[len(raw_tokens)]] = token

    # Keys are credentials, values are the sole client each credential scopes.
    mapping = {token: client for client, token in raw_tokens.items()}
    document = {"version": 1, "credentials": mapping}
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".credentials-", dir=path.parent
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(document, output, sort_keys=True)
            output.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return raw_tokens


def _load_mapping(path: Path) -> dict[str, str]:
    if path.is_symlink():
        raise CredentialError("Credential file must not be a symlink")
    no_follow = getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, os.O_RDONLY | no_follow)
        with os.fdopen(descriptor, "r", encoding="utf-8") as source:
            document = json.load(source)
    except (OSError, ValueError) as exc:
        raise CredentialError("Credential file cannot be loaded") from exc

    if (
        not isinstance(document, dict)
        or document.get("version") != 1
        or not isinstance(document.get("credentials"), dict)
    ):
        raise CredentialError("Credential file has an invalid format")
    mapping = document["credentials"]
    if not mapping:
        raise CredentialError("Credential file has no credentials")

    clients_seen: set[str] = set()
    for token, client in mapping.items():
        if (
            not isinstance(token, str)
            or not token
            or not isinstance(client, str)
            or client not in CLIENT_NAMES
            or client in clients_seen
        ):
            raise CredentialError("Credential file has an invalid mapping")
        clients_seen.add(client)
    return mapping


def client_for_authorization(authorization: str | None, path: Path) -> str | None:
    """Return scope from the verified bearer token, and from nothing else."""

    if authorization is None:
        return None
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        return None
    supplied = parts[1]
    try:
        mapping = _load_mapping(path)
    except CredentialError:
        return None

    matches: list[str] = []
    for token, client in mapping.items():
        if hmac.compare_digest(supplied, token):
            matches.append(client)
    return matches[0] if len(matches) == 1 else None


def token_for_client(path: Path, client: str) -> str:
    """Operator-only helper used to copy a generated token into a shell var."""

    mapping = _load_mapping(path)
    matches = [token for token, scope in mapping.items() if scope == client]
    if len(matches) != 1:
        raise CredentialError("The client does not have exactly one credential")
    return matches[0]
