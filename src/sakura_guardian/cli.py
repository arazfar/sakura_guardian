"""Operator-only CLI. End users only use the HTTP read API."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from collections.abc import Sequence

import uvicorn

from .api import create_app
from .config import CLIENT_NAMES, Settings, UnknownClientError
from .credentials import CredentialError, create_credentials, token_for_client
from .demo import DemoSeedError, seed_demo
from .extraction import ExtractionError
from .importer import rebuild_client
from .source import SourceReadError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sakura-guardian")
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Operator data root (defaults to SAKURA_DATA_DIR or ~/.local/share)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    credentials = commands.add_parser("credentials", help="Manage demo credentials")
    credential_commands = credentials.add_subparsers(
        dest="credential_command", required=True
    )
    create = credential_commands.add_parser("create", help="Generate random tokens")
    create.add_argument("--force", action="store_true", help="Replace existing tokens")
    create.add_argument("--quiet", action="store_true", help="Do not print tokens")
    show = credential_commands.add_parser("show", help="Print one operator token")
    show.add_argument("client", choices=CLIENT_NAMES)

    demo = commands.add_parser("demo", help="Seed deterministic local demo briefs")
    demo.add_subparsers(dest="demo_command", required=True).add_parser("seed")

    build = commands.add_parser("build", help="Rebuild exactly one client's graph")
    build.add_argument("client", choices=CLIENT_NAMES)

    serve = commands.add_parser("serve", help="Serve loopback-only HTTP reads")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env(args.data_dir)

    try:
        if args.command == "credentials":
            if args.credential_command == "create":
                tokens = create_credentials(
                    settings.credentials_path, force=args.force
                )
                if not args.quiet:
                    for client, token in tokens.items():
                        print(f"{client}: {token}")
            else:
                print(token_for_client(settings.credentials_path, args.client))
            return 0

        if args.command == "demo":
            seed_demo(settings)
            print("Seeded Acme and Harbor demo briefs")
            return 0

        if args.command == "build":
            graph = rebuild_client(settings.client(args.client))
            source_count = sum(len(sources) for sources in graph.edges.values())
            print(
                f"Built {args.client}: {len(graph.nodes)} nodes, "
                f"{len(graph.edges)} edges, {source_count} edge sources"
            )
            return 0

        if args.command == "serve":
            uvicorn.run(
                create_app(settings),
                host="127.0.0.1",
                port=args.port,
                proxy_headers=False,
            )
            return 0
    except (
        CredentialError,
        DemoSeedError,
        ExtractionError,
        OSError,
        SourceReadError,
        UnknownClientError,
        sqlite3.Error,
    ) as exc:
        parser.exit(1, f"error: {exc}\n")

    return 1


def run() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    run()
