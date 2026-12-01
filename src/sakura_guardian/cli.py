"""Operator-only CLI. End users only use the HTTP read API."""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from collections.abc import Sequence

import uvicorn

from .api import create_app
from .config import CLIENT_NAMES, Settings
from .credentials import CredentialError, create_credentials, token_for_client
from .demo import DemoSeedError, seed_demo
from .extraction import ExtractionError
from .importer import rebuild_client, rebuild_knowledge
from .source import SourceReadError
from .synthesizer import llm_config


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

    demo = commands.add_parser("demo", help="Seed or start the local demo")
    demo_commands = demo.add_subparsers(dest="demo_command", required=True)
    demo_commands.add_parser("seed", help="Place the demo briefs and documents")
    start = demo_commands.add_parser(
        "start", help="Seed, build both clients, print the tokens, then serve"
    )
    start.add_argument("--port", type=int, default=8000)

    build = commands.add_parser(
        "build", help="Rebuild exactly one client's graph and knowledge base"
    )
    build.add_argument("client", choices=CLIENT_NAMES)

    serve = commands.add_parser("serve", help="Serve loopback-only HTTP reads")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _build(settings: Settings, client_name: str) -> str:
    """Rebuild one client's project graph and knowledge base; say what was built."""

    client = settings.client(client_name)
    graph = rebuild_client(client)
    documents, passages = rebuild_knowledge(client)
    source_count = sum(len(sources) for sources in graph.edges.values())
    return (
        f"Built {client_name}: {len(graph.nodes)} nodes, "
        f"{len(graph.edges)} edges, {source_count} edge sources; "
        f"{documents} documents, {passages} passages"
    )


def _serve(settings: Settings, port: int) -> None:
    # INFO from the app's loggers reaches the console: e.g. how long each written answer took.
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        create_app(settings),
        host="127.0.0.1",
        port=port,
        proxy_headers=False,
    )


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
            print("Seeded Acme and Harbor demo briefs and documents")
            if args.demo_command == "seed":
                return 0
            if not settings.credentials_path.exists():
                create_credentials(settings.credentials_path)
            for client in CLIENT_NAMES:
                print(_build(settings, client))
            print(f"\nOpen http://127.0.0.1:{args.port}/ and paste one of these tokens:")
            config = llm_config()
            if config is not None:
                print(f"Answer synthesis: on, model {config.model} via the ai& API")
            else:
                print("Answer synthesis: off; set AIAND_API_KEY to turn it on")
            for client in CLIENT_NAMES:
                token = token_for_client(settings.credentials_path, client)
                print(f"{client}: {token}", flush=True)
            _serve(settings, args.port)
            return 0

        if args.command == "build":
            print(_build(settings, args.client))
            return 0

        if args.command == "serve":
            _serve(settings, args.port)
            return 0
    except (
        CredentialError,
        DemoSeedError,
        ExtractionError,
        OSError,
        SourceReadError,
        ValueError,  # a document with bad front-matter, an unknown client or embedder
        sqlite3.Error,
    ) as exc:
        parser.exit(1, f"error: {exc}\n")

    return 1


def run() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    run()
