"""Operator-only CLI. End users only use the HTTP read API."""

from __future__ import annotations

import argparse
import errno
import os
import socket
import sqlite3
from pathlib import Path
from collections.abc import Sequence

import uvicorn

from .api import create_app
from .config import CLIENT_NAMES, Settings, UnknownClientError
from .credentials import CredentialError, create_credentials, token_for_client
from .demo import DemoRunError, DemoSeedError, isolated_demo_settings, seed_demo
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

    demo = commands.add_parser("demo", help="Seed or run the isolated demo")
    demo_commands = demo.add_subparsers(dest="demo_command", required=True)
    demo_commands.add_parser("seed", help="Seed the operator's demo folders")
    demo_run = demo_commands.add_parser(
        "run", help="Build and serve a fresh private 90-second demo"
    )
    demo_run.add_argument("--port", type=int, default=8000)

    build = commands.add_parser("build", help="Rebuild exactly one client's graph")
    build.add_argument("client", choices=CLIENT_NAMES)

    serve = commands.add_parser("serve", help="Serve loopback-only HTTP reads")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _run_demo(port: int) -> int:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", port))
        listener.listen()
    except OSError as exc:
        listener.close()
        if exc.errno == errno.EADDRINUSE:
            raise DemoRunError(
                f"Demo port {port} is already in use. Stop that process or "
                "select another with --port."
            ) from exc
        raise

    if not os.environ.get("AIAND_API_KEY", "").strip():
        listener.close()
        raise DemoRunError(
            "Set AIAND_API_KEY before starting the demo so grounded answers "
            "can be generated with ai&."
        )

    try:
        with isolated_demo_settings() as settings:
            actual_port = listener.getsockname()[1]
            config = uvicorn.Config(
                create_app(settings, demo_mode=True),
                host="127.0.0.1",
                port=actual_port,
                log_level="warning",
                access_log=False,
                proxy_headers=False,
            )
            server = uvicorn.Server(config)
            print(f"Open the demo: http://127.0.0.1:{actual_port}", flush=True)
            print("Ctrl+C stops the demo and removes its temporary data.")
            server.run(sockets=[listener])
        return 0
    finally:
        listener.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo" and args.demo_command == "run":
            return _run_demo(args.port)

        settings = Settings.from_env(args.data_dir)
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
        DemoRunError,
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
