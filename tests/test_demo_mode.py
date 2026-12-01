from __future__ import annotations

import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sakura_guardian import cli
from sakura_guardian.api import create_app


@pytest.fixture(autouse=True)
def hash_embedding_backend(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "hash")
    monkeypatch.setenv("AIAND_API_KEY", "demo-test-key")


def test_demo_session_identities_work_only_with_matching_graph_reads(harness):
    with TestClient(create_app(harness.settings, demo_mode=True)) as demo:
        index = demo.get("/")
        assert index.status_code == 200
        assert 'data-demo="true"' in index.text

        assert demo.post(
            "/demo/session", json={"workspace": "other"}
        ).status_code == 422
        for workspace, owner in (("acme", "Mira Chen"), ("harbor", "Noah Reed")):
            session_response = demo.post(
                "/demo/session", json={"workspace": workspace}
            )
            assert session_response.status_code == 200
            assert session_response.headers["cache-control"] == "no-store"
            session = session_response.json()
            assert session["workspace"] == workspace
            assert session["label"] == workspace.title()
            headers = {"Authorization": f"Bearer {session['token']}"}
            atlas = demo.get("/nodes/p-17/neighbors", headers=headers)
            assert atlas.status_code == 200
            assert atlas.json()["neighbors"][0]["node"]["name"] == owner
            assert atlas.json()["neighbors"][0]["sources"] == ["atlas.json"]


def test_demo_run_is_fresh_isolated_and_repeatable(monkeypatch, tmp_path, capsys):
    operator_root = tmp_path / "configured-operator-root"
    monkeypatch.setenv("SAKURA_DATA_DIR", str(operator_root))
    original_create_app = cli.create_app
    roots: list[Path] = []
    issued_tokens: list[str] = []

    def capture_settings(settings, demo_mode=False):
        assert demo_mode is True
        roots.append(settings.data_dir)
        assert settings.data_dir != operator_root
        assert settings.data_dir.stat().st_mode & 0o777 == 0o700
        return original_create_app(settings, demo_mode=demo_mode)

    class ImmediateServer:
        def __init__(self, config):
            self.config = config

        def run(self, sockets):
            assert self.config.access_log is False
            assert self.config.log_level == "warning"
            with TestClient(self.config.app) as http:
                response = http.post(
                    "/demo/session", json={"workspace": "acme"}
                )
                assert response.status_code == 200
                token = response.json()["token"]
                issued_tokens.append(token)
                atlas = http.get(
                    "/nodes/p-17/neighbors",
                    headers={"Authorization": f"Bearer {token}"},
                )
                assert atlas.json()["neighbors"][0]["node"]["name"] == "Mira Chen"
                knowledge = http.get(
                    "/knowledge/search",
                    params={"q": "架空商事案件の納期は？", "role": "営業", "k": 16},
                    headers={"Authorization": f"Bearer {token}"},
                )
                assert knowledge.status_code == 200
                assert {
                    "EML-20261118-01",
                    "MIN-20261110-01",
                } <= {hit["doc_id"] for hit in knowledge.json()["results"]}

    monkeypatch.setattr(cli, "create_app", capture_settings)
    monkeypatch.setattr(cli.uvicorn, "Server", ImmediateServer)

    for _ in range(2):
        assert cli.main([
            "--data-dir", str(operator_root), "demo", "run", "--port", "0"
        ]) == 0
        output = capsys.readouterr()
        assert output.out.count("http://127.0.0.1:") == 1
        assert output.err == ""

    assert len(roots) == 2
    assert roots[0] != roots[1]
    assert all(not root.exists() for root in roots)
    assert not operator_root.exists()
    assert len(set(issued_tokens)) == 2


def test_demo_run_requires_a_server_side_answer_key(monkeypatch, capsys):
    monkeypatch.delenv("AIAND_API_KEY")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["demo", "run", "--port", "0"])

    assert exit_info.value.code == 1
    output = capsys.readouterr()
    assert "AIAND_API_KEY" in output.err
    assert "http://127.0.0.1:" not in output.out


def test_demo_run_reports_an_occupied_port_and_prints_no_url(capsys):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        with pytest.raises(SystemExit) as exit_info:
            cli.main(["demo", "run", "--port", str(port)])

    assert exit_info.value.code == 1
    output = capsys.readouterr()
    assert f"Demo port {port} is already in use" in output.err
    assert "--port" in output.err
    assert "http://127.0.0.1:" not in output.out
