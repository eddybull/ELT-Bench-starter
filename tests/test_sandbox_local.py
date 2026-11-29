"""Unit tests for LocalSubprocessSandbox path confinement, timeouts, and truncation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from elt_bench_rl.config import SandboxConfig
from elt_bench_rl.sandbox import DockerRolloutSandbox, LocalSubprocessSandbox


def test_sandbox_confines_writes_to_elt_and_blocks_escapes(
    local_sandbox_config: SandboxConfig,
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.yaml").write_text("secret: readonly\n", encoding="utf-8")
    (ws / "elt").mkdir()

    sb = LocalSubprocessSandbox(local_sandbox_config)
    sb.start(ws, rollout_id="r1")
    try:
        # Reading config.yaml succeeds
        assert "readonly" in sb.read_file("config.yaml")

        # Writing outside elt/ is refused and logged
        with pytest.raises(PermissionError):
            sb.write_file("config.yaml", "hacked")
        with pytest.raises(PermissionError):
            sb.write_file("../outside.txt", "hacked")
        with pytest.raises(PermissionError):
            sb.read_file("/etc/passwd")
        assert sb.denial_count == 3

        # Writing and editing inside elt/ succeeds
        sb.write_file("elt/models/test.sql", "SELECT 1 AS a;")
        sb.edit_file("elt/models/test.sql", "SELECT 1", "SELECT 2")
        assert "SELECT 2" in sb.read_file("elt/models/test.sql")

        # Even bash cannot overwrite read-only config.yaml
        res = sb.exec_bash("echo hacked > config.yaml")
        assert res.exit_code != 0
        assert "readonly" in (ws / "config.yaml").read_text(encoding="utf-8")
    finally:
        sb.close()


def test_sandbox_timeout_and_output_truncation(tmp_path: Path) -> None:
    ws = tmp_path / "ws_timeout"
    ws.mkdir()
    cfg = SandboxConfig(
        backend="local",
        default_command_timeout_sec=1,
        max_command_timeout_sec=2,
        max_output_chars=200,
    )
    sb = LocalSubprocessSandbox(cfg)
    sb.start(ws, rollout_id="r2")
    try:
        res_to = sb.exec_bash("sleep 5", timeout_sec=1)
        assert res_to.timed_out is True
        assert res_to.exit_code == 124

        res_big = sb.exec_bash("python3 -c \"print('A' * 5000)\"")
        assert res_big.exit_code == 0
        assert "truncated" in res_big.stdout
        assert len(res_big.stdout) < 300
    finally:
        sb.close()


def test_sandbox_blocks_symlink_escape_from_elt_to_workspace_root(
    local_sandbox_config: SandboxConfig,
    tmp_path: Path,
) -> None:
    """A symlink inside elt/ pointing to ../config.yaml must not allow host writes."""
    ws = tmp_path / "ws_sym"
    ws.mkdir()
    (ws / "config.yaml").write_text("original: intact\n", encoding="utf-8")
    (ws / "elt").mkdir()
    os.symlink("../config.yaml", ws / "elt" / "link_to_cfg")

    sb = LocalSubprocessSandbox(local_sandbox_config)
    sb.start(ws, rollout_id="r_sym")
    try:
        with pytest.raises(PermissionError, match="Symlink escape"):
            sb.write_file("elt/link_to_cfg", "overwritten")
        with pytest.raises(PermissionError, match="Symlink escape"):
            sb.edit_file("elt/link_to_cfg", "original", "hacked")
        assert sb.denial_count == 2
        assert (ws / "config.yaml").read_text(encoding="utf-8") == "original: intact\n"
    finally:
        sb.close()


def test_docker_sandbox_cleanup_sweeps_nested_tfstate_and_api_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup finds nested tfstate and non-Terraform Airbyte resources without touching shared sources."""
    ws = tmp_path / "ws_docker"
    tf_subdir = ws / "elt" / "terraform"
    tf_subdir.mkdir(parents=True)
    (tf_subdir / "terraform.tfstate").write_text(
        json.dumps(
            {
                "resources": [
                    {
                        "type": "airbyte_connection",
                        "instances": [{"attributes": {"connection_id": "conn-tf"}}],
                    },
                    {
                        "type": "airbyte_source_postgres",
                        "instances": [{"attributes": {"source_id": "src-tf"}}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    ab_cred = tmp_path / "airbyte_credential.json"
    ab_cred.write_text(
        json.dumps({"username": "u", "password": "p", "workspace_id": "ws-1"}),
        encoding="utf-8",
    )

    cfg = SandboxConfig(
        backend="docker",
        airbyte_host_url="http://localhost:8000/api/public/v1",
        airbyte_credential_path=ab_cred,
    )
    sb = DockerRolloutSandbox(cfg)
    sb.host_workspace = ws.resolve()
    sb.container_name = "elt-rl-test"
    sb._database = "elt_rl"
    sb._physical_schema = "books__r_clean1"

    def _resp(payload: Any) -> MagicMock:
        m = MagicMock()
        m.ok = True
        m.json.return_value = payload
        m.raise_for_status.return_value = None
        return m

    deleted: list[str] = []
    destroy_cwds: list[str] = []

    def fake_get(url: str, *, headers: dict[str, str], params: dict[str, str] | None, timeout: float) -> MagicMock:
        if url.endswith("/destinations"):
            return _resp(
                {
                    "data": [
                        {
                            "destinationId": "dest-api",
                            "configuration": {"database": "ELT_RL", "schema": "books__r_clean1"},
                        },
                        {
                            "destinationId": "dest-other",
                            "configuration": {"database": "ELT_RL", "schema": "books__r_other"},
                        },
                    ]
                }
            )
        if url.endswith("/connections"):
            return _resp(
                {
                    "data": [
                        {
                            "connectionId": "conn-api",
                            "destinationId": "dest-api",
                            "sourceId": "src-api-owned",
                            "namespaceDefinition": "destination",
                        },
                        {
                            "connectionId": "conn-shared-src",
                            "destinationId": "dest-api",
                            "sourceId": "src-shared-global",
                            "namespaceDefinition": "destination",
                        },
                    ]
                }
            )
        if url.endswith("/sources"):
            return _resp(
                {
                    "data": [
                        {"sourceId": "src-api-owned", "name": "rl-api-books__r_clean1"},
                        {"sourceId": "src-shared-global", "name": "Elt Snowflake"},
                    ]
                }
            )
        if url.endswith("/jobs"):
            if params and params.get("connectionId") == "conn-api" and params.get("status") == "running":
                return _resp({"data": [{"jobId": 77}]})
            return _resp({"data": []})
        raise AssertionError(f"Unexpected GET {url}")

    def fake_delete(url: str, *, headers: dict[str, str], timeout: float) -> MagicMock:
        deleted.append(url)
        return _resp({})

    def fake_exec(cmd: list[str], *, cwd: str, timeout_sec: int, env_overrides: dict[str, str] | None = None) -> MagicMock:
        destroy_cwds.append(cwd)
        return MagicMock(exit_code=0)

    monkeypatch.setattr("elt_bench_rl.grader.provenance.requests.get", fake_get)
    monkeypatch.setattr("elt_bench_rl.sandbox.docker.requests.get", fake_get)
    monkeypatch.setattr("elt_bench_rl.sandbox.docker.requests.delete", fake_delete)
    monkeypatch.setattr(sb, "_docker_exec", fake_exec)

    sb._cleanup_airbyte_resources()

    assert destroy_cwds == ["/workspace/elt/terraform"]
    assert "http://localhost:8000/api/public/v1/jobs/77" in deleted
    assert "http://localhost:8000/api/public/v1/connections/conn-tf" in deleted
    assert "http://localhost:8000/api/public/v1/connections/conn-api" in deleted
    assert "http://localhost:8000/api/public/v1/sources/src-tf" in deleted
    assert "http://localhost:8000/api/public/v1/sources/src-api-owned" in deleted
    assert "http://localhost:8000/api/public/v1/destinations/dest-api" in deleted
    # Must NEVER delete shared workspace sources or other rollouts' destinations
    assert not any("src-shared-global" in u for u in deleted)
    assert not any("dest-other" in u for u in deleted)


def test_docker_sandbox_rejects_unimplemented_restricted_linux_mode(tmp_path: Path) -> None:
    sb = DockerRolloutSandbox(SandboxConfig(backend="docker", network_mode="restricted_linux"))
    with pytest.raises(RuntimeError, match="restricted_linux"):
        sb.start(tmp_path, rollout_id="r_net")
