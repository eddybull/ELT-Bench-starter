"""Docker-backed rollout sandbox for real ELT-Bench tasks (Airbyte + dbt + Terraform)."""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import posixpath
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

from elt_bench_rl.config import SandboxConfig
from elt_bench_rl.grader.provenance import _connection_matches_schema, _paginated_get
from elt_bench_rl.sandbox.base import ExecResult, PathGuard, RolloutSandbox, truncate_output

logger = logging.getLogger(__name__)

CONTAINER_WORKDIR = "/workspace"
CONTAINER_HOME = "/tmp/home"


def _resolve_docker_bin() -> str:
    found = shutil.which("docker")
    if found:
        return found
    for candidate in (
        Path.home() / ".orbstack" / "bin" / "docker",
        Path("/usr/local/bin/docker"),
        Path("/opt/homebrew/bin/docker"),
    ):
        if candidate.is_file():
            return str(candidate)
    return "docker"


class DockerRolloutSandbox(RolloutSandbox):
    """Per-rollout Docker container with read-only ``/workspace`` and writable ``/workspace/elt``."""

    def __init__(self, config: SandboxConfig) -> None:
        super().__init__(config)
        self.workspace_root = CONTAINER_WORKDIR
        self.container_name: str | None = None
        self._database: str | None = None
        self._physical_schema: str | None = None
        self._docker_bin = _resolve_docker_bin()

    def _docker(self, args: list[str], *, check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self._docker_bin, *args],
            check=check,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

    def start(
        self,
        host_workspace: Path,
        rollout_id: str,
        *,
        database: str | None = None,
        physical_schema: str | None = None,
    ) -> None:
        if self.config.network_mode == "restricted_linux":
            raise RuntimeError(
                "SandboxConfig.network_mode='restricted_linux' is not implemented in "
                "DockerRolloutSandbox; use 'unrestricted' or apply external container firewalling."
            )
        resolved = host_workspace.resolve()
        elt_dir = resolved / "elt"
        elt_dir.mkdir(parents=True, exist_ok=True)
        self.host_workspace = resolved
        self.workspace_root = CONTAINER_WORKDIR
        self.guard = PathGuard(CONTAINER_WORKDIR)
        self._database = database
        self._physical_schema = physical_schema

        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in rollout_id)
        self.container_name = f"elt-rl-{safe_id}"

        # Ensure no stale container shares this name
        self._docker(["rm", "-f", self.container_name], check=False)

        uid, gid = os.getuid(), os.getgid()
        run_args = [
            "run",
            "-d",
            "--rm",
            "--name",
            self.container_name,
            "--network",
            self.config.docker_network,
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=512",
            "--user",
            f"{uid}:{gid}",
            "-e",
            f"HOME={CONTAINER_HOME}",
            "-e",
            "USER=agent",
            "-e",
            "CHECKPOINT_DISABLE=1",
            # Nested bind mount enforces kernel-level RO /workspace + RW /workspace/elt
            "-v",
            f"{resolved}:{CONTAINER_WORKDIR}:ro",
            "-v",
            f"{elt_dir}:{CONTAINER_WORKDIR}/elt:rw",
            "-w",
            CONTAINER_WORKDIR,
            self.config.docker_image,
            "sleep",
            "infinity",
        ]
        self._docker(run_args, check=True)

        # Ensure the rollout container can also reach `airbyte-abctl-control-plane`
        # even when Airbyte runs on a separate `kind` Docker network.
        self._connect_airbyte_network()

        # Register host uid/gid in /etc/passwd and prepare writable HOME for ~/.dbt
        self._docker(
            [
                "exec",
                "-u",
                "0",
                self.container_name,
                "sh",
                "-c",
                f"echo 'agent:x:{uid}:{gid}::{CONTAINER_HOME}:/bin/bash' >> /etc/passwd "
                f"&& (getent group {gid} >/dev/null || echo 'agent:x:{gid}:' >> /etc/group)",
            ],
            check=True,
        )
        self._docker(["exec", self.container_name, "mkdir", "-p", CONTAINER_HOME], check=True)

    def _connect_airbyte_network(self) -> None:
        if self.container_name is None:
            return
        try:
            proc = self._docker(
                [
                    "inspect",
                    "airbyte-abctl-control-plane",
                    "--format",
                    "{{range $k, $v := .NetworkSettings.Networks}}{{$k}}\n{{end}}",
                ],
                check=False,
                timeout=15,
            )
            if proc.returncode != 0:
                return
            for net in (line.strip() for line in proc.stdout.splitlines()):
                if net and net != self.config.docker_network:
                    self._docker(["network", "connect", net, self.container_name], check=False, timeout=15)
        except Exception as exc:
            logger.debug("Optional Airbyte network attach skipped: %s", exc)

    def _effective_timeout(self, timeout_sec: int | None) -> int:
        raw = timeout_sec if timeout_sec is not None else self.config.default_command_timeout_sec
        return max(1, min(int(raw), self.config.max_command_timeout_sec))

    def _docker_exec(
        self,
        cmd: list[str],
        *,
        cwd: str,
        timeout_sec: int,
        env_overrides: dict[str, str] | None = None,
    ) -> ExecResult:
        assert self.container_name is not None, "Docker container has not been started"
        docker_cmd = [self._docker_bin, "exec", "-w", cwd]
        for k, v in (env_overrides or {}).items():
            docker_cmd.extend(["-e", f"{k}={v}"])
        docker_cmd.append(self.container_name)
        # Enforce timeout *inside* the container via GNU timeout so hung commands
        # (e.g., check_job_status.py) are actually killed instead of orphaned.
        docker_cmd.extend(["/usr/bin/timeout", "-k", "5", str(timeout_sec), *cmd])

        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec + 15,
                check=False,
            )
            exit_code = int(proc.returncode)
            stdout, stderr = proc.stdout, proc.stderr
            if exit_code == 124 or (exit_code == 137 and (time.perf_counter() - t0) >= timeout_sec):
                timed_out = True
                exit_code = 124
                stderr += f"\n[TIMEOUT after {timeout_sec}s]"
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stderr += f"\n[TIMEOUT after {timeout_sec}s]"

        return ExecResult(
            exit_code=exit_code,
            stdout=truncate_output(stdout, self.config.max_output_chars),
            stderr=truncate_output(stderr, self.config.max_output_chars),
            timed_out=timed_out,
            duration_sec=time.perf_counter() - t0,
        )

    def exec_bash(self, command: str, timeout_sec: int | None = None) -> ExecResult:
        return self._docker_exec(
            ["/bin/bash", "-lc", command],
            cwd=CONTAINER_WORKDIR,
            timeout_sec=self._effective_timeout(timeout_sec),
        )

    def run_trusted_replay(
        self,
        command: list[str],
        cwd: str,
        timeout_sec: int = 300,
    ) -> ExecResult:
        return self._docker_exec(
            command,
            cwd=cwd,
            timeout_sec=timeout_sec,
            env_overrides={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": CONTAINER_HOME,
                "PYTHONNOUSERSITE": "1",
                "DBT_SEND_ANONYMOUS_USAGE_STATS": "false",
            },
        )

    def _airbyte_auth_headers(self) -> tuple[dict[str, str], str | None] | None:
        cred_path = self.config.airbyte_credential_path
        if cred_path is None or not cred_path.is_file():
            return None
        try:
            creds = json.loads(cred_path.read_text(encoding="utf-8"))
            user, pwd = creds.get("username"), creds.get("password")
            if not user or not pwd:
                return None
            workspace_id = str(creds.get("workspace_id") or "").strip() or None
            token = base64.b64encode(f"{user}:{pwd}".encode()).decode("ascii")
            return {"Authorization": f"Basic {token}", "Accept": "application/json"}, workspace_id
        except Exception as exc:
            logger.warning("Failed to load Airbyte credentials from %s: %s", cred_path, exc)
            return None

    def _discover_airbyte_api_resources(
        self,
        *,
        base_url: str,
        headers: dict[str, str],
        workspace_id: str | None,
    ) -> tuple[list[str], list[str], list[str]]:
        """Discover Airbyte connections/destinations/sources targeting this rollout schema.

        Catches resources created without Terraform (direct API calls), in nested
        subdirectories, or whose ``terraform.tfstate`` was deleted before submit.
        """
        if not self._physical_schema:
            return [], [], []
        ws_params: dict[str, str] = {"limit": "100"}
        if workspace_id:
            ws_params["workspaceIds"] = workspace_id
        try:
            destinations = _paginated_get(
                f"{base_url}/destinations", headers=headers, params=ws_params, timeout_sec=10.0
            )
            connections = _paginated_get(
                f"{base_url}/connections", headers=headers, params=ws_params, timeout_sec=10.0
            )
        except Exception as exc:
            logger.debug("Airbyte API resource discovery failed during cleanup: %s", exc)
            return [], [], []

        target_db = (self._database or "").strip().lower()
        target_schema = self._physical_schema.strip().lower()

        dest_schemas: dict[str, str] = {}
        matched_dest_ids: set[str] = set()
        for dest in destinations:
            did = str(dest.get("destinationId") or "").strip()
            cfg = dest.get("configuration")
            if not did or not isinstance(cfg, dict):
                continue
            dest_db = str(cfg.get("database") or cfg.get("catalog") or "").strip().lower()
            if target_db and dest_db != target_db:
                continue
            dschema = str(cfg.get("schema") or "").strip()
            dest_schemas[did] = dschema
            if dschema.lower() == target_schema:
                matched_dest_ids.add(did)

        matched_conn_ids: list[str] = []
        candidate_source_ids: set[str] = set()
        for conn in connections:
            did = str(conn.get("destinationId") or "").strip()
            cid = str(conn.get("connectionId") or "").strip()
            if not cid or did not in dest_schemas:
                continue
            if _connection_matches_schema(
                conn,
                dest_schema=dest_schemas[did],
                physical_schema=self._physical_schema,
            ):
                matched_conn_ids.append(cid)
                matched_dest_ids.add(did)
                sid = str(conn.get("sourceId") or "").strip()
                if sid:
                    candidate_source_ids.add(sid)

        # Only sweep API-discovered sources whose name explicitly carries this rollout's
        # unique schema id, so shared workspace sources (e.g. "Elt Snowflake") are never touched.
        matched_source_ids: list[str] = []
        if candidate_source_ids:
            try:
                sources = _paginated_get(
                    f"{base_url}/sources", headers=headers, params=ws_params, timeout_sec=10.0
                )
                for src in sources:
                    sid = str(src.get("sourceId") or "").strip()
                    sname = str(src.get("name") or "").lower()
                    if sid in candidate_source_ids and target_schema in sname:
                        matched_source_ids.append(sid)
            except Exception as exc:
                logger.debug("Airbyte API source discovery failed during cleanup: %s", exc)

        return matched_conn_ids, matched_source_ids, sorted(matched_dest_ids)

    def _cleanup_airbyte_resources(self) -> None:
        """Cancel active Airbyte sync jobs and tear down all rollout Airbyte resources."""
        if self.host_workspace is None:
            return

        connection_ids: list[str] = []
        source_ids: list[str] = []
        destination_ids: list[str] = []
        tf_dirs: list[Path] = []

        elt_dir = self.host_workspace / "elt"
        if elt_dir.is_dir():
            for tfstate_path in sorted(elt_dir.rglob("terraform.tfstate")):
                if not tfstate_path.is_file():
                    continue
                tf_dirs.append(tfstate_path.parent)
                try:
                    state: dict[str, Any] = json.loads(tfstate_path.read_text(encoding="utf-8"))
                    for res in state.get("resources", []):
                        rtype = str(res.get("type", ""))
                        for inst in res.get("instances", []):
                            attrs = inst.get("attributes") or {}
                            if rtype == "airbyte_connection" and attrs.get("connection_id"):
                                connection_ids.append(str(attrs["connection_id"]))
                            elif rtype.startswith("airbyte_source_") and attrs.get("source_id"):
                                source_ids.append(str(attrs["source_id"]))
                            elif rtype.startswith("airbyte_destination_") and attrs.get("destination_id"):
                                destination_ids.append(str(attrs["destination_id"]))
                except Exception as exc:
                    logger.warning("Could not parse %s for cleanup: %s", tfstate_path, exc)

        auth_info = self._airbyte_auth_headers()
        headers, workspace_id = auth_info if auth_info is not None else (None, None)
        base_url = self.config.airbyte_host_url.rstrip("/")

        # Also sweep Airbyte control plane directly for non-Terraform / moved-state resources
        if headers:
            api_cids, api_sids, api_dids = self._discover_airbyte_api_resources(
                base_url=base_url,
                headers=headers,
                workspace_id=workspace_id,
            )
            connection_ids = list(dict.fromkeys([*connection_ids, *api_cids]))
            source_ids = list(dict.fromkeys([*source_ids, *api_sids]))
            destination_ids = list(dict.fromkeys([*destination_ids, *api_dids]))

        if not (connection_ids or source_ids or destination_ids or tf_dirs):
            return

        # 1. Cancel any running/pending Airbyte jobs before dropping warehouse schemas
        if headers and connection_ids:
            for cid in connection_ids:
                for active_status in ("running", "pending"):
                    try:
                        resp = requests.get(
                            f"{base_url}/jobs",
                            params={"connectionId": cid, "status": active_status, "limit": "20"},
                            headers=headers,
                            timeout=10,
                        )
                        if resp.ok:
                            for job in resp.json().get("data", []):
                                job_id = job.get("jobId")
                                if job_id is not None:
                                    requests.delete(
                                        f"{base_url}/jobs/{job_id}", headers=headers, timeout=10
                                    )
                    except Exception as exc:
                        logger.debug(
                            "Airbyte job cancel (%s) best-effort failed for %s: %s",
                            active_status,
                            cid,
                            exc,
                        )

        # 2. Best-effort terraform destroy inside every discovered Terraform directory
        if self.container_name is not None:
            ws_root = self.host_workspace.resolve()
            for tf_dir in tf_dirs:
                try:
                    rel = tf_dir.resolve().relative_to(ws_root)
                    container_cwd = posixpath.join(CONTAINER_WORKDIR, *rel.parts)
                    self._docker_exec(
                        ["/usr/bin/terraform", "destroy", "-auto-approve", "-parallelism=1", "-no-color"],
                        cwd=container_cwd,
                        timeout_sec=90,
                    )
                except Exception as exc:
                    logger.debug("terraform destroy best-effort error in %s: %s", tf_dir, exc)

        # 3. API sweep for any connections/sources/destinations still lingering
        if headers:
            for endpoint, ids in (
                ("connections", connection_ids),
                ("sources", source_ids),
                ("destinations", destination_ids),
            ):
                for rid in ids:
                    with contextlib.suppress(Exception):
                        requests.delete(f"{base_url}/{endpoint}/{rid}", headers=headers, timeout=10)

    def close(self) -> None:
        try:
            self._cleanup_airbyte_resources()
        finally:
            if self.container_name is not None:
                try:
                    self._docker(["rm", "-f", self.container_name], check=False, timeout=30)
                finally:
                    self.container_name = None
