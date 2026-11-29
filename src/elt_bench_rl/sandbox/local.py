"""Credential-free local subprocess sandbox for offline integration tests."""

from __future__ import annotations

import contextlib
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

from elt_bench_rl.config import SandboxConfig
from elt_bench_rl.sandbox.base import ExecResult, PathGuard, RolloutSandbox, truncate_output

_BLOCKED_ENV_PREFIXES: tuple[str, ...] = (
    "TINKER_",
    "ELT_",
    "SNOWFLAKE_",
    "DATABRICKS_",
    "REDSHIFT_",
    "AIRBYTE_",
    "AWS_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_",
    "HF_",
    "HUGGING_FACE_",
    "WANDB_",
)
_BLOCKED_ENV_SUBSTRINGS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "PASSWORD",
    "ACCESS_KEY",
    "TOKEN",
    "CREDENTIALS",
)


def _sanitized_env() -> dict[str, str]:
    """Copy host env while stripping API keys and warehouse/cloud credentials."""
    clean: dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if upper.startswith(_BLOCKED_ENV_PREFIXES):
            continue
        if any(substr in upper for substr in _BLOCKED_ENV_SUBSTRINGS):
            continue
        clean[key] = val
    return clean


class LocalSubprocessSandbox(RolloutSandbox):
    """Host-temp-directory subprocess sandbox requiring zero Docker or Airbyte."""

    def __init__(self, config: SandboxConfig) -> None:
        super().__init__(config)
        self.workspace_root = "/workspace"
        self._readonly_files: list[Path] = []

    def start(
        self,
        host_workspace: Path,
        rollout_id: str,
        *,
        database: str | None = None,
        physical_schema: str | None = None,
    ) -> None:
        del rollout_id, database, physical_schema
        resolved = host_workspace.resolve()
        self.host_workspace = resolved
        self.workspace_root = str(resolved)
        self.guard = PathGuard(self.workspace_root)
        (resolved / "elt").mkdir(parents=True, exist_ok=True)

        # Make non-elt task spec files read-only so even bash cannot edit config.yaml
        self._readonly_files = []
        elt_dir = (resolved / "elt").resolve()
        for item in resolved.rglob("*"):
            if item.resolve() == elt_dir or elt_dir in item.resolve().parents:
                continue
            if item.is_file():
                mode = item.stat().st_mode
                item.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
                self._readonly_files.append(item)

    def _effective_timeout(self, timeout_sec: int | None) -> int:
        raw = timeout_sec if timeout_sec is not None else self.config.default_command_timeout_sec
        return max(1, min(int(raw), self.config.max_command_timeout_sec))

    def _run_process(
        self,
        cmd: list[str],
        *,
        cwd: str,
        timeout_sec: int,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
            exit_code = int(proc.returncode or 0)
        except subprocess.TimeoutExpired:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
            exit_code = 124
            stderr = (stderr or "") + f"\n[TIMEOUT after {timeout_sec}s]"

        return ExecResult(
            exit_code=exit_code,
            stdout=truncate_output(stdout or "", self.config.max_output_chars),
            stderr=truncate_output(stderr or "", self.config.max_output_chars),
            timed_out=timed_out,
            duration_sec=time.perf_counter() - t0,
        )

    def exec_bash(self, command: str, timeout_sec: int | None = None) -> ExecResult:
        assert self.host_workspace is not None, "Sandbox has not been started"
        env = _sanitized_env()
        py_bin = str(Path(sys.executable).resolve().parent)
        env["PATH"] = f"{py_bin}:{env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}"
        return self._run_process(
            ["/bin/bash", "-c", command],
            cwd=str(self.host_workspace),
            timeout_sec=self._effective_timeout(timeout_sec),
            env=env,
        )

    @property
    def dbt_executable(self) -> str:
        candidate = Path(sys.executable).resolve().parent / "dbt"
        return str(candidate) if candidate.is_file() else "dbt"

    @property
    def default_dbt_profiles_dir(self) -> str:
        return str(Path.home() / ".dbt")

    def run_trusted_replay(
        self,
        command: list[str],
        cwd: str,
        timeout_sec: int = 300,
    ) -> ExecResult:
        env = _sanitized_env()
        py_bin = str(Path(sys.executable).resolve().parent)
        env["PATH"] = f"{py_bin}:/usr/local/bin:/usr/bin:/bin"
        env["PYTHONNOUSERSITE"] = "1"
        env["DBT_SEND_ANONYMOUS_USAGE_STATS"] = "false"
        return self._run_process(command, cwd=cwd, timeout_sec=timeout_sec, env=env)

    def close(self) -> None:
        # Restore write permissions so temp workspace cleanup succeeds cleanly.
        for path in self._readonly_files:
            if path.exists():
                with contextlib.suppress(OSError):
                    path.chmod(path.stat().st_mode | stat.S_IWUSR)
        self._readonly_files.clear()
