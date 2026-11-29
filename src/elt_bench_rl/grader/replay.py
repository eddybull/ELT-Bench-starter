"""Clean dbt transformation replay gate executed before Stage-2 grading.

Drops all non-raw tables/views (and any unverified Stage-1 raw tables) in the
rollout schema and cleanly re-executes the agent's submitted ``dbt`` project
via the sandbox's trusted ``dbt`` binary (``dbt-snowflake`` in Docker,
``dbt-duckdb`` locally, or any other registered adapter). This prevents agents
from scoring on Stage 2 via hardcoded outputs or one-off Python inserts.
"""

from __future__ import annotations

import posixpath
import shutil
import tempfile
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from elt_bench_rl.config import TaskSpec
from elt_bench_rl.destinations.base import DestinationBackend

_SKIP_DIRS: frozenset[str] = frozenset(
    {".terraform", "dbt_packages", "target", "logs", "__pycache__"}
)


class _ReplayExecResult(Protocol):
    @property
    def exit_code(self) -> int: ...
    @property
    def stdout(self) -> str: ...
    @property
    def stderr(self) -> str: ...
    @property
    def timed_out(self) -> bool: ...


class _ReplaySandbox(Protocol):
    workspace_root: str

    @property
    def dbt_executable(self) -> str: ...

    @property
    def default_dbt_profiles_dir(self) -> str: ...

    def run_trusted_replay(
        self,
        command: list[str],
        cwd: str,
        timeout_sec: int = 300,
    ) -> _ReplayExecResult: ...


@dataclass(frozen=True)
class ReplayResult:
    """Outcome of dropping non-raw objects and re-running submitted dbt transforms."""

    ok: bool
    dropped_objects: tuple[str, ...]
    detail: str
    duration_sec: float


def _find_dbt_project_dir(elt_dir: Path) -> Path | None:
    if not elt_dir.is_dir():
        return None
    candidates: list[Path] = []
    for path in elt_dir.rglob("dbt_project.yml"):
        if any(part in _SKIP_DIRS for part in path.relative_to(elt_dir).parts):
            continue
        if path.is_file():
            candidates.append(path.parent)
    if not candidates:
        return None
    # Prefer shallowest project directory deterministically.
    candidates.sort(key=lambda p: (len(p.relative_to(elt_dir).parts), str(p)))
    return candidates[0]


def _find_profiles_dir(project_dir: Path, elt_dir: Path) -> Path | None:
    for candidate in (project_dir, elt_dir):
        if (candidate / "profiles.yml").is_file():
            return candidate
    for path in elt_dir.rglob("profiles.yml"):
        if any(part in _SKIP_DIRS for part in path.relative_to(elt_dir).parts):
            continue
        if path.is_file():
            return path.parent
    return None


def _to_sandbox_path(host_path: Path, host_workspace: Path, sandbox_root: str) -> str:
    rel = host_path.resolve().relative_to(host_workspace.resolve())
    return posixpath.join(sandbox_root, *rel.parts)


def replay_transformations(
    destination: DestinationBackend,
    sandbox: _ReplaySandbox | None,
    task: TaskSpec,
    physical_schema: str,
    host_workspace: Path,
    *,
    verified_raw_tables: Collection[str] | None = None,
    timeout_sec: int = 300,
) -> ReplayResult:
    """Drop non-raw (and unverified raw) objects and cleanly replay ``dbt run``."""
    t0 = time.perf_counter()
    raw_to_keep = (
        verified_raw_tables
        if verified_raw_tables is not None
        else task.expected_raw_tables.keys()
    )
    dropped = tuple(destination.drop_non_raw_objects(physical_schema, raw_to_keep))
    elt_dir = host_workspace / "elt"

    if sandbox is None:
        return ReplayResult(
            ok=False,
            dropped_objects=dropped,
            detail="No sandbox available for dbt transformation replay",
            duration_sec=time.perf_counter() - t0,
        )

    project_dir = _find_dbt_project_dir(elt_dir)
    if project_dir is None:
        return ReplayResult(
            ok=False,
            dropped_objects=dropped,
            detail="No dbt_project.yml found under elt/",
            duration_sec=time.perf_counter() - t0,
        )

    sandbox_project = _to_sandbox_path(project_dir, host_workspace, sandbox.workspace_root)
    profiles_host = _find_profiles_dir(project_dir, elt_dir)
    sandbox_profiles = (
        _to_sandbox_path(profiles_host, host_workspace, sandbox.workspace_root)
        if profiles_host is not None
        else sandbox.default_dbt_profiles_dir
    )

    # Use a per-invocation temp dir on host sandboxes so concurrent rollouts never collide
    host_tmp: Path | None = None
    if Path(sandbox.workspace_root).resolve() == host_workspace.resolve():
        host_tmp = Path(tempfile.mkdtemp(prefix="elt_dbt_replay_"))
        target_path = str(host_tmp / "target")
        log_path = str(host_tmp / "logs")
    else:
        target_path = "/tmp/dbt_replay_target"
        log_path = "/tmp/dbt_replay_logs"

    cmd = [
        sandbox.dbt_executable,
        "run",
        "--no-send-anonymous-usage-stats",
        "--project-dir",
        sandbox_project,
        "--profiles-dir",
        sandbox_profiles,
        "--target-path",
        target_path,
        "--log-path",
        log_path,
    ]
    try:
        exec_res = sandbox.run_trusted_replay(cmd, cwd=sandbox_project, timeout_sec=timeout_sec)
    finally:
        if host_tmp is not None:
            shutil.rmtree(host_tmp, ignore_errors=True)

    ok = exec_res.exit_code == 0 and not exec_res.timed_out
    detail = (
        "ok"
        if ok
        else f"dbt run failed (exit={exec_res.exit_code}, timeout={exec_res.timed_out}): "
        f"{(exec_res.stderr or exec_res.stdout)[-500:]}"
    )
    return ReplayResult(
        ok=ok,
        dropped_objects=dropped,
        detail=detail,
        duration_sec=time.perf_counter() - t0,
    )
