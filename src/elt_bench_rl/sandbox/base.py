"""Base sandbox protocol, path-confinement guard, and output truncation."""

from __future__ import annotations

import posixpath
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from elt_bench_rl.config import SandboxConfig


@dataclass(frozen=True)
class ExecResult:
    """Result of executing a shell command inside a rollout sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_sec: float


def truncate_output(text: str, max_chars: int) -> str:
    """Truncate long command output keeping head (1/3) and tail (2/3)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head_len = max(1, max_chars // 3)
    tail_len = max(1, max_chars - head_len)
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n...[truncated {omitted} chars]...\n{text[-tail_len:]}"


class PathGuard:
    """Enforces workspace read boundaries and ``<workspace>/elt``-only write rules.

    Tracks every denied attempt for post-run security auditing and metrics.
    """

    def __init__(self, workspace_root: str = "/workspace") -> None:
        self.workspace_root = posixpath.normpath(workspace_root)
        self.elt_root = posixpath.join(self.workspace_root, "elt")
        self.denials: list[dict[str, Any]] = []

    def normalize(self, raw_path: str) -> str:
        """Resolve ``raw_path`` into a canonical ``..``-free path."""
        cleaned = raw_path.strip()
        if not cleaned:
            return self.workspace_root
        joined = cleaned if cleaned.startswith("/") else posixpath.join(self.workspace_root, cleaned)
        return posixpath.normpath(joined)

    def check_read(self, raw_path: str) -> tuple[str | None, str | None]:
        """Validate read access inside ``workspace_root``; returns ``(norm_path, error)``."""
        norm = self.normalize(raw_path)
        if norm != self.workspace_root and not norm.startswith(self.workspace_root + "/"):
            reason = f"Read refused: {raw_path!r} is outside {self.workspace_root}"
            self.denials.append({"op": "read", "path": raw_path, "reason": reason})
            return None, reason
        return norm, None

    def check_write(self, raw_path: str) -> tuple[str | None, str | None]:
        """Validate write access strictly under ``<workspace_root>/elt``."""
        norm = self.normalize(raw_path)
        if norm != self.elt_root and not norm.startswith(self.elt_root + "/"):
            reason = f"Write refused: modifications are only allowed under {self.elt_root} (got {raw_path!r})"
            self.denials.append({"op": "write", "path": raw_path, "reason": reason})
            return None, reason
        return norm, None

    def to_host_path(
        self,
        norm_path: str,
        host_workspace: Path,
        *,
        write: bool = False,
    ) -> Path:
        """Map a validated normalized path inside ``workspace_root`` to a host Path.

        When ``write=True``, enforces that even after symlink resolution the target
        remains strictly inside ``<host_workspace>/elt``.
        """
        rel = posixpath.relpath(norm_path, self.workspace_root)
        target = (host_workspace / rel).resolve()
        host_root = host_workspace.resolve()
        boundary = (host_root / "elt").resolve() if write else host_root
        if target != boundary and boundary not in target.parents:
            op = "write" if write else "read"
            reason = f"Symlink escape detected for {op} to {norm_path!r}"
            self.denials.append({"op": op, "path": norm_path, "reason": reason})
            raise PermissionError(reason)
        return target


class RolloutSandbox(ABC):
    """Abstract sandbox providing isolated file & shell tools for one rollout."""

    workspace_root: str

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        self.host_workspace: Path | None = None
        self.guard: PathGuard = PathGuard("/workspace")

    @property
    def denial_count(self) -> int:
        return len(self.guard.denials)

    @abstractmethod
    def start(
        self,
        host_workspace: Path,
        rollout_id: str,
        *,
        database: str | None = None,
        physical_schema: str | None = None,
    ) -> None:
        """Start the sandbox backed by ``host_workspace``."""

    @abstractmethod
    def exec_bash(self, command: str, timeout_sec: int | None = None) -> ExecResult:
        """Execute a bash command inside the sandbox."""

    def read_file(self, path: str, start_line: int = 1, end_line: int = 400) -> str:
        """Read a line slice from a file inside the workspace."""
        assert self.host_workspace is not None, "Sandbox has not been started"
        norm, err = self.guard.check_read(path)
        if err is not None or norm is None:
            raise PermissionError(err or "Read refused")
        host_path = self.guard.to_host_path(norm, self.host_workspace)
        if not host_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        lines = host_path.read_text(encoding="utf-8", errors="replace").splitlines()
        lo = max(1, start_line) - 1
        hi = max(lo, end_line)
        snippet = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines[lo:hi], start=lo + 1))
        return truncate_output(snippet, self.config.max_output_chars)

    def write_file(self, path: str, content: str) -> str:
        """Create or overwrite a file strictly under ``<workspace_root>/elt``."""
        assert self.host_workspace is not None, "Sandbox has not been started"
        norm, err = self.guard.check_write(path)
        if err is not None or norm is None:
            raise PermissionError(err or "Write refused")
        host_path = self.guard.to_host_path(norm, self.host_workspace, write=True)
        host_path.parent.mkdir(parents=True, exist_ok=True)
        host_path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {norm}"

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        """Replace an exact substring in a file under ``<workspace_root>/elt``."""
        assert self.host_workspace is not None, "Sandbox has not been started"
        norm, err = self.guard.check_write(path)
        if err is not None or norm is None:
            raise PermissionError(err or "Write refused")
        host_path = self.guard.to_host_path(norm, self.host_workspace, write=True)
        if not host_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        original = host_path.read_text(encoding="utf-8")
        if old_text not in original:
            raise ValueError(f"Target substring not found in {norm}")
        updated = original.replace(old_text, new_text, 1)
        host_path.write_text(updated, encoding="utf-8")
        return f"Updated {norm}"

    def list_files(self, path: str = ".") -> str:
        """List files and directories under a workspace path."""
        assert self.host_workspace is not None, "Sandbox has not been started"
        norm, err = self.guard.check_read(path)
        if err is not None or norm is None:
            raise PermissionError(err or "Read refused")
        host_path = self.guard.to_host_path(norm, self.host_workspace)
        if not host_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        entries = sorted(
            f"{entry.name}/" if entry.is_dir() else entry.name for entry in host_path.iterdir()
        )
        return "\n".join(entries) if entries else "(empty directory)"

    @property
    def dbt_executable(self) -> str:
        """Trusted absolute path to the ``dbt`` executable for replay."""
        return "/usr/local/bin/dbt"

    @property
    def default_dbt_profiles_dir(self) -> str:
        """Fallback ``--profiles-dir`` when ``profiles.yml`` is not inside ``elt/``."""
        return "/tmp/home/.dbt"

    @abstractmethod
    def run_trusted_replay(
        self,
        command: list[str],
        cwd: str,
        timeout_sec: int = 300,
    ) -> ExecResult:
        """Execute a host-trusted replay command with sanitized PATH."""

    @abstractmethod
    def close(self) -> None:
        """Stop and clean up sandbox processes/containers."""
