"""Isolated per-rollout workspace and command execution sandboxes."""

from __future__ import annotations

from elt_bench_rl.config import SandboxConfig
from elt_bench_rl.sandbox.base import ExecResult, PathGuard, RolloutSandbox, truncate_output
from elt_bench_rl.sandbox.docker import DockerRolloutSandbox
from elt_bench_rl.sandbox.local import LocalSubprocessSandbox


def create_sandbox(config: SandboxConfig) -> RolloutSandbox:
    """Instantiate the configured sandbox implementation."""
    if config.backend == "local":
        return LocalSubprocessSandbox(config)
    if config.backend == "docker":
        return DockerRolloutSandbox(config)
    raise ValueError(f"Unsupported sandbox backend: {config.backend!r}")


__all__ = [
    "DockerRolloutSandbox",
    "ExecResult",
    "LocalSubprocessSandbox",
    "PathGuard",
    "RolloutSandbox",
    "create_sandbox",
    "truncate_output",
]
