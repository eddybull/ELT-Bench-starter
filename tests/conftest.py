"""Shared pytest fixtures, including the miniature multi-source `mini_books` ELT task."""

from __future__ import annotations

from pathlib import Path

import pytest

from elt_bench_rl.config import DestinationConfig, GraderConfig, SandboxConfig, TaskSpec
from elt_bench_rl.fixtures import MOCK_AIRBYTE_SCRIPT, build_mini_books_fixture
from elt_bench_rl.tasks import load_local_fixture_task

__all__ = ["MOCK_AIRBYTE_SCRIPT", "build_mini_books_fixture"]


@pytest.fixture()
def mini_books_root(tmp_path: Path) -> Path:
    return build_mini_books_fixture(tmp_path / "fixture")


@pytest.fixture()
def mini_books_task(mini_books_root: Path) -> TaskSpec:
    return load_local_fixture_task(mini_books_root, "mini_books")


@pytest.fixture()
def local_dest_config(tmp_path: Path) -> DestinationConfig:
    return DestinationConfig(
        backend="local_duckdb",
        database="elt_test",
        local_db_root=tmp_path / "duckdb_dbs",
    )


@pytest.fixture()
def local_sandbox_config() -> SandboxConfig:
    return SandboxConfig(
        backend="local",
        default_command_timeout_sec=15,
        max_command_timeout_sec=30,
        max_output_chars=4000,
    )


@pytest.fixture()
def default_grader_config() -> GraderConfig:
    return GraderConfig(
        comparison_rule="typed",
        replay_transformations=True,
        require_airbyte_provenance=True,
    )
