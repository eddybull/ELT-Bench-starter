"""Abstract destination warehouse interface for ELT-Bench RLVR.

All warehouse-specific logic (connection management, namespace reset,
``config.yaml`` rewriting, SQL relation qualification, Stage-1 content-hash
verification, and non-raw object cleanup) lives behind ``DestinationBackend``.
Adding Databricks, Redshift, or another warehouse requires implementing only
this interface and registering it in ``destinations/__init__.py``.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from elt_bench_rl.config import DestinationConfig, TaskSpec

_RELATION_PATTERN = re.compile(
    r"\b(FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)",
    flags=re.IGNORECASE,
)

Stage1Status = Literal[
    "identical",
    "identical_via_json",
    "missing",
    "view_not_table",
    "different",
    "missing_provenance",
    "error",
]

PASSING_STAGE1_STATUSES: frozenset[str] = frozenset({"identical", "identical_via_json"})


@dataclass(frozen=True)
class Stage1TableResult:
    """Verification outcome for a single expected raw source table."""

    table: str
    status: Stage1Status
    reference_rows: int
    run_rows: int | None
    columns_total: int
    columns_matching: int
    has_airbyte_provenance: bool
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status in PASSING_STAGE1_STATUSES


@dataclass(frozen=True)
class Stage1Report:
    """Aggregate Stage-1 (Extract & Load) verification report for one rollout."""

    tables: dict[str, Stage1TableResult]
    passed_tables: int
    total_tables: int
    el_table_frac: float
    el_pass: bool


def is_meta_column(column: str) -> bool:
    """Return True for Airbyte/MongoDB internal columns excluded from content checks."""
    upper = column.upper()
    return upper.startswith("_AIRBYTE") or upper.startswith("_AB_") or upper == "_ID"


def has_airbyte_provenance(columns: Iterable[str]) -> bool:
    """Return True when a table carries standard Airbyte load metadata columns."""
    upper_cols = {c.upper() for c in columns}
    return "_AIRBYTE_RAW_ID" in upper_cols and "_AIRBYTE_EXTRACTED_AT" in upper_cols


def rewrite_evaluation_sql(sql: str, qualify: Callable[[str, str], str]) -> str:
    """Rewrite ``FROM/JOIN schema.table`` clauses using ``qualify(schema, table)``."""

    def _replace(match: re.Match[str]) -> str:
        keyword, schema, table = match.groups()
        return f"{keyword} {qualify(schema, table)}"

    return _RELATION_PATTERN.sub(_replace, sql)


class DestinationBackend(ABC):
    """Warehouse-agnostic interface consumed by the RL env and grader."""

    name: str
    display_name: str
    # Optional official ELT-Bench task-bundle alias (e.g., offline backends map to "snowflake").
    elt_bench_destination: str | None = None
    # True for Airbyte-backed cloud warehouses that must fail closed when
    # require_airbyte_provenance=True and airbyte_credential_path is omitted.
    supports_airbyte_control_plane: bool = False

    def __init__(self, config: DestinationConfig) -> None:
        self.config = config

    @abstractmethod
    def prepare_namespace(self, physical_schema: str) -> str:
        """Create or cleanly reset an isolated schema for one rollout."""

    @abstractmethod
    def cleanup_namespace(self, physical_schema: str) -> None:
        """Drop the rollout schema and any staging leftovers after grading."""

    @abstractmethod
    def rewrite_task_config(self, config_path: Path, physical_schema: str) -> None:
        """Rewrite a rollout's copy of ``config.yaml`` to target ``physical_schema``."""

    def adapt_prompt(self, prompt: str) -> str:
        """Adapt warehouse references in task instructions (override per backend)."""
        return prompt

    def build_task_prompt(
        self,
        *,
        task_name: str,
        workspace_root: str,
        default_prompt: str,
    ) -> str:
        """Return the user task prompt for this destination (override for custom templates)."""
        del task_name, workspace_root
        return self.adapt_prompt(default_prompt)

    @abstractmethod
    def verify_schema(self, physical_schema: str) -> bool:
        """Return True iff ``physical_schema`` currently exists in the warehouse."""

    @abstractmethod
    def list_base_tables(self, physical_schema: str) -> list[str]:
        """List materialized base tables (excluding views) in ``physical_schema``."""

    @abstractmethod
    def check_stage1_content(
        self,
        physical_schema: str,
        task: TaskSpec,
        *,
        require_airbyte_provenance: bool = False,
    ) -> Stage1Report:
        """Verify every expected raw source table by content (never COUNT(*) alone)."""

    @abstractmethod
    def drop_non_raw_objects(
        self,
        physical_schema: str,
        raw_tables: Collection[str],
    ) -> list[str]:
        """Drop every table/view in ``physical_schema`` not listed in ``raw_tables``."""

    @abstractmethod
    def query_evaluation_sql(
        self,
        sql: str,
        logical_schema: str,
        physical_schema: str,
    ) -> pd.DataFrame:
        """Execute a warehouse-neutral evaluation SQL query against ``physical_schema``."""

    @abstractmethod
    def fetch_table(self, physical_schema: str, table: str) -> pd.DataFrame:
        """Fetch all rows from ``table`` inside ``physical_schema``."""

    @abstractmethod
    def close(self) -> None:
        """Release any open connections or temporary resources."""
