"""Credential-free local DuckDB destination backend for offline testing & CI.

Each rollout's ``physical_schema`` maps to an isolated DuckDB database file
containing a real SQL schema of the same name, enabling concurrent rollouts,
``information_schema.tables`` ``BASE TABLE`` / ``VIEW`` verification, real
``dbt-duckdb`` transformation replay, exact content-based Stage-1 verification,
and real Stage-2 SQL grading without Snowflake or Airbyte credentials.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Collection
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from elt_bench_rl.config import DestinationConfig, TaskSpec
from elt_bench_rl.destinations.base import (
    DestinationBackend,
    Stage1Report,
    Stage1Status,
    Stage1TableResult,
    has_airbyte_provenance,
    is_meta_column,
    rewrite_evaluation_sql,
)
from elt_bench_rl.prompts import LOCAL_TASK_PROMPT


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _canonicalize_cell(value: object) -> str:
    if value is None or pd.isna(value):  # type: ignore[call-overload]
        return "\x00NULL"
    text = str(value).strip()
    try:
        num = float(text)
        if not pd.isna(num):
            return str(int(num)) if num.is_integer() else f"{num:.12g}"
    except ValueError:
        pass
    return text


def _canonical_row_multiset(df: pd.DataFrame, ordered_cols: list[str]) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for row in df[ordered_cols].itertuples(index=False, name=None):
        rows.append(tuple(_canonicalize_cell(v) for v in row))
    rows.sort()
    return rows


class LocalDuckDBDestination(DestinationBackend):
    """Offline DuckDB implementation of ``DestinationBackend``."""

    name = "local_duckdb"
    display_name = "Local DuckDB"
    elt_bench_destination = "snowflake"

    def build_task_prompt(
        self,
        *,
        task_name: str,
        workspace_root: str,
        default_prompt: str,
    ) -> str:
        del default_prompt
        return LOCAL_TASK_PROMPT.format(task_name=task_name, workspace_root=workspace_root)

    def __init__(self, config: DestinationConfig) -> None:
        super().__init__(config)
        self._owns_root = config.local_db_root is None
        if config.local_db_root is not None:
            self._root = config.local_db_root.resolve()
            self._root.mkdir(parents=True, exist_ok=True)
        else:
            self._root = Path(tempfile.mkdtemp(prefix="elt_rl_duckdb_"))

    @property
    def root_dir(self) -> Path:
        return self._root

    def _schema_dir(self, physical_schema: str) -> Path:
        safe_schema = physical_schema.replace("/", "_").replace("\\", "_")
        return self._root / safe_schema

    def db_path(self, physical_schema: str) -> Path:
        safe_db = self.config.database.replace("/", "_").replace("\\", "_") or "elt_local"
        # DuckDB derives the catalog name from the .duckdb filename stem; keep it
        # distinct from `physical_schema` so `"<schema>"."<table>"` is unambiguous.
        if safe_db.lower() == physical_schema.lower():
            safe_db = f"{safe_db}_db"
        return self._schema_dir(physical_schema) / f"{safe_db}.duckdb"

    def _connect(self, physical_schema: str, *, read_only: bool = False) -> Any:
        path = self.db_path(physical_schema)
        if not path.is_file():
            raise FileNotFoundError(f"Local DuckDB schema does not exist: {physical_schema}")
        return duckdb.connect(str(path), read_only=read_only)

    def prepare_namespace(self, physical_schema: str) -> str:
        self.cleanup_namespace(physical_schema)
        path = self.db_path(physical_schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = duckdb.connect(str(path))
        try:
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {_quote_ident(physical_schema)}")
        finally:
            conn.close()
        return f"{self.config.database}.{physical_schema}"

    def cleanup_namespace(self, physical_schema: str) -> None:
        schema_dir = self._schema_dir(physical_schema)
        if schema_dir.exists():
            shutil.rmtree(schema_dir, ignore_errors=True)

    def rewrite_task_config(self, config_path: Path, physical_schema: str) -> None:
        with config_path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected mapping in {config_path}")
        dest_section = cfg.setdefault("local_duckdb", {})
        dest_cfg = dest_section.setdefault("config", {})
        dest_cfg["database"] = self.config.database
        dest_cfg["schema"] = physical_schema
        dest_cfg["db_path"] = str(self.db_path(physical_schema))
        with config_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

    def verify_schema(self, physical_schema: str) -> bool:
        path = self.db_path(physical_schema)
        if not path.is_file():
            return False
        conn = duckdb.connect(str(path), read_only=True)
        try:
            rows = conn.execute(
                "SELECT schema_name FROM information_schema.schemata "
                "WHERE lower(schema_name) = lower(?)",
                [physical_schema],
            ).fetchall()
            return len(rows) > 0
        finally:
            conn.close()

    def _list_objects(self, physical_schema: str) -> dict[str, tuple[str, str]]:
        """Return ``{name_lower: (actual_name, table_type_upper)}`` via ``information_schema``."""
        if not self.db_path(physical_schema).is_file():
            return {}
        conn = self._connect(physical_schema, read_only=True)
        try:
            rows = conn.execute(
                "SELECT table_name, table_type FROM information_schema.tables "
                "WHERE lower(table_schema) = lower(?)",
                [physical_schema],
            ).fetchall()
        finally:
            conn.close()
        return {
            str(name).lower(): (str(name), str(obj_type).upper())
            for name, obj_type in rows
        }

    def list_base_tables(self, physical_schema: str) -> list[str]:
        objects = self._list_objects(physical_schema)
        return sorted(name for name, obj_type in objects.values() if obj_type == "BASE TABLE")

    def check_stage1_content(
        self,
        physical_schema: str,
        task: TaskSpec,
        *,
        require_airbyte_provenance: bool = False,
    ) -> Stage1Report:
        objects = self._list_objects(physical_schema)
        results: dict[str, Stage1TableResult] = {}

        for table, expected_rows in sorted(task.expected_raw_tables.items()):
            ref_csv = (
                task.local_raw_reference_dir / f"{table}.csv"
                if task.local_raw_reference_dir is not None
                else None
            )
            if ref_csv is None or not ref_csv.is_file():
                results[table] = Stage1TableResult(
                    table=table,
                    status="error",
                    reference_rows=expected_rows,
                    run_rows=None,
                    columns_total=0,
                    columns_matching=0,
                    has_airbyte_provenance=False,
                    error=f"Missing local raw reference CSV for table {table!r}",
                )
                continue

            ref_df = pd.read_csv(ref_csv, dtype=str, keep_default_na=True)
            ref_cols = sorted(c for c in ref_df.columns if not is_meta_column(c))
            ref_cols_lower = {c.lower(): c for c in ref_cols}

            found = objects.get(table.lower())
            if found is None:
                results[table] = Stage1TableResult(
                    table=table,
                    status="missing",
                    reference_rows=expected_rows,
                    run_rows=None,
                    columns_total=len(ref_cols),
                    columns_matching=0,
                    has_airbyte_provenance=False,
                )
                continue

            actual_name, obj_type = found
            if obj_type != "BASE TABLE":
                results[table] = Stage1TableResult(
                    table=table,
                    status="view_not_table",
                    reference_rows=expected_rows,
                    run_rows=None,
                    columns_total=len(ref_cols),
                    columns_matching=0,
                    has_airbyte_provenance=False,
                    error=f"{table} is a {obj_type}, expected BASE TABLE",
                )
                continue

            try:
                run_df = self.fetch_table(physical_schema, actual_name)
                has_prov = has_airbyte_provenance(run_df.columns)
                run_cols_lower = {
                    c.lower(): c for c in run_df.columns if not is_meta_column(c)
                }

                # Column-level and full-row multiset comparison
                matched_cols = 0
                common_pairs: list[tuple[str, str]] = []
                for lc, ref_col in ref_cols_lower.items():
                    run_col = run_cols_lower.get(lc)
                    if run_col is None:
                        continue
                    common_pairs.append((ref_col, run_col))
                    ref_vals = sorted(_canonicalize_cell(v) for v in ref_df[ref_col])
                    run_vals = sorted(_canonicalize_cell(v) for v in run_df[run_col])
                    if ref_vals == run_vals:
                        matched_cols += 1

                all_cols_present = len(common_pairs) == len(ref_cols)
                row_count_ok = len(run_df) == expected_rows and len(run_df) == len(ref_df)
                content_ok = False
                if all_cols_present and row_count_ok:
                    ref_ordered = [p[0] for p in common_pairs]
                    run_ordered = [p[1] for p in common_pairs]
                    content_ok = _canonical_row_multiset(
                        ref_df, ref_ordered
                    ) == _canonical_row_multiset(run_df, run_ordered)

                status: Stage1Status
                if content_ok and require_airbyte_provenance and not has_prov:
                    status = "missing_provenance"
                elif content_ok:
                    status = "identical"
                else:
                    status = "different"

                results[table] = Stage1TableResult(
                    table=table,
                    status=status,
                    reference_rows=expected_rows,
                    run_rows=len(run_df),
                    columns_total=len(ref_cols),
                    columns_matching=matched_cols,
                    has_airbyte_provenance=has_prov,
                )
            except Exception as exc:
                results[table] = Stage1TableResult(
                    table=table,
                    status="error",
                    reference_rows=expected_rows,
                    run_rows=None,
                    columns_total=len(ref_cols),
                    columns_matching=0,
                    has_airbyte_provenance=False,
                    error=str(exc),
                )

        total = len(task.expected_raw_tables)
        passed = sum(1 for r in results.values() if r.passed)
        frac = (passed / total) if total > 0 else 1.0
        return Stage1Report(
            tables=results,
            passed_tables=passed,
            total_tables=total,
            el_table_frac=frac,
            el_pass=(passed == total and total > 0),
        )

    def drop_non_raw_objects(
        self,
        physical_schema: str,
        raw_tables: Collection[str],
    ) -> list[str]:
        keep = {t.lower() for t in raw_tables}
        objects = self._list_objects(physical_schema)
        dropped: list[str] = []
        schema_q = _quote_ident(physical_schema)
        conn = self._connect(physical_schema)
        try:
            for lower_name, (actual_name, obj_type) in objects.items():
                if lower_name in keep and obj_type == "BASE TABLE":
                    continue
                kind = "VIEW" if "VIEW" in obj_type else "TABLE"
                conn.execute(f"DROP {kind} IF EXISTS {schema_q}.{_quote_ident(actual_name)}")
                dropped.append(actual_name)
        finally:
            conn.close()
        return dropped

    def query_evaluation_sql(
        self,
        sql: str,
        logical_schema: str,
        physical_schema: str,
    ) -> pd.DataFrame:
        logical_lower = logical_schema.lower()
        physical_lower = physical_schema.lower()
        schema_q = _quote_ident(physical_schema)

        def _qualify(schema: str, table: str) -> str:
            if schema.lower() in {logical_lower, physical_lower}:
                return f"{schema_q}.{_quote_ident(table)}"
            return f"{_quote_ident(schema)}.{_quote_ident(table)}"

        rewritten = rewrite_evaluation_sql(sql, _qualify)
        conn = self._connect(physical_schema, read_only=True)
        try:
            cur = conn.execute(rewritten)
            cols = [desc[0] for desc in (cur.description or [])]
            rows = cur.fetchall()
        finally:
            conn.close()
        return pd.DataFrame(rows, columns=cols)

    def fetch_table(self, physical_schema: str, table: str) -> pd.DataFrame:
        schema_q = _quote_ident(physical_schema)
        conn = self._connect(physical_schema, read_only=True)
        try:
            cur = conn.execute(f"SELECT * FROM {schema_q}.{_quote_ident(table)}")
            cols = [desc[0] for desc in (cur.description or [])]
            rows = cur.fetchall()
        finally:
            conn.close()
        return pd.DataFrame(rows, columns=cols)

    def close(self) -> None:
        if self._owns_root and self._root.exists():
            shutil.rmtree(self._root, ignore_errors=True)
