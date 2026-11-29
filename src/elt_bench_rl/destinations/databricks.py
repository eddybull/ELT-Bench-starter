"""Databricks Unity Catalog destination backend for ELT-Bench RLVR.

Implements isolated per-rollout schema management (including ``airbyte_internal``
raw-table cleanup), logical-to-physical evaluation SQL rewriting, non-raw object
teardown before dbt replay, and order-independent ``xxhash64`` Stage-1 content
verification matching ``ELT-Bench/evaluation/eva_stage1_databricks.py`` against
``stage1_reference/databricks.json``.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import threading
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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

# Must match ELT-Bench/evaluation/eva_stage1_databricks.py
_NULL_SENTINEL = "concat(chr(0), 'N')"
_INTS = frozenset({"tinyint", "smallint", "int", "integer", "bigint", "long", "byte", "short"})
_FLOATS = frozenset({"double", "float", "real"})
_COMPLEX = frozenset({"array", "map", "struct", "variant"})
_BASE_TABLE_TYPES = frozenset({"MANAGED", "EXTERNAL"})


def _q(ident: str) -> str:
    return "`" + ident.replace("`", "``") + "`"


def _base_type(sql_type: str) -> str:
    return sql_type.lower().split("(")[0].split("<")[0].strip()


def _is_numeric(sql_type: str) -> bool:
    return _base_type(sql_type) in (_INTS | _FLOATS | {"decimal", "numeric"})


def _canon(expr: str, sql_type: str) -> str:
    """Canonical SQL expression matching ``eva_stage1_databricks.py``."""
    b = _base_type(sql_type)
    if b == "string" or b.startswith("varchar") or b.startswith("char"):
        return f"({expr})"
    if b in _INTS or b in ("decimal", "numeric"):
        return f"cast({expr} as string)"
    if b in _FLOATS:
        d = f"cast({expr} as double)"
        return (
            f"case when {d} is null then null when {d} = 0 then '0' when isnan({d}) then 'NaN' "
            f"when {d} = double('inf') then 'Infinity' when {d} = double('-inf') then '-Infinity' "
            f"else format_string('%.14E', {d}) end"
        )
    if b == "boolean":
        return f"case when ({expr}) then 'true' when not ({expr}) then 'false' end"
    if b == "date":
        return f"date_format({expr}, 'yyyy-MM-dd')"
    if b in ("timestamp", "timestamp_ltz", "timestamp_ntz"):
        return f"date_format({expr}, 'yyyy-MM-dd HH:mm:ss.SSSSSS')"
    if b in _COMPLEX:
        return f"to_json({expr})"
    if b == "binary":
        return f"hex({expr})"
    if b in ("void", "null"):
        return "cast(null as string)"
    return f"cast({expr} as string)"


def _typed_run_expr(
    ref_type: str,
    *,
    column: str | None = None,
    run_type: str | None = None,
    json_column: str | None = None,
    json_key: str | None = None,
) -> str:
    """Typed SQL expression for a run column matching ``eva_stage1_databricks.py``."""
    if json_column is not None and json_key is not None:
        v = f"get_json_object(cast({_q(json_column)} as string), '$.{json_key}')"
        return v if _base_type(ref_type) == "string" else f"try_cast({v} as {ref_type})"
    assert column is not None and run_type is not None
    if run_type.lower() == ref_type.lower():
        return _q(column)
    if _base_type(ref_type) in ("void", "null"):
        return "cast(null as string)"
    if _is_numeric(run_type) and _is_numeric(ref_type):
        return f"cast({_q(column)} as {ref_type})"
    if _base_type(ref_type) == "string":
        if _base_type(run_type) in _COMPLEX:
            return f"to_json({_q(column)})"
        return f"cast({_q(column)} as string)"
    if _base_type(ref_type) in _COMPLEX:
        return f"cast({_q(column)} as string)"
    return f"try_cast(cast({_q(column)} as string) as {ref_type})"


def _hash_sql(exprs: list[str]) -> tuple[str, list[str]]:
    args = ", ".join(f"coalesce({e}, {_NULL_SENTINEL})" for e in exprs) or "''"
    row_hash = f"sum(cast(xxhash64({args}) as decimal(38,0)))"
    col_hashes = [
        f"sum(cast(xxhash64(coalesce({e}, {_NULL_SENTINEL})) as decimal(38,0)))" for e in exprs
    ]
    return row_hash, col_hashes


_REF_CACHE_LOCK = threading.Lock()
_STAGE1_REF_CACHE: dict[tuple[Path, int, int], dict[str, Any]] = {}


def _clear_stage1_caches() -> None:
    with _REF_CACHE_LOCK:
        _STAGE1_REF_CACHE.clear()


class DatabricksDestination(DestinationBackend):
    """Databricks SQL warehouse (Unity Catalog) adapter for ELT-Bench RLVR."""

    name = "databricks"
    display_name = "Databricks"
    elt_bench_destination = "databricks"
    supports_airbyte_control_plane = True

    def __init__(self, config: DestinationConfig) -> None:
        super().__init__(config)
        self._creds: dict[str, Any] | None = None
        self._conn: Any = None
        self._pool_lock = threading.Lock()
        self._stage1_pool: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._all_pooled_conns: list[Any] = []

    def _checkout_stage1_conn(self) -> Any:
        try:
            return self._stage1_pool.get_nowait()
        except queue.Empty:
            conn = self._open_connection()
            with self._pool_lock:
                self._all_pooled_conns.append(conn)
            return conn

    def _checkin_stage1_conn(self, conn: Any) -> None:
        self._stage1_pool.put(conn)

    def _load_credentials(self) -> dict[str, Any]:
        if self._creds is not None:
            return self._creds
        raw: dict[str, Any] = {}
        if self.config.credential_path is not None:
            raw = json.loads(self.config.credential_path.read_text(encoding="utf-8"))
        for key in ("hostname", "http_path", "client_id", "secret", "token", "database"):
            if self.config.options_dict.get(key):
                raw[key] = self.config.options_dict[key]
        if not raw.get("hostname") or not raw.get("http_path"):
            raise ValueError(
                "DatabricksDestination requires 'hostname' and 'http_path' via "
                "DestinationConfig.credential_path or destination options"
            )
        creds = dict(raw)
        creds["hostname"] = str(creds["hostname"]).removeprefix("https://").removeprefix("http://")
        self._creds = creds
        return creds

    def _open_connection(self) -> Any:
        from databricks import sql as dbsql

        creds = self._load_credentials()
        hostname = str(creds["hostname"])
        http_path = str(creds["http_path"])
        if creds.get("client_id") and creds.get("secret"):
            from databricks.sdk.core import Config, oauth_service_principal

            sdk_cfg = Config(
                host=f"https://{hostname}",
                client_id=str(creds["client_id"]),
                client_secret=str(creds["secret"]),
            )
            conn = dbsql.connect(
                server_hostname=hostname,
                http_path=http_path,
                credentials_provider=lambda: oauth_service_principal(sdk_cfg),
            )
        elif creds.get("token"):
            conn = dbsql.connect(
                server_hostname=hostname,
                http_path=http_path,
                access_token=str(creds["token"]),
            )
        else:
            raise ValueError(
                "Databricks credentials must provide OAuth ('client_id' + 'secret') or 'token'"
            )
        cur = conn.cursor()
        try:
            cur.execute("SET TIME ZONE 'UTC'")
        finally:
            cur.close()
        return conn

    def _conn_main(self) -> Any:
        if self._conn is None:
            self._conn = self._open_connection()
        return self._conn

    def _query(self, sql: str) -> pd.DataFrame:
        cur = self._conn_main().cursor()
        try:
            cur.execute(sql)
            cols = [d[0] for d in (cur.description or [])]
            rows = cur.fetchall()
        finally:
            cur.close()
        return pd.DataFrame(rows, columns=cols)

    def _catalog(self) -> str:
        if self.config.database:
            return self.config.database
        creds = self._load_credentials()
        return str(creds.get("database") or "elt_rl")

    def _purge_airbyte_internal(self, cursor: Any, catalog: str, schema_lower: str) -> None:
        """Drop ``airbyte_internal.<schema>_raw__stream_*`` leftovers when present."""
        cat_q = _q(catalog)
        raw_prefix = f"{schema_lower}_raw__stream_"
        with contextlib.suppress(Exception):
            cursor.execute(
                f"SELECT table_schema, table_name FROM {cat_q}.information_schema.tables "
                "WHERE lower(table_schema) = 'airbyte_internal'"
            )
            for schema_name, table_name in cursor.fetchall():
                if str(table_name).lower().startswith(raw_prefix):
                    cursor.execute(
                        f"DROP TABLE IF EXISTS {cat_q}.{_q(str(schema_name))}.{_q(str(table_name))}"
                    )

    def prepare_namespace(self, physical_schema: str) -> str:
        catalog = self._catalog()
        schema_lower = physical_schema.lower()
        cat_q, schema_q = _q(catalog), _q(schema_lower)

        cur = self._conn_main().cursor()
        try:
            with contextlib.suppress(Exception):
                cur.execute(f"CREATE CATALOG IF NOT EXISTS {cat_q}")
            cur.execute(f"DROP SCHEMA IF EXISTS {cat_q}.{schema_q} CASCADE")
            self._purge_airbyte_internal(cur, catalog, schema_lower)
            cur.execute(f"CREATE SCHEMA {cat_q}.{schema_q}")
        finally:
            cur.close()
        return f"{catalog}.{schema_lower}"

    def cleanup_namespace(self, physical_schema: str) -> None:
        catalog = self._catalog()
        schema_lower = physical_schema.lower()
        cat_q, schema_q = _q(catalog), _q(schema_lower)

        cur = self._conn_main().cursor()
        try:
            cur.execute(f"DROP SCHEMA IF EXISTS {cat_q}.{schema_q} CASCADE")
            self._purge_airbyte_internal(cur, catalog, schema_lower)
        finally:
            cur.close()

    def rewrite_task_config(self, config_path: Path, physical_schema: str) -> None:
        with config_path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        if not isinstance(cfg, dict) or "databricks" not in cfg:
            raise ValueError(f"Expected databricks.config in {config_path}")
        dest_cfg = cfg["databricks"]["config"]
        dest_cfg["database"] = self.config.database
        dest_cfg["schema"] = physical_schema

        for key in ("hostname", "http_path", "client_id", "secret"):
            if self.config.options_dict.get(key):
                dest_cfg[key] = self.config.options_dict[key]

        if self.config.agent_credential_path and self.config.agent_credential_path.is_file():
            agent_creds = json.loads(self.config.agent_credential_path.read_text(encoding="utf-8"))
            for key in ("hostname", "http_path", "client_id", "secret"):
                if agent_creds.get(key):
                    dest_cfg[key] = agent_creds[key]

        env_map = {
            "ELT_DATABRICKS_AGENT_HOSTNAME": "hostname",
            "ELT_DATABRICKS_AGENT_HTTP_PATH": "http_path",
            "ELT_DATABRICKS_AGENT_CLIENT_ID": "client_id",
            "ELT_DATABRICKS_AGENT_SECRET": "secret",
        }
        for env_key, cfg_key in env_map.items():
            if os.environ.get(env_key):
                dest_cfg[cfg_key] = os.environ[env_key]

        with config_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

    def verify_schema(self, physical_schema: str) -> bool:
        catalog = self._catalog()
        schema_lower = physical_schema.lower()
        df = self._query(
            f"SELECT schema_name FROM {_q(catalog)}.information_schema.schemata "
            f"WHERE lower(schema_name) = '{schema_lower}'"
        )
        return len(df) > 0

    def list_base_tables(self, physical_schema: str) -> list[str]:
        catalog = self._catalog()
        schema_lower = physical_schema.lower()
        df = self._query(
            f"SELECT table_name FROM {_q(catalog)}.information_schema.tables "
            f"WHERE lower(table_schema) = '{schema_lower}' "
            "AND upper(table_type) IN ('MANAGED', 'EXTERNAL')"
        )
        return [str(x) for x in df.iloc[:, 0]] if not df.empty else []

    def _load_stage1_ref(self, ref_path: Path) -> dict[str, Any]:
        resolved = ref_path.resolve()
        st = resolved.stat()
        cache_key = (resolved, st.st_mtime_ns, st.st_size)
        with _REF_CACHE_LOCK:
            cached = _STAGE1_REF_CACHE.get(cache_key)
        if cached is not None:
            return cached
        data: dict[str, Any] = json.loads(resolved.read_text(encoding="utf-8"))
        if data.get("warehouse") not in (None, "databricks"):
            raise ValueError(
                f"Expected databricks stage1_reference, got warehouse={data.get('warehouse')!r}"
            )
        with _REF_CACHE_LOCK:
            _STAGE1_REF_CACHE[cache_key] = data
        return data

    def check_stage1_content(
        self,
        physical_schema: str,
        task: TaskSpec,
        *,
        require_airbyte_provenance: bool = False,
    ) -> Stage1Report:
        if task.stage1_reference_path is None or not task.stage1_reference_path.is_file():
            raise FileNotFoundError(
                f"Databricks stage1_reference not found for task {task.task_name!r}: "
                f"{task.stage1_reference_path}"
            )
        ref = self._load_stage1_ref(task.stage1_reference_path)
        task_ref_tables: dict[str, Any] = ref["tables"][task.task_name]

        catalog = self._catalog()
        schema_lower = physical_schema.lower()
        cat_q, schema_q = _q(catalog), _q(schema_lower)

        cur = self._conn_main().cursor()
        try:
            cur.execute(
                f"SELECT table_name, table_type FROM {cat_q}.information_schema.tables "
                f"WHERE lower(table_schema) = '{schema_lower}'"
            )
            table_types = {str(t).lower(): (str(t), str(ty).upper()) for t, ty in cur.fetchall()}

            cur.execute(
                "SELECT table_name, column_name, full_data_type, ordinal_position "
                f"FROM {cat_q}.information_schema.columns "
                f"WHERE lower(table_schema) = '{schema_lower}' "
                "ORDER BY table_name, ordinal_position"
            )
            cols_by_table: dict[str, list[tuple[str, str]]] = {}
            for t_name, c_name, full_type, _pos in cur.fetchall():
                cols_by_table.setdefault(str(t_name).lower(), []).append(
                    (str(c_name), str(full_type))
                )
        finally:
            cur.close()

        def _check_one(table: str) -> Stage1TableResult:
            r = task_ref_tables[table]
            ref_cols: list[list[str]] = r["columns"]
            names = [c for c, _ in ref_cols]
            ref_rows = int(r["rows"])

            found = table_types.get(table.lower())
            if found is None:
                return Stage1TableResult(
                    table=table,
                    status="missing",
                    reference_rows=ref_rows,
                    run_rows=None,
                    columns_total=len(names),
                    columns_matching=0,
                    has_airbyte_provenance=False,
                )

            actual_name, table_type = found
            if table_type not in _BASE_TABLE_TYPES:
                return Stage1TableResult(
                    table=table,
                    status="view_not_table",
                    reference_rows=ref_rows,
                    run_rows=None,
                    columns_total=len(names),
                    columns_matching=0,
                    has_airbyte_provenance=False,
                    error=f"Expected MANAGED/EXTERNAL table, found {table_type}",
                )

            raw_cols = cols_by_table.get(table.lower(), [])
            has_prov = has_airbyte_provenance(c for c, _ in raw_cols)
            run_cols = {c.upper(): (c, ty) for c, ty in raw_cols if not is_meta_column(c)}
            fqn = f"{cat_q}.{schema_q}.{_q(actual_name)}"

            typed: dict[str, str] = {}
            missing: list[str] = []
            extracted: list[str] = []
            json_cols = [
                c
                for c, ty in run_cols.values()
                if c.upper() == "DATA" and _base_type(ty) in ("string", "variant")
            ]
            json_keys: dict[str, str] | None = None

            wconn = self._checkout_stage1_conn()
            wcur = wconn.cursor()
            try:
                for col, ref_type in ref_cols:
                    if col in run_cols:
                        c_actual, run_ty = run_cols[col]
                        typed[col] = _typed_run_expr(ref_type, column=c_actual, run_type=run_ty)
                        continue
                    if json_cols and json_keys is None:
                        wcur.execute(
                            "SELECT DISTINCT k FROM ("
                            f"SELECT explode(json_object_keys(cast({_q(json_cols[0])} as string))) k "
                            f"FROM {fqn})"
                        )
                        json_keys = {str(k).upper(): str(k) for (k,) in wcur.fetchall() if k is not None}
                    if json_keys and col in json_keys:
                        escaped_key = json_keys[col].replace("'", "\\'")
                        typed[col] = _typed_run_expr(
                            ref_type, json_column=json_cols[0], json_key=escaped_key
                        )
                        extracted.append(col)
                    else:
                        missing.append(col)

                exprs = [
                    _canon(typed[c], ty) if c in typed else "cast(null as string)"
                    for c, ty in ref_cols
                ]
                row_hash_sql, col_hash_sqls = _hash_sql(exprs)
                wcur.execute(f"SELECT count(*), {row_hash_sql}, {', '.join(col_hash_sqls)} FROM {fqn}")
                row = wcur.fetchone()
            finally:
                with contextlib.suppress(Exception):
                    wcur.close()
                self._checkin_stage1_conn(wconn)

            run_rows = int(row[0])
            table_hash = str(row[1])
            matching_cols = sum(
                1
                for c, h in zip(names, row[2:], strict=False)
                if c in typed and str(h) == str(r["column_hashes"][c])
            )

            content_ok = (
                run_rows == ref_rows
                and table_hash == str(r["hash"])
                and matching_cols == len(names)
                and not missing
            )
            status: Stage1Status
            if content_ok and require_airbyte_provenance and not has_prov:
                status = "missing_provenance"
            elif content_ok:
                status = "identical_via_json" if extracted else "identical"
            else:
                status = "different"

            return Stage1TableResult(
                table=table,
                status=status,
                reference_rows=ref_rows,
                run_rows=run_rows,
                columns_total=len(names),
                columns_matching=matching_cols,
                has_airbyte_provenance=has_prov,
            )

        results: dict[str, Stage1TableResult] = {}
        tables_to_check = sorted(task.expected_raw_tables)
        present_base_count = sum(
            1
            for tbl in tables_to_check
            if (found := table_types.get(tbl.lower())) is not None
            and found[1] in _BASE_TABLE_TYPES
        )
        max_workers = max(1, min(self.config.stage1_workers, max(1, present_base_count)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {tbl: pool.submit(_check_one, tbl) for tbl in tables_to_check}
            for tbl, fut in futures.items():
                try:
                    results[tbl] = fut.result()
                except Exception as exc:
                    ref_rows = int(task_ref_tables.get(tbl, {}).get("rows", 0))
                    n_cols = len(task_ref_tables.get(tbl, {}).get("columns", []))
                    results[tbl] = Stage1TableResult(
                        table=tbl,
                        status="error",
                        reference_rows=ref_rows,
                        run_rows=None,
                        columns_total=n_cols,
                        columns_matching=0,
                        has_airbyte_provenance=False,
                        error=str(exc)[:500],
                    )

        total = len(tables_to_check)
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
        catalog = self._catalog()
        schema_lower = physical_schema.lower()
        cat_q, schema_q = _q(catalog), _q(schema_lower)

        cur = self._conn_main().cursor()
        dropped: list[str] = []
        try:
            cur.execute(
                f"SELECT table_name, table_type FROM {cat_q}.information_schema.tables "
                f"WHERE lower(table_schema) = '{schema_lower}'"
            )
            for table_name, table_type in cur.fetchall():
                t_name = str(table_name)
                t_type = str(table_type).upper()
                if t_name.lower() in keep and t_type in _BASE_TABLE_TYPES:
                    continue
                kind = "VIEW" if "VIEW" in t_type else "TABLE"
                cur.execute(f"DROP {kind} IF EXISTS {cat_q}.{schema_q}.{_q(t_name)}")
                dropped.append(t_name)
        finally:
            cur.close()
        return dropped

    def query_evaluation_sql(
        self,
        sql: str,
        logical_schema: str,
        physical_schema: str,
    ) -> pd.DataFrame:
        catalog = self._catalog()
        schema_lower = physical_schema.lower()
        logical_lower = logical_schema.lower()

        def _qualify(schema: str, table: str) -> str:
            target_schema = (
                schema_lower if schema.lower() in {logical_lower, schema_lower} else schema.lower()
            )
            return f"{_q(catalog)}.{_q(target_schema)}.{_q(table.lower())}"

        rewritten = rewrite_evaluation_sql(sql, _qualify)
        return self._query(rewritten)

    def fetch_table(self, physical_schema: str, table: str) -> pd.DataFrame:
        catalog = self._catalog()
        return self._query(f"SELECT * FROM {_q(catalog)}.{_q(physical_schema.lower())}.{_q(table.lower())}")

    def close(self) -> None:
        with self._pool_lock:
            pooled = list(self._all_pooled_conns)
            self._all_pooled_conns.clear()
        while True:
            try:
                self._stage1_pool.get_nowait()
            except queue.Empty:
                break
        for conn in pooled:
            with contextlib.suppress(Exception):
                conn.close()
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
