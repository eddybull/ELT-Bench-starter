"""Amazon Redshift destination backend for ELT-Bench RLVR.

Implements isolated per-rollout schema management (including ``airbyte_internal``
raw-table cleanup), logical-to-physical evaluation SQL rewriting, non-raw object
teardown before dbt replay, and ``RULES_VERSION = 2`` order-independent MD5/60-bit
Stage-1 content verification matching ``ELT-Bench/evaluation/eva_stage1_stored_redshift.py``
against ``stage1_reference/redshift.json``.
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

# Must match ELT-Bench/evaluation/eva_stage1_stored_redshift.py (RULES_VERSION = 2)
RULES_VERSION = 2
SESSION_SETTINGS: tuple[str, ...] = (
    "SET timezone TO 'UTC'",
    "SET datestyle TO 'ISO, MDY'",
    "SET enable_case_sensitive_identifier TO true",
    "SET enable_result_cache_for_session TO off",
)
TEXT_TYPES = ("VARCHAR", "CHAR")
INT_TYPES = ("SMALLINT", "INTEGER", "BIGINT")
FLOAT_TYPES = ("DOUBLE PRECISION", "REAL")
TYPE_NAMES: dict[str, str] = {
    "character varying": "VARCHAR",
    "character": "CHAR",
    "text": "VARCHAR",
    "smallint": "SMALLINT",
    "integer": "INTEGER",
    "bigint": "BIGINT",
    "double precision": "DOUBLE PRECISION",
    "real": "REAL",
    "boolean": "BOOLEAN",
    "date": "DATE",
    "timestamp without time zone": "TIMESTAMP",
    "timestamp with time zone": "TIMESTAMPTZ",
    "time without time zone": "TIME",
    "time with time zone": "TIMETZ",
    "super": "SUPER",
    "binary varying": "VARBYTE",
    "varbyte": "VARBYTE",
}

PROBE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("t", "VARCHAR"),
    ("n", "BIGINT"),
    ("d", "NUMERIC(38,9)"),
    ("f", "DOUBLE PRECISION"),
    ("b", "BOOLEAN"),
    ("dt", "DATE"),
    ("ts", "TIMESTAMP"),
    ("tz", "TIMESTAMPTZ"),
    ("v", "SUPER"),
)
PROBE_ROWS: tuple[list[str], ...] = (
    [
        "'Abc é'",
        "123",
        "123456789.123456789",
        "0.1",
        "true",
        "'2024-01-02'",
        "'2024-01-02 03:04:05.123456'",
        "'2024-01-02 03:04:05.5+02'",
        "json_parse('{\"b\":1,\"a\":[1,2.5,null]}')",
    ],
    [
        "''",
        "-7",
        "-0.0000123",
        "1e20",
        "false",
        "'1970-01-01'",
        "'1970-01-01 00:00:00'",
        "'1999-12-31 23:59:59-05'",
        "json_parse('[\"x\",{\"k\":\"v\"}]')",
    ],
    [
        "'f'",
        "0",
        "0",
        "-0.0",
        "null",
        "null",
        "null",
        "null",
        "json_parse('0.30000000000000004')",
    ],
    ["null"] * 9,
)


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _is_numeric(sql_type: str) -> bool:
    return sql_type.startswith("NUMERIC") or sql_type in INT_TYPES or sql_type in FLOAT_TYPES


def _numeric_scale(sql_type: str) -> int:
    return int(sql_type.rstrip(")").split(",")[1]) if sql_type.startswith("NUMERIC(") else 0


def _target(sql_type: str) -> str:
    return "varchar(max)" if sql_type in TEXT_TYPES else sql_type.lower()


def _sql_type(data_type: str, precision: Any, scale: Any) -> str:
    if data_type == "numeric":
        return f"NUMERIC({precision},{scale})"
    return TYPE_NAMES.get(data_type, data_type.upper())


def _canon(expr: str, sql_type: str) -> str:
    """Canonical SQL expression matching ``eva_stage1_stored_redshift.py`` v2."""
    t = sql_type
    if t in TEXT_TYPES or t in INT_TYPES or t in ("TIME", "TIMETZ"):
        return f"({expr})::varchar(max)"
    if t.startswith("NUMERIC"):
        if _numeric_scale(t) > 0:
            return f"rtrim(rtrim(({expr})::varchar(max), '0'), '.')"
        return f"({expr})::varchar(max)"
    if t in FLOAT_TYPES:
        return f"case when ({expr}) = 0 then '0' else ({expr})::varchar(max) end"
    if t == "BOOLEAN":
        return f"case when ({expr}) is null then null when ({expr}) then 'true' else 'false' end"
    if t == "DATE":
        return f"to_char({expr}, 'YYYY-MM-DD')"
    if t == "TIMESTAMP":
        return f"to_char({expr}, 'YYYY-MM-DD HH24:MI:SS.US')"
    if t == "TIMESTAMPTZ":
        return f"to_char(({expr}) at time zone 'UTC', 'YYYY-MM-DD HH24:MI:SS.US')"
    if t == "SUPER":
        return (
            f"case when ({expr}) is null then null when is_varchar({expr}) "
            f"then ({expr})::varchar(max) else json_serialize({expr}) end"
        )
    if t == "VARBYTE":
        return f"to_hex({expr})"
    return f"({expr})::varchar(max)"


def _from_super(v: str, t: str) -> str:
    if t == "SUPER":
        return v
    if t in TEXT_TYPES:
        return (
            f"case when {v} is null then null when is_varchar({v}) "
            f"then {v}::varchar(max) else json_serialize({v}) end"
        )
    if _is_numeric(t):
        return (
            f"case when json_typeof({v}) = 'number' then {v}::{_target(t)} "
            f"when is_varchar({v}) then try_cast({v}::varchar(max) as {_target(t)}) end"
        )
    if t == "BOOLEAN":
        return (
            f"case when json_typeof({v}) = 'boolean' then {v}::boolean "
            f"when is_varchar({v}) then try_cast({v}::varchar(max) as boolean) end"
        )
    return f"case when is_varchar({v}) then try_cast({v}::varchar(max) as {_target(t)}) end"


def _typed_run_expr(
    ref_type: str,
    *,
    column: str | None = None,
    run_type: str | None = None,
    json_column: str | None = None,
    json_key: str | None = None,
) -> str:
    t = ref_type
    if json_column is not None and json_key is not None:
        return _from_super(f"{_q(json_column)}.{_q(json_key)}", t)
    assert column is not None and run_type is not None
    u = run_type
    if u == t:
        return _q(column)
    if u == "SUPER":
        return _from_super(_q(column), t)
    if _is_numeric(u) and _is_numeric(t):
        return f"({_q(column)})::{_target(t)}"
    if t in TEXT_TYPES:
        return f"({_q(column)})::varchar(max)"
    if t == "SUPER":
        return f"({_q(column)})::varchar(max)::super"
    return f"try_cast(({_q(column)})::varchar(max) as {_target(t)})"


def _hash_num(h: str) -> str:
    return f"(case when {h} = 'N' then 1 else strtol(substring({h}, 1, 15), 16) end)::numeric(38,0)"


def _table_stats_sql(source: str, exprs: list[str]) -> str:
    cells = [f"coalesce(md5({e}), 'N') as h{i}" for i, e in enumerate(exprs)]
    hs = [f"h{i}" for i in range(len(exprs))]
    inner = f"select {', '.join(cells)} from {source}"
    mid = f"select {', '.join(hs)}, md5({' || '.join(hs)}) as rh from ({inner}) s"
    aggs = ["count(*)", f"coalesce(sum({_hash_num('rh')}), 0)"]
    aggs += [f"coalesce(sum({_hash_num(h)}), 0)" for h in hs]
    return f"select {', '.join(aggs)} from ({mid}) m"


_REF_CACHE_LOCK = threading.Lock()
_STAGE1_REF_CACHE: dict[tuple[Path, int, int], dict[str, Any]] = {}
_PROBE_LOCK = threading.Lock()
_VERIFIED_PROBES: set[tuple[str, str]] = set()


def _clear_stage1_caches() -> None:
    with _REF_CACHE_LOCK:
        _STAGE1_REF_CACHE.clear()
    with _PROBE_LOCK:
        _VERIFIED_PROBES.clear()


class RedshiftDestination(DestinationBackend):
    """Amazon Redshift warehouse adapter for ELT-Bench RLVR."""

    name = "redshift"
    display_name = "Redshift"
    elt_bench_destination = "redshift"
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
        for key in ("host", "port", "database", "user", "username", "password"):
            if self.config.options_dict.get(key) is not None:
                raw[key] = self.config.options_dict[key]
        user = raw.get("user") or raw.get("username")
        database = self.config.database or raw.get("database")
        if not raw.get("host") or not user or not raw.get("password") or not database:
            raise ValueError(
                "RedshiftDestination requires 'host', 'user'/'username', 'password', and 'database'"
            )
        creds = {
            "host": str(raw["host"]),
            "port": int(raw.get("port", 5439)),
            "database": str(database),
            "user": str(user),
            "password": str(raw["password"]),
        }
        self._creds = creds
        return creds

    def _open_connection(self) -> Any:
        creds = self._load_credentials()
        try:
            import redshift_connector

            conn = redshift_connector.connect(timeout=180, **creds)
        except ImportError:
            import psycopg2

            conn = psycopg2.connect(connect_timeout=60, **creds)
        conn.autocommit = True
        cur = conn.cursor()
        try:
            for stmt in SESSION_SETTINGS:
                cur.execute(stmt)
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

    def _purge_airbyte_internal(self, cursor: Any, schema_lower: str) -> None:
        raw_prefix = f"{schema_lower}_raw__stream_"
        with contextlib.suppress(Exception):
            cursor.execute(
                "SELECT table_schema, table_name FROM information_schema.tables "
                "WHERE lower(table_schema) = 'airbyte_internal'"
            )
            for schema_name, table_name in cursor.fetchall():
                if str(table_name).lower().startswith(raw_prefix):
                    cursor.execute(
                        f"DROP TABLE IF EXISTS {_q(str(schema_name))}.{_q(str(table_name))} CASCADE"
                    )

    def prepare_namespace(self, physical_schema: str) -> str:
        schema_lower = physical_schema.lower()
        schema_q = _q(schema_lower)

        cur = self._conn_main().cursor()
        try:
            cur.execute(f"DROP SCHEMA IF EXISTS {schema_q} CASCADE")
            self._purge_airbyte_internal(cur, schema_lower)
            cur.execute(f"CREATE SCHEMA {schema_q}")
        finally:
            cur.close()
        return f"{self.config.database}.{schema_lower}"

    def cleanup_namespace(self, physical_schema: str) -> None:
        schema_lower = physical_schema.lower()
        schema_q = _q(schema_lower)

        cur = self._conn_main().cursor()
        try:
            cur.execute(f"DROP SCHEMA IF EXISTS {schema_q} CASCADE")
            self._purge_airbyte_internal(cur, schema_lower)
        finally:
            cur.close()

    def rewrite_task_config(self, config_path: Path, physical_schema: str) -> None:
        with config_path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        if not isinstance(cfg, dict) or "redshift" not in cfg:
            raise ValueError(f"Expected redshift.config in {config_path}")
        dest_cfg = cfg["redshift"]["config"]
        dest_cfg["database"] = self.config.database
        dest_cfg["schema"] = physical_schema

        option_keys = (
            "host",
            "port",
            "username",
            "password",
            "s3_bucket_name",
            "s3_bucket_region",
            "access_key_id",
            "secret_access_key",
        )
        for key in option_keys:
            if self.config.options_dict.get(key) is not None:
                dest_cfg[key] = self.config.options_dict[key]

        if self.config.agent_credential_path and self.config.agent_credential_path.is_file():
            agent_creds = json.loads(self.config.agent_credential_path.read_text(encoding="utf-8"))
            for key in option_keys:
                if agent_creds.get(key) is not None:
                    dest_cfg[key] = agent_creds[key]
            if agent_creds.get("user") and not agent_creds.get("username"):
                dest_cfg["username"] = agent_creds["user"]

        if os.environ.get("ELT_REDSHIFT_AGENT_HOST"):
            dest_cfg["host"] = os.environ["ELT_REDSHIFT_AGENT_HOST"]
        if os.environ.get("ELT_REDSHIFT_AGENT_PORT"):
            dest_cfg["port"] = int(os.environ["ELT_REDSHIFT_AGENT_PORT"])
        if os.environ.get("ELT_REDSHIFT_AGENT_USER"):
            dest_cfg["username"] = os.environ["ELT_REDSHIFT_AGENT_USER"]
        if os.environ.get("ELT_REDSHIFT_AGENT_PASSWORD"):
            dest_cfg["password"] = os.environ["ELT_REDSHIFT_AGENT_PASSWORD"]

        with config_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

    def verify_schema(self, physical_schema: str) -> bool:
        schema_lower = physical_schema.lower()
        df = self._query(
            "SELECT schema_name FROM information_schema.schemata "
            f"WHERE lower(schema_name) = '{schema_lower}'"
        )
        return len(df) > 0

    def list_base_tables(self, physical_schema: str) -> list[str]:
        schema_lower = physical_schema.lower()
        df = self._query(
            "SELECT table_name FROM information_schema.tables "
            f"WHERE lower(table_schema) = '{schema_lower}' AND upper(table_type) = 'BASE TABLE'"
        )
        return [str(x) for x in df.iloc[:, 0]] if not df.empty else []

    def _probe_scope_key(self) -> str:
        if self._creds is not None and self._creds.get("host"):
            return str(self._creds["host"])
        if self.config.credential_path is not None:
            return str(self.config.credential_path.resolve())
        return self.config.database

    def _verify_probe(self, expected_hash: str) -> None:
        cache_key = (self._probe_scope_key(), expected_hash)
        with _PROBE_LOCK:
            if cache_key in _VERIFIED_PROBES:
                return
            selects: list[str] = []
            for row in PROBE_ROWS:
                cols: list[str] = []
                for (name, ty), lit in zip(PROBE_COLUMNS, row, strict=True):
                    if ty == "SUPER" and lit == "null":
                        cols.append(f"({lit})::super as {_q(name)}")
                    elif ty == "SUPER":
                        cols.append(f"{lit} as {_q(name)}")
                    else:
                        cols.append(f"({lit})::{_target(ty)} as {_q(name)}")
                selects.append("select " + ", ".join(cols))
            src = "(" + " union all ".join(selects) + ") p"
            exprs = [_canon(_q(name), ty) for name, ty in PROBE_COLUMNS]
            cur = self._conn_main().cursor()
            try:
                cur.execute(_table_stats_sql(src, exprs))
                got = str(cur.fetchone()[1])
            finally:
                cur.close()
            if got != expected_hash:
                raise RuntimeError(
                    f"Redshift stage-1 probe hash mismatch: got {got}, expected {expected_hash}. "
                    "Warehouse hashing or formatting rules have drifted from stage1_reference."
                )
            _VERIFIED_PROBES.add(cache_key)

    def _load_stage1_ref(self, ref_path: Path) -> dict[str, Any]:
        resolved = ref_path.resolve()
        st = resolved.stat()
        cache_key = (resolved, st.st_mtime_ns, st.st_size)
        with _REF_CACHE_LOCK:
            cached = _STAGE1_REF_CACHE.get(cache_key)
        if cached is not None:
            return cached
        data: dict[str, Any] = json.loads(resolved.read_text(encoding="utf-8"))
        if data.get("warehouse") not in (None, "redshift"):
            raise ValueError(
                f"Expected redshift stage1_reference, got warehouse={data.get('warehouse')!r}"
            )
        if data.get("rules_version") != RULES_VERSION:
            raise ValueError(
                f"Redshift stage1_reference rules_version {data.get('rules_version')} != {RULES_VERSION}"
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
                f"Redshift stage1_reference not found for task {task.task_name!r}: "
                f"{task.stage1_reference_path}"
            )
        ref = self._load_stage1_ref(task.stage1_reference_path)
        self._verify_probe(str(ref["probe"]["hash"]))

        task_ref_tables: dict[str, Any] = ref["tables"][task.task_name]
        schema_lower = physical_schema.lower()
        schema_q = _q(schema_lower)

        cur = self._conn_main().cursor()
        try:
            cur.execute(
                "SELECT table_name, table_type FROM information_schema.tables "
                f"WHERE lower(table_schema) = '{schema_lower}'"
            )
            table_types = {str(t).lower(): (str(t), str(ty).upper()) for t, ty in cur.fetchall()}

            cur.execute(
                "SELECT table_name, column_name, data_type, numeric_precision, numeric_scale "
                "FROM information_schema.columns "
                f"WHERE lower(table_schema) = '{schema_lower}' "
                "ORDER BY table_name, ordinal_position"
            )
            cols_by_table: dict[str, list[tuple[str, str]]] = {}
            for t_name, c_name, d_type, prec, scale in cur.fetchall():
                cols_by_table.setdefault(str(t_name).lower(), []).append(
                    (str(c_name), _sql_type(str(d_type), prec, scale))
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
            if table_type != "BASE TABLE":
                return Stage1TableResult(
                    table=table,
                    status="view_not_table",
                    reference_rows=ref_rows,
                    run_rows=None,
                    columns_total=len(names),
                    columns_matching=0,
                    has_airbyte_provenance=False,
                    error=f"Expected BASE TABLE, found {table_type}",
                )

            raw_cols = cols_by_table.get(table.lower(), [])
            has_prov = has_airbyte_provenance(c for c, _ in raw_cols)
            run_cols = {c.lower(): (c, ty) for c, ty in raw_cols if not is_meta_column(c)}
            fqn = f"{schema_q}.{_q(actual_name)}"

            typed: dict[str, str] = {}
            missing: list[str] = []
            extracted: list[str] = []
            json_cols = [c for c, ty in run_cols.values() if ty == "SUPER" and c.lower() == "data"]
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
                            f"select distinct k from {fqn} r, unpivot r.{_q(json_cols[0])} as v at k"
                        )
                        json_keys = {}
                        for (k,) in wcur.fetchall():
                            if k is not None:
                                json_keys.setdefault(str(k).lower(), str(k))
                    if json_keys and col in json_keys:
                        typed[col] = _typed_run_expr(
                            ref_type, json_column=json_cols[0], json_key=json_keys[col]
                        )
                        extracted.append(col)
                    else:
                        missing.append(col)

                exprs = [
                    _canon(typed[c], ty) if c in typed else "null::varchar" for c, ty in ref_cols
                ]
                wcur.execute(_table_stats_sql(fqn, exprs))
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
            if (found := table_types.get(tbl.lower())) is not None and found[1] == "BASE TABLE"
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
        schema_lower = physical_schema.lower()
        schema_q = _q(schema_lower)

        cur = self._conn_main().cursor()
        dropped: list[str] = []
        try:
            cur.execute(
                "SELECT table_name, table_type FROM information_schema.tables "
                f"WHERE lower(table_schema) = '{schema_lower}'"
            )
            for table_name, table_type in cur.fetchall():
                t_name = str(table_name)
                t_type = str(table_type).upper()
                if t_name.lower() in keep and t_type == "BASE TABLE":
                    continue
                kind = "VIEW" if "VIEW" in t_type else "TABLE"
                cur.execute(f"DROP {kind} IF EXISTS {schema_q}.{_q(t_name)} CASCADE")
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
        schema_lower = physical_schema.lower()
        logical_lower = logical_schema.lower()

        def _qualify(schema: str, table: str) -> str:
            target_schema = (
                schema_lower if schema.lower() in {logical_lower, schema_lower} else schema.lower()
            )
            return f"{_q(target_schema)}.{_q(table.lower())}"

        rewritten = rewrite_evaluation_sql(sql, _qualify)
        return self._query(rewritten)

    def fetch_table(self, physical_schema: str, table: str) -> pd.DataFrame:
        return self._query(f"SELECT * FROM {_q(physical_schema.lower())}.{_q(table.lower())}")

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
