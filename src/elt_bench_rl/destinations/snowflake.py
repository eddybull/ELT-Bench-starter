"""Snowflake destination backend for ELT-Bench RLVR.

Implements isolated per-rollout schema management (including ``AIRBYTE_INTERNAL``
raw-table cleanup), logical-to-physical evaluation SQL rewriting, non-raw object
teardown before dbt replay, and ``RULES_VERSION = 3`` order-independent
``HASH_AGG`` Stage-1 content verification against ``stage1_reference/snowflake.json``.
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

# Must match ELT-Bench/evaluation/eva_stage1_stored.py (RULES_VERSION = 3)
RULES_VERSION = 3
SESSION_PARAMETERS: dict[str, Any] = {
    "TIMEZONE": "UTC",
    "TIMESTAMP_OUTPUT_FORMAT": "YYYY-MM-DD HH24:MI:SS.FF9 TZHTZM",
    "TIMESTAMP_NTZ_OUTPUT_FORMAT": "YYYY-MM-DD HH24:MI:SS.FF9",
    "DATE_OUTPUT_FORMAT": "YYYY-MM-DD",
    "BINARY_OUTPUT_FORMAT": "HEX",
    "USE_CACHED_RESULT": False,
    "STATEMENT_TIMEOUT_IN_SECONDS": 120,
}
TEXT_TYPES = ("TEXT", "VARCHAR", "STRING")
JSON_TYPES = ("VARIANT", "OBJECT", "ARRAY")

PROBE_ROWS = [
    "('Abc é', 123, 0.1, 1e20, 123456789.123456789, true, '2024-01-02', "
    "'2024-01-02 03:04:05.123456789', '2024-01-02 03:04:05.5 +02:00', '{\"b\":1,\"a\":[1,2.5,null]}')",
    "('', -7, -0.0000123, 3, 0.30000000000000004, false, '1970-01-01', "
    "'1970-01-01 00:00:00', '1999-12-31 23:59:59 -05:00', '[\"x\",{\"k\":\"v\"}]')",
    "('f', 0, 0.12345678901234567, -0.0, 1.0000000000000002, null, null, null, null, null)",
    "(null, null, null, null, null, null, null, null, null, null)",
]
PROBE_COLUMNS = [
    ("T", "TEXT", "column1::varchar"),
    ("N", "NUMBER(38,0)", "column2::number(38,0)"),
    ("F1", "FLOAT", "column3::float"),
    ("F2", "FLOAT", "column4::float"),
    ("F3", "FLOAT", "column5::float"),
    ("B", "BOOLEAN", "column6::boolean"),
    ("D", "DATE", "column7::date"),
    ("TS", "TIMESTAMP_NTZ", "column8::timestamp_ntz"),
    ("TZ", "TIMESTAMP_TZ", "column9::timestamp_tz"),
    ("V", "VARIANT", "parse_json(column10)"),
]


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _is_numeric(sql_type: str) -> bool:
    t = sql_type.upper()
    return t.startswith("NUMBER") or t == "FLOAT"


def _canon(expr: str, sql_type: str) -> str:
    """Canonical SQL expression matching ``eva_stage1_stored.py`` v3."""
    t = sql_type.upper()
    if t in TEXT_TYPES:
        return f"({expr})::varchar"
    if t.startswith("NUMBER"):
        return f"to_varchar({expr})"
    if t == "FLOAT":
        return (
            f"case when {expr} = 0 then '0' "
            f"when not (abs({expr}) between 2.2250738585072014e-308 and 1.7976931348623157e308) "
            f"then to_varchar({expr}) "
            f"else replace(to_varchar({expr}, '9.99999999999999EE'), ' ', '') end"
        )
    if t == "BOOLEAN":
        return f"case when ({expr}) is null then null when ({expr}) then 'true' else 'false' end"
    if t == "DATE":
        return f"to_varchar({expr}, 'YYYY-MM-DD')"
    if t == "TIME":
        return f"to_varchar({expr}, 'HH24:MI:SS.FF9')"
    if t == "TIMESTAMP_NTZ":
        return f"to_varchar({expr}, 'YYYY-MM-DD HH24:MI:SS.FF9')"
    if t in ("TIMESTAMP_TZ", "TIMESTAMP_LTZ"):
        return (
            f"to_varchar(convert_timezone('UTC', {expr})::timestamp_ntz, "
            f"'YYYY-MM-DD HH24:MI:SS.FF9')"
        )
    if t in JSON_TYPES:
        return f"to_json({expr})"
    if t == "BINARY":
        return f"hex_encode({expr})"
    return f"to_varchar({expr})"


def _from_variant(v: str, t: str) -> str:
    if t in JSON_TYPES:
        return v
    if t in TEXT_TYPES:
        return f"to_varchar({v})"
    if _is_numeric(t):
        return (
            f"iff(is_integer({v}) or is_decimal({v}) or is_double({v}), "
            f"{v}::{t}, try_cast(to_varchar({v}) as {t}))"
        )
    if t == "BOOLEAN":
        return f"iff(is_boolean({v}), {v}::boolean, try_cast(to_varchar({v}) as boolean))"
    return f"try_cast(to_varchar({v}) as {t})"


def _typed_run_expr(
    ref_type: str,
    *,
    column: str | None = None,
    run_type: str | None = None,
    json_column: str | None = None,
    json_key: str | None = None,
) -> str:
    t = ref_type.upper()
    if json_column is not None and json_key is not None:
        return _from_variant(f"strip_null_value({_q(json_column)}:{_q(json_key)})", t)
    assert column is not None and run_type is not None
    u = run_type.upper()
    if u == t:
        return _q(column)
    if u in JSON_TYPES:
        return _from_variant(_q(column), t)
    if _is_numeric(u) and _is_numeric(t):
        return f"{_q(column)}::{t}"
    if t in TEXT_TYPES:
        return f"to_varchar({_q(column)})"
    if t in JSON_TYPES:
        return f"try_parse_json(to_varchar({_q(column)}))"
    return f"try_cast(to_varchar({_q(column)}) as {t})"


def _table_stats_sql(fqn: str, exprs: list[str]) -> str:
    col_hashes = ", ".join(f"hash_agg({e})" for e in exprs)
    return f"select count(*), hash_agg({', '.join(exprs)}), {col_hashes} from {fqn}"


_REF_CACHE_LOCK = threading.Lock()
_STAGE1_REF_CACHE: dict[tuple[Path, int, int], dict[str, Any]] = {}
_PROBE_LOCK = threading.Lock()
_VERIFIED_PROBES: set[tuple[str, str]] = set()


def _clear_stage1_caches() -> None:
    with _REF_CACHE_LOCK:
        _STAGE1_REF_CACHE.clear()
    with _PROBE_LOCK:
        _VERIFIED_PROBES.clear()


class SnowflakeDestination(DestinationBackend):
    """Snowflake warehouse adapter for ELT-Bench RLVR."""

    name = "snowflake"
    display_name = "Snowflake"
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
            conn = self._open_connection(utc_session=True)
            with self._pool_lock:
                self._all_pooled_conns.append(conn)
            return conn

    def _checkin_stage1_conn(self, conn: Any) -> None:
        self._stage1_pool.put(conn)

    def _load_credentials(self) -> dict[str, Any]:
        if self._creds is not None:
            return self._creds
        if self.config.credential_path is None:
            raise ValueError("SnowflakeDestination requires DestinationConfig.credential_path")
        raw = json.loads(self.config.credential_path.read_text(encoding="utf-8"))
        creds = {
            k: raw[k]
            for k in ("account", "user", "password", "role", "warehouse")
            if raw.get(k)
        }
        if "user" not in creds and raw.get("username"):
            creds["user"] = raw["username"]
        if self.config.role:
            creds["role"] = self.config.role
        if self.config.warehouse:
            creds["warehouse"] = self.config.warehouse
        self._creds = creds
        return creds

    def _open_connection(self, *, utc_session: bool = False) -> Any:
        import snowflake.connector

        kwargs: dict[str, Any] = {
            "login_timeout": 60,
            **self._load_credentials(),
        }
        if utc_session:
            kwargs["session_parameters"] = SESSION_PARAMETERS
        return snowflake.connector.connect(**kwargs)

    def _resolve_agent_role(self, explicit_role: str | None = None) -> str:
        """Resolve the Snowflake role granted ownership of rollout schemas."""
        if explicit_role is not None:
            return explicit_role
        if os.environ.get("ELT_SNOWFLAKE_AGENT_ROLE"):
            return os.environ["ELT_SNOWFLAKE_AGENT_ROLE"]
        if self.config.agent_credential_path and self.config.agent_credential_path.is_file():
            agent_creds = json.loads(self.config.agent_credential_path.read_text(encoding="utf-8"))
            if agent_creds.get("role"):
                return str(agent_creds["role"])
        return "AIRBYTE_ROLE"

    def _conn_main(self) -> Any:
        if self._conn is None:
            self._conn = self._open_connection(utc_session=True)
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

    def _purge_airbyte_internal(self, cursor: Any, database_upper: str, schema_upper: str) -> None:
        """Drop ``AIRBYTE_INTERNAL.<SCHEMA>_RAW__STREAM_*`` leftovers."""
        db_q = _q(database_upper)
        cursor.execute(f"SHOW TABLES IN DATABASE {db_q}")
        cols = [str(d[0]).lower() for d in (cursor.description or [])]
        name_idx = cols.index("name") if "name" in cols else 1
        schema_idx = cols.index("schema_name") if "schema_name" in cols else 3
        raw_prefix = f"{schema_upper}_RAW__STREAM_"
        for row in cursor.fetchall():
            table_name, schema_name = str(row[name_idx]), str(row[schema_idx])
            if schema_name.upper() == "AIRBYTE_INTERNAL" and table_name.upper().startswith(
                raw_prefix
            ):
                cursor.execute(
                    f"DROP TABLE IF EXISTS {db_q}.{_q(schema_name)}.{_q(table_name)}"
                )

    def prepare_namespace(
        self,
        physical_schema: str,
        *,
        destination_role: str | None = None,
    ) -> str:
        db_upper = self.config.database.upper()
        schema_upper = physical_schema.upper()
        db_q, schema_q = _q(db_upper), _q(schema_upper)
        resolved_role = self._resolve_agent_role(destination_role)

        cur = self._conn_main().cursor()
        try:
            cur.execute(f"CREATE DATABASE IF NOT EXISTS {db_q}")
            cur.execute(f"DROP SCHEMA IF EXISTS {db_q}.{schema_q} CASCADE")
            self._purge_airbyte_internal(cur, db_upper, schema_upper)
            cur.execute(f"CREATE SCHEMA {db_q}.{schema_q}")
            if resolved_role:
                role_upper = resolved_role.upper()
                role_q = _q(role_upper)
                cur.execute(f"GRANT USAGE, CREATE SCHEMA ON DATABASE {db_q} TO ROLE {role_q}")
                cur.execute(f"GRANT OWNERSHIP ON SCHEMA {db_q}.{schema_q} TO ROLE {role_q}")
                # Airbyte destination-snowflake writes raw staging tables into lowercase
                # `"airbyte_internal"`. Ensure it exists and is owned by `destination_role`
                # so parallel sync jobs never race or fail on stale ownership.
                raw_schema_q = _q("airbyte_internal")
                cur.execute(f"SHOW SCHEMAS LIKE 'airbyte_internal' IN DATABASE {db_q}")
                cols = [str(d[0]).lower() for d in (cur.description or [])]
                name_idx = cols.index("name") if "name" in cols else 1
                owner_idx = cols.index("owner") if "owner" in cols else 5
                raw_rows = [r for r in cur.fetchall() if str(r[name_idx]) == "airbyte_internal"]
                if not raw_rows:
                    try:
                        cur.execute(f"CREATE SCHEMA IF NOT EXISTS {db_q}.{raw_schema_q}")
                    except Exception as exc:
                        if "already exists" in str(exc).lower():
                            raise PermissionError(
                                f'Schema {db_q}.{raw_schema_q} already exists under another role '
                                f"without privileges for {role_upper}/SYSADMIN. Drop it once as "
                                f"ACCOUNTADMIN: DROP SCHEMA IF EXISTS {db_q}.{raw_schema_q} CASCADE;"
                            ) from exc
                        raise
                    cur.execute(
                        f"GRANT OWNERSHIP ON SCHEMA {db_q}.{raw_schema_q} "
                        f"TO ROLE {role_q} COPY CURRENT GRANTS"
                    )
                elif str(raw_rows[0][owner_idx]).upper() != role_upper:
                    cur.execute(
                        f"GRANT OWNERSHIP ON SCHEMA {db_q}.{raw_schema_q} "
                        f"TO ROLE {role_q} COPY CURRENT GRANTS"
                    )
        finally:
            cur.close()
        return f"{db_upper}.{schema_upper}"

    def cleanup_namespace(self, physical_schema: str) -> None:
        db_upper = self.config.database.upper()
        schema_upper = physical_schema.upper()
        db_q, schema_q = _q(db_upper), _q(schema_upper)

        cur = self._conn_main().cursor()
        try:
            cur.execute(f"DROP SCHEMA IF EXISTS {db_q}.{schema_q} CASCADE")
            self._purge_airbyte_internal(cur, db_upper, schema_upper)
        finally:
            cur.close()

    def rewrite_task_config(self, config_path: Path, physical_schema: str) -> None:
        with config_path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        if not isinstance(cfg, dict) or "snowflake" not in cfg:
            raise ValueError(f"Expected snowflake.config in {config_path}")
        dest_cfg = cfg["snowflake"]["config"]
        dest_cfg["database"] = self.config.database
        dest_cfg["schema"] = physical_schema

        # Upstream write_config.py only substitutes `account`, leaving the template
        # placeholder `Snowflake@123` for AIRBYTE_USER. Overlay least-privilege
        # agent credentials when configured via agent_credential_path or env var.
        if self.config.agent_credential_path and self.config.agent_credential_path.is_file():
            agent_creds = json.loads(self.config.agent_credential_path.read_text(encoding="utf-8"))
            for key in ("account", "username", "password", "role", "warehouse"):
                if agent_creds.get(key):
                    dest_cfg[key] = agent_creds[key]
            if agent_creds.get("user") and not agent_creds.get("username"):
                dest_cfg["username"] = agent_creds["user"]
        if os.environ.get("ELT_SNOWFLAKE_AGENT_USER"):
            dest_cfg["username"] = os.environ["ELT_SNOWFLAKE_AGENT_USER"]
        if os.environ.get("ELT_SNOWFLAKE_AGENT_PASSWORD"):
            dest_cfg["password"] = os.environ["ELT_SNOWFLAKE_AGENT_PASSWORD"]
        if os.environ.get("ELT_SNOWFLAKE_AGENT_ROLE"):
            dest_cfg["role"] = os.environ["ELT_SNOWFLAKE_AGENT_ROLE"]

        with config_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

    def verify_schema(self, physical_schema: str) -> bool:
        db_upper = self.config.database.upper()
        df = self._query(
            f"SELECT schema_name FROM {_q(db_upper)}.information_schema.schemata "
            f"WHERE schema_name = '{physical_schema.upper()}'"
        )
        return len(df) > 0

    def list_base_tables(self, physical_schema: str) -> list[str]:
        db_upper = self.config.database.upper()
        df = self._query(
            f"SELECT table_name FROM {_q(db_upper)}.information_schema.tables "
            f"WHERE table_schema = '{physical_schema.upper()}' AND table_type = 'BASE TABLE'"
        )
        return [str(x) for x in df.iloc[:, 0]] if not df.empty else []

    def _probe_scope_key(self) -> str:
        if self._creds is not None and self._creds.get("account"):
            return str(self._creds["account"])
        if self.config.credential_path is not None:
            return str(self.config.credential_path.resolve())
        return self.config.database

    def _verify_probe(self, expected_hash: str) -> None:
        cache_key = (self._probe_scope_key(), expected_hash)
        with _PROBE_LOCK:
            if cache_key in _VERIFIED_PROBES:
                return
            typed = ", ".join(f"{cast} as {_q(name)}" for name, _, cast in PROBE_COLUMNS)
            exprs = [_canon(_q(name), ty) for name, ty, _ in PROBE_COLUMNS]
            src = f"(select {typed} from values {', '.join(PROBE_ROWS)})"
            cur = self._conn_main().cursor()
            try:
                cur.execute(f"select hash_agg({', '.join(exprs)}) from {src}")
                got = str(cur.fetchone()[0])
            finally:
                cur.close()
            if got != expected_hash:
                raise RuntimeError(
                    f"Snowflake stage-1 probe hash mismatch: got {got}, expected {expected_hash}. "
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
        if data.get("rules_version") != RULES_VERSION:
            raise ValueError(
                f"stage1_reference rules_version {data.get('rules_version')} != {RULES_VERSION}"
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
                f"Snowflake stage1_reference not found for task {task.task_name!r}: "
                f"{task.stage1_reference_path}"
            )
        ref = self._load_stage1_ref(task.stage1_reference_path)
        self._verify_probe(str(ref["probe"]["hash"]))

        task_ref_tables: dict[str, Any] = ref["tables"][task.task_name]
        db_upper = self.config.database.upper()
        schema_upper = physical_schema.upper()
        db_q, schema_q = _q(db_upper), _q(schema_upper)

        cur = self._conn_main().cursor()
        try:
            cur.execute(
                f"select table_name, table_type from {db_q}.information_schema.tables "
                f"where table_schema = '{schema_upper}'"
            )
            table_types = {str(t).lower(): (str(t), str(ty).upper()) for t, ty in cur.fetchall()}

            cur.execute(
                "select table_name, column_name, data_type, numeric_precision, numeric_scale "
                f"from {db_q}.information_schema.columns "
                f"where table_schema = '{schema_upper}' order by table_name, ordinal_position"
            )
            cols_by_table: dict[str, list[tuple[str, str]]] = {}
            for t_name, c_name, d_type, prec, scale in cur.fetchall():
                sql_type = (
                    f"NUMBER({prec},{scale})" if d_type == "NUMBER" and prec is not None else d_type
                )
                cols_by_table.setdefault(str(t_name).lower(), []).append((str(c_name), str(sql_type)))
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
            run_cols = {c.upper(): (c, ty) for c, ty in raw_cols if not is_meta_column(c)}
            fqn = f"{db_q}.{schema_q}.{_q(actual_name)}"

            typed: dict[str, str] = {}
            missing: list[str] = []
            extracted: list[str] = []
            json_cols = [
                c for c, ty in run_cols.values() if ty in ("VARIANT", "OBJECT") and c.upper() == "DATA"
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
                            f"select distinct f.key from {fqn} r, "
                            f"lateral flatten(input => r.{_q(json_cols[0])}) f"
                        )
                        json_keys = {str(k).upper(): str(k) for (k,) in wcur.fetchall()}
                    if json_keys and col in json_keys:
                        typed[col] = _typed_run_expr(
                            ref_type, json_column=json_cols[0], json_key=json_keys[col]
                        )
                        extracted.append(col)
                    else:
                        missing.append(col)

                exprs = [_canon(typed[c], ty) if c in typed else "null" for c, ty in ref_cols]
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
        keep = {t.upper() for t in raw_tables}
        db_upper = self.config.database.upper()
        schema_upper = physical_schema.upper()
        db_q, schema_q = _q(db_upper), _q(schema_upper)

        cur = self._conn_main().cursor()
        dropped: list[str] = []
        try:
            cur.execute(
                f"SELECT table_name, table_type FROM {db_q}.information_schema.tables "
                f"WHERE table_schema = '{schema_upper}'"
            )
            for table_name, table_type in cur.fetchall():
                t_name = str(table_name)
                t_type = str(table_type).upper()
                if t_name.upper() in keep and t_type == "BASE TABLE":
                    continue
                kind = "VIEW" if "VIEW" in t_type else "TABLE"
                cur.execute(f"DROP {kind} IF EXISTS {db_q}.{schema_q}.{_q(t_name)}")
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
        db_upper = self.config.database.upper()
        schema_upper = physical_schema.upper()
        logical_lower = logical_schema.lower()
        physical_lower = physical_schema.lower()

        def _qualify(schema: str, table: str) -> str:
            target_schema = (
                schema_upper if schema.lower() in {logical_lower, physical_lower} else schema
            )
            return f"{db_upper}.{target_schema}.{table}"

        rewritten = rewrite_evaluation_sql(sql, _qualify)
        return self._query(rewritten)

    def fetch_table(self, physical_schema: str, table: str) -> pd.DataFrame:
        db_upper = self.config.database.upper()
        schema_upper = physical_schema.upper()
        return self._query(f"SELECT * FROM {db_upper}.{schema_upper}.{table}")

    def close(self) -> None:
        with self._pool_lock:
            pooled = list(self._all_pooled_conns)
            self._all_pooled_conns.clear()
        while True:
            try:
                self._stage1_pool.get_nowait()
            except queue.Empty:
                break
        for c in pooled:
            with contextlib.suppress(Exception):
                c.close()
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
