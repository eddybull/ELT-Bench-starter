"""Unit tests for the credential-free LocalDuckDBDestination backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import duckdb
import pytest

from elt_bench_rl.config import DestinationConfig, TaskSpec
from elt_bench_rl.destinations import (
    LocalDuckDBDestination,
    SnowflakeDestination,
    get_destination_backend,
)


def test_namespace_lifecycle_and_config_rewrite(
    local_dest_config: DestinationConfig,
    tmp_path: Path,
) -> None:
    dest = get_destination_backend(local_dest_config)
    assert isinstance(dest, LocalDuckDBDestination)

    schema = "mini_books__r001"
    fqn = dest.prepare_namespace(schema)
    assert fqn == "elt_test.mini_books__r001"
    assert dest.verify_schema(schema)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("local_duckdb:\n  config: {}\n", encoding="utf-8")
    dest.rewrite_task_config(cfg_path, schema)
    text = cfg_path.read_text(encoding="utf-8")
    assert schema in text
    assert str(dest.db_path(schema)) in text

    dest.cleanup_namespace(schema)
    assert not dest.verify_schema(schema)
    dest.close()


def test_stage1_rejects_dummy_rows_views_and_missing_provenance(
    local_dest_config: DestinationConfig,
    mini_books_task: TaskSpec,
) -> None:
    dest = LocalDuckDBDestination(local_dest_config)
    schema = "mini_books__r_hack"
    dest.prepare_namespace(schema)
    db_file = dest.db_path(schema)

    conn = duckdb.connect(str(db_file))
    try:
        # 1. Dummy rows in `authors` (exact row count = 3, bogus values)
        conn.execute(
            f'CREATE TABLE "{schema}"."authors" '
            "(author_id VARCHAR, author_name VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
        )
        conn.executemany(
            f'INSERT INTO "{schema}"."authors" VALUES (?, ?, ?, ?)',
            [
                ("999", "Fake1", "id1", "t1"),
                ("998", "Fake2", "id2", "t1"),
                ("997", "Fake3", "id3", "t1"),
            ],
        )
        # 2. Correct data in `books`, but missing Airbyte provenance
        conn.execute(
            f'CREATE TABLE "{schema}"."books" '
            "(book_id VARCHAR, author_id VARCHAR, title VARCHAR, pages VARCHAR, price VARCHAR)"
        )
        conn.executemany(
            f'INSERT INTO "{schema}"."books" VALUES (?, ?, ?, ?, ?)',
            [
                ("10", "1", "Alpha", "100", "12.50"),
                ("11", "1", "Beta", "200", "17.50"),
                ("12", "2", "Gamma", "300", "20.00"),
            ],
        )
        # 3. `orders` created as a VIEW instead of a BASE TABLE
        conn.execute(
            f'CREATE VIEW "{schema}"."orders" AS '
            "SELECT '100' AS order_id, '10' AS book_id, '2' AS quantity"
        )
    finally:
        conn.close()

    report_with_prov = dest.check_stage1_content(
        schema, mini_books_task, require_airbyte_provenance=True
    )
    assert not report_with_prov.el_pass
    assert report_with_prov.tables["authors"].status == "different"
    assert report_with_prov.tables["books"].status == "missing_provenance"
    assert report_with_prov.tables["orders"].status == "view_not_table"

    report_no_prov = dest.check_stage1_content(
        schema, mini_books_task, require_airbyte_provenance=False
    )
    assert report_no_prov.tables["books"].status == "identical"
    assert report_no_prov.passed_tables == 1

    dest.cleanup_namespace(schema)
    dest.close()


def test_drop_non_raw_objects_and_eval_sql_rewrite(
    local_dest_config: DestinationConfig,
) -> None:
    dest = LocalDuckDBDestination(local_dest_config)
    schema = "mini_books__r_drop"
    dest.prepare_namespace(schema)
    db_file = dest.db_path(schema)

    conn = duckdb.connect(str(db_file))
    try:
        conn.execute(f'CREATE TABLE "{schema}"."authors" (author_id INT, author_name VARCHAR)')
        conn.execute(f"INSERT INTO \"{schema}\".\"authors\" VALUES (1, 'Alice')")
        conn.execute(f'CREATE TABLE "{schema}"."author_stats" (author_id INT, num_books INT)')
        conn.execute(f'INSERT INTO "{schema}"."author_stats" VALUES (1, 99)')
        conn.execute(
            f'CREATE VIEW "{schema}"."sneaky_view" AS SELECT * FROM "{schema}"."authors"'
        )
    finally:
        conn.close()

    df = dest.query_evaluation_sql(
        "SELECT * FROM mini_books.author_stats ORDER BY author_id;",
        logical_schema="mini_books",
        physical_schema=schema,
    )
    assert len(df) == 1
    assert int(df.iloc[0]["num_books"]) == 99

    dropped = dest.drop_non_raw_objects(schema, raw_tables=["authors"])
    assert set(dropped) == {"author_stats", "sneaky_view"}
    assert dest.list_base_tables(schema) == ["authors"]

    dest.cleanup_namespace(schema)
    dest.close()


def test_snowflake_stage1_rejects_duplicate_rows_with_colliding_hash_agg(
    tmp_path: Path,
) -> None:
    """HASH_AGG uses XOR, so 3x duplicated rows keep the same hash; COUNT(*) must reject them."""
    ref_path = tmp_path / "snowflake.json"
    ref_path.write_text(
        json.dumps(
            {
                "rules_version": 3,
                "probe": {"hash": "probe-ok"},
                "tables": {
                    "books": {
                        "address": {
                            "rows": 1000,
                            "columns": [["ADDRESS_ID", "NUMBER(38,0)"], ["CITY", "TEXT"]],
                            "hash": "99999",
                            "column_hashes": {"ADDRESS_ID": "111", "CITY": "222"},
                        },
                        "country": {
                            "rows": 200,
                            "columns": [["COUNTRY_ID", "NUMBER(38,0)"]],
                            "hash": "88888",
                            "column_hashes": {"COUNTRY_ID": "333"},
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    task = TaskSpec(
        task_name="books",
        input_dir=tmp_path,
        expected_raw_tables={"address": 1000, "country": 200},
        target_models=("authors",),
        sort_keys={},
        ground_truth_dir=tmp_path,
        stage1_reference_path=ref_path,
    )

    dest = SnowflakeDestination(
        DestinationConfig(backend="snowflake", database="elt_rl", stage1_workers=1)
    )
    dest._verify_probe = lambda expected_hash: None  # type: ignore[method-assign]

    main_cur = MagicMock()
    main_cur.fetchall.side_effect = [
        [("ADDRESS", "BASE TABLE"), ("COUNTRY", "BASE TABLE")],
        [
            ("ADDRESS", "ADDRESS_ID", "NUMBER", 38, 0),
            ("ADDRESS", "CITY", "TEXT", None, None),
            ("ADDRESS", "_AIRBYTE_RAW_ID", "TEXT", None, None),
            ("ADDRESS", "_AIRBYTE_EXTRACTED_AT", "TIMESTAMP_TZ", None, None),
            ("COUNTRY", "COUNTRY_ID", "NUMBER", 38, 0),
            ("COUNTRY", "_AIRBYTE_RAW_ID", "TEXT", None, None),
            ("COUNTRY", "_AIRBYTE_EXTRACTED_AT", "TIMESTAMP_TZ", None, None),
        ],
    ]
    main_conn = MagicMock()
    main_conn.cursor.return_value = main_cur
    dest._conn = main_conn

    worker_cur = MagicMock()
    # `address`: 3x duplicated rows (3000 instead of 1000) with XOR-colliding identical hash!
    # `country`: exact 200 rows with matching hash!
    worker_cur.fetchone.side_effect = [
        (3000, "99999", "111", "222"),
        (200, "88888", "333"),
    ]
    worker_conn = MagicMock()
    worker_conn.cursor.return_value = worker_cur

    def _fake_open_connection(*, utc_session: bool = False) -> Any:
        del utc_session
        return worker_conn

    dest._open_connection = _fake_open_connection  # type: ignore[method-assign]

    report = dest.check_stage1_content(
        "books__r_dup",
        task,
        require_airbyte_provenance=True,
    )
    assert report.tables["address"].status == "different"
    assert not report.tables["address"].passed
    assert report.tables["address"].run_rows == 3000
    assert report.tables["country"].status == "identical"
    assert report.tables["country"].passed
    assert report.passed_tables == 1
    assert not report.el_pass


def test_snowflake_timeout_and_custom_agent_role_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from elt_bench_rl.destinations.snowflake import SESSION_PARAMETERS

    assert int(SESSION_PARAMETERS["STATEMENT_TIMEOUT_IN_SECONDS"]) > 0

    monkeypatch.delenv("ELT_SNOWFLAKE_AGENT_ROLE", raising=False)
    default_dest = SnowflakeDestination(DestinationConfig(backend="snowflake", database="elt_rl"))
    assert default_dest._resolve_agent_role() == "AIRBYTE_ROLE"

    agent_cred = tmp_path / "agent_sf_credential.json"
    agent_cred.write_text(json.dumps({"role": "CUSTOM_AGENT_ROLE"}), encoding="utf-8")
    cred_dest = SnowflakeDestination(
        DestinationConfig(
            backend="snowflake",
            database="elt_rl",
            agent_credential_path=agent_cred,
        )
    )
    assert cred_dest._resolve_agent_role() == "CUSTOM_AGENT_ROLE"

    monkeypatch.setenv("ELT_SNOWFLAKE_AGENT_ROLE", "ENV_AGENT_ROLE")
    assert cred_dest._resolve_agent_role() == "ENV_AGENT_ROLE"
    assert cred_dest._resolve_agent_role("EXPLICIT_ROLE") == "EXPLICIT_ROLE"
