"""Offline unit tests verifying Snowflake, Databricks, and Redshift destination adapters.

Confirms that all three official ELT-Bench warehouses plug into the same YAML config,
``ELTRLDatasetBuilder``, ``ELTTaskGroupBuilder``, and ``ELTRolloutEnv`` without any
changes to the training environment.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from elt_bench_rl.config import DestinationConfig, TaskSpec, load_recipe_config
from elt_bench_rl.destinations import (
    DatabricksDestination,
    RedshiftDestination,
    SnowflakeDestination,
    get_destination_backend,
    resolve_elt_bench_destination,
)
from elt_bench_rl.env import ELTRLDatasetBuilder, ELTRolloutEnv, ELTTaskGroupBuilder
from elt_bench_rl.train import build_train_config


class _FakeCursor:
    """Deterministic DB-API cursor stub recording executed SQL statements."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.executed: list[str] = []
        self.description: list[tuple[str]] | None = None
        self._rows: list[tuple[Any, ...]] = []

    def execute(self, sql: str) -> None:
        self.executed.append(sql)
        cols, rows = self._handler(sql)
        self.description = [(c,) for c in cols] if cols is not None else None
        self._rows = list(rows)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def close(self) -> None:
        return None


class _FakeConn:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.cursors: list[_FakeCursor] = []
        self.closed = False

    def cursor(self) -> _FakeCursor:
        cur = _FakeCursor(self._handler)
        self.cursors.append(cur)
        return cur

    def close(self) -> None:
        self.closed = True


def _make_fake_elt_bench_repo(root: Path, destination: str) -> Path:
    inputs_dir = {
        "snowflake": "inputs",
        "databricks": "inputs_databricks",
        "redshift": "inputs_redshift",
    }[destination]
    task_in = root / inputs_dir / "books"
    task_in.mkdir(parents=True, exist_ok=True)
    (task_in / "config.yaml").write_text(
        yaml.safe_dump({destination: {"config": {"database": "orig", "schema": "books"}}}),
        encoding="utf-8",
    )
    (task_in / "data_model.yaml").write_text("models: []\n", encoding="utf-8")
    eval_dir = root / "evaluation"
    (eval_dir / "sql" / "books").mkdir(parents=True, exist_ok=True)
    (eval_dir / "sql" / "books" / "authors.sql").write_text(
        "SELECT * FROM books.authors", encoding="utf-8"
    )
    (eval_dir / "stage1_reference").mkdir(parents=True, exist_ok=True)
    (eval_dir / "stage1_reference" / f"{destination}.json").write_text("{}", encoding="utf-8")
    (eval_dir / "table.json").write_text(json.dumps({"books": {"author": 2}}), encoding="utf-8")
    (eval_dir / "sort_key.json").write_text(
        json.dumps({"books": {"authors": ["author_id"]}}), encoding="utf-8"
    )
    gt_dir = root / "ground_truth" / f"gt_{destination}" / "books"
    gt_dir.mkdir(parents=True, exist_ok=True)
    (gt_dir / "authors.csv").write_text("author_id\n1\n", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("backend", "expected_cls", "extra_yaml"),
    [
        (
            "snowflake",
            SnowflakeDestination,
            {"role": "SYSADMIN", "warehouse": "COMPUTE_WH"},
        ),
        (
            "databricks",
            DatabricksDestination,
            {
                "hostname": "dbc-demo.cloud.databricks.com",
                "http_path": "/sql/1.0/warehouses/demo",
            },
        ),
        (
            "redshift",
            RedshiftDestination,
            {
                "host": "demo.us-west-2.redshift.amazonaws.com",
                "port": 5439,
                "s3_bucket_name": "airbyte-stage-bucket",
                "s3_bucket_region": "us-west-2",
            },
        ),
    ],
)
def test_all_three_warehouses_wire_into_training_env_from_yaml(
    tmp_path: Path,
    backend: str,
    expected_cls: type[Any],
    extra_yaml: dict[str, Any],
) -> None:
    """Switching between Snowflake, Databricks, and Redshift requires only YAML config."""
    repo_root = _make_fake_elt_bench_repo(tmp_path / f"repo_{backend}", backend)
    cred_path = tmp_path / f"{backend}_cred.json"
    cred_path.write_text("{}", encoding="utf-8")
    cfg_yaml = tmp_path / f"{backend}_train.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "elt_bench_root": str(repo_root),
                "train_tasks": ["books"],
                "destination": {
                    "backend": backend,
                    "database": "elt_rl",
                    "credential_path": str(cred_path),
                    **extra_yaml,
                },
                "sandbox": {"backend": "local"},
                "model_name": "Qwen/Qwen3-8B",
                "group_size": 2,
                "batch_size": 1,
            }
        ),
        encoding="utf-8",
    )

    recipe = load_recipe_config(cfg_yaml)
    train_cfg = build_train_config(recipe, num_steps=1, log_path_override=tmp_path / f"logs_{backend}")
    builder = train_cfg.dataset_builder
    assert isinstance(builder, ELTRLDatasetBuilder)
    assert resolve_elt_bench_destination(backend) == backend

    train_ds, eval_ds = asyncio.run(builder())
    assert eval_ds is None
    assert len(train_ds) == 1
    group_builders = train_ds.get_batch(0)
    assert len(group_builders) == 1
    gb = group_builders[0]
    assert isinstance(gb, ELTTaskGroupBuilder)
    assert gb.task.input_dir.name == "books"
    assert gb.task.ground_truth_dir.parent.name == f"gt_{backend}"
    assert gb.task.stage1_reference_path is not None
    assert gb.task.stage1_reference_path.name == f"{backend}.json"

    # Override renderer to avoid HF tokenizer download in offline tests
    gb.renderer_override = object()  # type: ignore[assignment]
    envs = asyncio.run(gb.make_envs())
    assert len(envs) == 2
    for env in envs:
        assert isinstance(env, ELTRolloutEnv)
        dest_obj = get_destination_backend(env.destination_config)
        assert isinstance(dest_obj, expected_cls)
        assert dest_obj.name == backend
        for key, val in extra_yaml.items():
            if key not in ("role", "warehouse"):
                assert env.destination_config.options_dict[key] == val


def test_databricks_destination_sql_and_stage1_content_check(tmp_path: Path) -> None:
    ref_path = tmp_path / "databricks.json"
    ref_path.write_text(
        json.dumps(
            {
                "warehouse": "databricks",
                "tables": {
                    "books": {
                        "author": {
                            "rows": 2,
                            "columns": [["AUTHOR_ID", "bigint"], ["AUTHOR_NAME", "string"]],
                            "hash": "999",
                            "column_hashes": {"AUTHOR_ID": "111", "AUTHOR_NAME": "222"},
                        },
                        "book": {
                            "rows": 3,
                            "columns": [["BOOK_ID", "bigint"]],
                            "hash": "888",
                            "column_hashes": {"BOOK_ID": "333"},
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cred_path = tmp_path / "dbx_cred.json"
    cred_path.write_text(
        json.dumps(
            {
                "hostname": "https://dbc-demo.cloud.databricks.com",
                "http_path": "/sql/1.0/warehouses/demo",
                "client_id": "cid",
                "secret": "sec",
            }
        ),
        encoding="utf-8",
    )
    agent_cred = tmp_path / "dbx_agent.json"
    agent_cred.write_text(json.dumps({"client_id": "agent_cid", "secret": "agent_sec"}), encoding="utf-8")

    dest = DatabricksDestination(
        DestinationConfig(
            backend="databricks",
            database="elt_cat",
            credential_path=cred_path,
            agent_credential_path=agent_cred,
            stage1_workers=1,
        )
    )

    executed_sql: list[str] = []

    def _handler(sql: str) -> tuple[list[str] | None, list[tuple[Any, ...]]]:
        executed_sql.append(sql)
        lower = sql.lower()
        if "information_schema.schemata" in lower:
            return ["schema_name"], [("books__r1",)]
        if "lower(table_schema) = 'airbyte_internal'" in lower:
            return ["table_schema", "table_name"], [
                ("airbyte_internal", "books__r1_raw__stream_author")
            ]
        if "information_schema.tables" in lower and "table_type" in lower:
            if "in ('managed', 'external')" in lower:
                return ["table_name"], [("author",)]
            return ["table_name", "table_type"], [
                ("author", "MANAGED"),
                ("book", "VIEW"),
                ("authors", "MANAGED"),
            ]
        if "information_schema.columns" in lower:
            return ["table_name", "column_name", "full_data_type", "ordinal_position"], [
                ("author", "author_id", "bigint", 1),
                ("author", "author_name", "string", 2),
                ("author", "_airbyte_raw_id", "string", 3),
                ("author", "_airbyte_extracted_at", "timestamp", 4),
            ]
        if "xxhash64" in lower:
            return ["cnt", "th", "c1", "c2"], [(2, "999", "111", "222")]
        if "select * from" in lower or "select id from" in lower:
            return ["id"], [(1,)]
        return None, []

    fake_conn = _FakeConn(_handler)
    dest._open_connection = lambda: fake_conn  # type: ignore[method-assign]

    assert dest.prepare_namespace("books__r1") == "elt_cat.books__r1"
    assert any("CREATE SCHEMA `elt_cat`.`books__r1`" in s for s in executed_sql)
    assert any("DROP TABLE IF EXISTS `elt_cat`.`airbyte_internal`.`books__r1_raw__stream_author`" in s for s in executed_sql)
    assert dest.verify_schema("books__r1") is True
    assert dest.list_base_tables("books__r1") == ["author"]

    # Rewrite config.yaml
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"databricks": {"config": {"database": "old", "schema": "books"}}}),
        encoding="utf-8",
    )
    dest.rewrite_task_config(cfg_path, "books__r1")
    rewritten = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["databricks"]["config"]
    assert rewritten["database"] == "elt_cat"
    assert rewritten["schema"] == "books__r1"
    assert rewritten["client_id"] == "agent_cid"
    assert rewritten["secret"] == "agent_sec"

    # Stage 1 content check: author passes (MANAGED + provenance), book fails (VIEW)
    task = TaskSpec(
        task_name="books",
        input_dir=tmp_path,
        expected_raw_tables={"author": 2, "book": 3},
        target_models=("authors",),
        sort_keys={},
        ground_truth_dir=tmp_path,
        stage1_reference_path=ref_path,
    )
    report = dest.check_stage1_content("books__r1", task, require_airbyte_provenance=True)
    assert report.tables["author"].status == "identical"
    assert report.tables["author"].has_airbyte_provenance is True
    assert report.tables["book"].status == "view_not_table"
    assert report.passed_tables == 1
    assert report.total_tables == 2
    assert report.el_pass is False

    # Non-raw drop + evaluation SQL rewrite (Unity Catalog backticks)
    dropped = dest.drop_non_raw_objects("books__r1", ["author"])
    assert set(dropped) == {"book", "authors"}
    assert any("DROP VIEW IF EXISTS `elt_cat`.`books__r1`.`book`" in s for s in executed_sql)
    assert any("DROP TABLE IF EXISTS `elt_cat`.`books__r1`.`authors`" in s for s in executed_sql)

    df = dest.query_evaluation_sql("SELECT id FROM books.authors", "books", "books__r1")
    assert list(df["id"]) == [1]
    assert any("FROM `elt_cat`.`books__r1`.`authors`" in s for s in executed_sql)

    dest.cleanup_namespace("books__r1")
    assert any("DROP SCHEMA IF EXISTS `elt_cat`.`books__r1` CASCADE" in s for s in executed_sql)
    dest.close()
    assert fake_conn.closed is True


def test_redshift_destination_sql_and_stage1_content_check(tmp_path: Path) -> None:
    ref_path = tmp_path / "redshift.json"
    ref_path.write_text(
        json.dumps(
            {
                "warehouse": "redshift",
                "rules_version": 2,
                "probe": {"hash": "2993414175150578260"},
                "tables": {
                    "books": {
                        "author": {
                            "rows": 2,
                            "columns": [["author_id", "BIGINT"], ["author_name", "VARCHAR"]],
                            "hash": "777",
                            "column_hashes": {"author_id": "101", "author_name": "202"},
                        },
                        "missing_tbl": {
                            "rows": 1,
                            "columns": [["id", "BIGINT"]],
                            "hash": "555",
                            "column_hashes": {"id": "555"},
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cred_path = tmp_path / "rs_cred.json"
    cred_path.write_text(
        json.dumps(
            {
                "host": "demo.us-west-2.redshift.amazonaws.com",
                "port": 5439,
                "database": "elt_rl",
                "username": "rs_admin",
                "password": "secret",
            }
        ),
        encoding="utf-8",
    )

    dest = RedshiftDestination(
        DestinationConfig(
            backend="redshift",
            database="elt_rl",
            credential_path=cred_path,
            stage1_workers=1,
            options=(("s3_bucket_name", "stage-bkt"), ("s3_bucket_region", "us-west-2")),
        )
    )

    executed_sql: list[str] = []

    def _handler(sql: str) -> tuple[list[str] | None, list[tuple[Any, ...]]]:
        executed_sql.append(sql)
        lower = sql.lower()
        if "union all" in lower and "strtol" in lower:
            # Probe query
            return ["cnt", "th"], [(4, "2993414175150578260")]
        if "information_schema.schemata" in lower:
            return ["schema_name"], [("books__r2",)]
        if "lower(table_schema) = 'airbyte_internal'" in lower:
            return ["table_schema", "table_name"], [
                ("airbyte_internal", "books__r2_raw__stream_author")
            ]
        if "information_schema.tables" in lower:
            if "upper(table_type) = 'base table'" in lower:
                return ["table_name"], [("author",)]
            return ["table_name", "table_type"], [
                ("author", "BASE TABLE"),
                ("authors", "BASE TABLE"),
                ("v_authors", "VIEW"),
            ]
        if "information_schema.columns" in lower:
            return [
                "table_name",
                "column_name",
                "data_type",
                "numeric_precision",
                "numeric_scale",
            ], [
                ("author", "data", "super", None, None),
                ("author", "_airbyte_raw_id", "character varying", None, None),
                ("author", "_airbyte_extracted_at", "timestamp with time zone", None, None),
            ]
        if "unpivot" in lower:
            return ["k"], [("author_id",), ("author_name",)]
        if "strtol" in lower:
            return ["cnt", "th", "c1", "c2"], [(2, "777", "101", "202")]
        if "select id from" in lower:
            return ["id"], [(42,)]
        return None, []

    fake_conn = _FakeConn(_handler)
    dest._open_connection = lambda: fake_conn  # type: ignore[method-assign]

    assert dest.prepare_namespace("books__r2") == "elt_rl.books__r2"
    assert any('CREATE SCHEMA "books__r2"' in s for s in executed_sql)
    assert dest.verify_schema("books__r2") is True
    assert dest.list_base_tables("books__r2") == ["author"]

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"redshift": {"config": {"database": "old", "schema": "books"}}}),
        encoding="utf-8",
    )
    dest.rewrite_task_config(cfg_path, "books__r2")
    rewritten = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["redshift"]["config"]
    assert rewritten["database"] == "elt_rl"
    assert rewritten["schema"] == "books__r2"
    assert rewritten["s3_bucket_name"] == "stage-bkt"
    assert rewritten["s3_bucket_region"] == "us-west-2"

    # Stage 1 content check: author extracted via SUPER `data` unpivot -> identical_via_json!
    task = TaskSpec(
        task_name="books",
        input_dir=tmp_path,
        expected_raw_tables={"author": 2, "missing_tbl": 1},
        target_models=("authors",),
        sort_keys={},
        ground_truth_dir=tmp_path,
        stage1_reference_path=ref_path,
    )
    report = dest.check_stage1_content("books__r2", task, require_airbyte_provenance=True)
    assert report.tables["author"].status == "identical_via_json"
    assert report.tables["author"].has_airbyte_provenance is True
    assert report.tables["missing_tbl"].status == "missing"
    assert report.passed_tables == 1
    assert report.total_tables == 2

    dropped = dest.drop_non_raw_objects("books__r2", ["author"])
    assert set(dropped) == {"authors", "v_authors"}
    assert any('DROP VIEW IF EXISTS "books__r2"."v_authors" CASCADE' in s for s in executed_sql)
    assert any('DROP TABLE IF EXISTS "books__r2"."authors" CASCADE' in s for s in executed_sql)

    df = dest.query_evaluation_sql("SELECT id FROM books.authors", "books", "books__r2")
    assert list(df["id"]) == [42]
    assert any('FROM "books__r2"."authors"' in s for s in executed_sql)

    dest.cleanup_namespace("books__r2")
    assert any('DROP SCHEMA IF EXISTS "books__r2" CASCADE' in s for s in executed_sql)
    dest.close()
    assert fake_conn.closed is True
