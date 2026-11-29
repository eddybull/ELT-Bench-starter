"""GRADING TEST #3: Live 1-step Tinker RL optimization using execution-derived rewards.

Includes two tests:
- **3A (local DuckDB):** ``test_single_tinker_rl_optimization_step`` (``@pytest.mark.tinker``)
  Runs 1 GRPO optimization step on the local DuckDB + ``dbt-duckdb`` ``mini_books`` fixture.
- **3B (live Snowflake):** ``test_single_tinker_rl_optimization_step_snowflake_books``
  (``@pytest.mark.credentialed`` + ``@pytest.mark.tinker``)
  Runs 1 GRPO optimization step (``group_size=2`` concurrent Docker + Airbyte + Snowflake
  rollouts) on the official ELT-Bench ``books`` task and verifies full teardown.

Examples::

    # 3A: fast local DuckDB RL step
    ELT_TEST_MODEL="thinkingmachines/Inkling-2-Mini:peft:65536:free" \
        pytest -v -s -m "tinker and not credentialed" tests/test_tinker_rl_step.py

    # 3B: live Snowflake + Airbyte + Docker RL step on official `books`
    ELT_TEST_MODEL="thinkingmachines/Inkling-2-Mini:peft:65536:free" \
        pytest -v -s -m "credentialed and tinker" tests/test_tinker_rl_step.py
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from tinker_cookbook.rl import train as rl_train

from elt_bench_rl.config import DestinationConfig, SandboxConfig, load_recipe_config
from elt_bench_rl.destinations import SnowflakeDestination
from elt_bench_rl.grader.provenance import _build_auth_headers, _paginated_get
from elt_bench_rl.sandbox.docker import _resolve_docker_bin
from elt_bench_rl.train import build_train_config

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CONFIG_PATH = REPO_ROOT / "configs" / "tinker_rl_smoke.yaml"
SNOWFLAKE_CONFIG_PATH = REPO_ROOT / "configs" / "snowflake_books.yaml"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _assert_step0_metrics_and_checkpoint(
    log_dir: Path,
    *,
    label: str,
    expected_episodes: int,
    require_nonzero_reward: bool = False,
) -> dict[str, Any]:
    metrics_files = list(log_dir.rglob("metrics.jsonl"))
    assert metrics_files, f"Expected metrics.jsonl under {log_dir}"
    metric_rows = _load_jsonl(metrics_files[0])
    step0_rows = [r for r in metric_rows if r.get("progress/batch") == 0]
    assert step0_rows, f"Expected progress/batch == 0 row in {metrics_files[0]}: {metric_rows}"
    step0 = step0_rows[0]
    print(f"\n--- Tinker RL step 0 metrics ({label}) ---")
    for k in sorted(step0):
        print(f"  {k}: {step0[k]}")

    # Confirm execution-derived ELTGrader metrics flowed into RL training
    assert float(step0.get("optim/lr", 0.0)) > 0.0
    assert int(step0.get("env/all/total_episodes", 0)) == expected_episodes
    assert any(k.endswith("/el_table_frac") or k == "el_table_frac" for k in step0), (
        f"Missing ELTGrader el_table_frac metric in step 0: {sorted(step0)}"
    )
    assert any(k.endswith("/grading_seconds") or k == "grading_seconds" for k in step0), (
        f"Missing ELTGrader grading_seconds metric in step 0: {sorted(step0)}"
    )
    assert any(k.endswith("/turns") or k == "turns" for k in step0), (
        f"Missing ELTGrader turns metric in step 0: {sorted(step0)}"
    )
    reward_keys = [k for k in step0 if k.startswith("env/all/reward")]
    assert reward_keys, f"Missing env/all/reward metric in step 0: {sorted(step0)}"
    assert float(step0.get("env/all/grading_error", 0.0)) == 0.0
    if require_nonzero_reward:
        mean_reward = float(step0.get("env/all/reward/total", step0.get("env/all/reward", 0.0)))
        assert mean_reward > 0.0, (
            f"Expected positive execution-derived reward in step 0, got {mean_reward}"
        )

    # Confirm forward_backward + optim_step ran on real tokens and saved final checkpoint
    assert int(step0.get("tokens/trained", 0)) > 0, (
        f"Expected tokens/trained > 0 proving forward_backward + optim_step ran: {sorted(step0)}"
    )
    ckpt_files = list(log_dir.rglob("checkpoints.jsonl"))
    assert ckpt_files, f"Expected checkpoints.jsonl under {log_dir}"
    ckpt_rows = _load_jsonl(ckpt_files[0])
    assert len(ckpt_rows) >= 1, f"Expected at least 1 saved checkpoint in {ckpt_files[0]}"
    return step0


def _snapshot_snowflake_and_runtime_resources(
    dest_cfg: DestinationConfig,
    sandbox_cfg: SandboxConfig,
    *,
    schema_prefix: str = "BOOKS__R",
) -> dict[str, set[str]]:
    """Snapshot rollout schemas, AIRBYTE_INTERNAL tables, Airbyte objects, and containers."""
    prefix_upper = schema_prefix.upper()
    prefix_lower = schema_prefix.lower()
    schemas: set[str] = set()
    internal_tables: set[str] = set()

    dest = SnowflakeDestination(dest_cfg)
    try:
        db_upper = dest_cfg.database.upper()
        df_s = dest._query(f'SHOW SCHEMAS IN DATABASE "{db_upper}"')
        if not df_s.empty:
            cols = {c.lower(): c for c in df_s.columns}
            name_col = cols.get("name")
            for _, row in df_s.iterrows():
                sname = str(row[name_col]) if name_col is not None else str(row.iloc[1])
                if sname.upper().startswith(prefix_upper):
                    schemas.add(sname.upper())

        df_t = dest._query(f'SHOW TABLES IN DATABASE "{db_upper}"')
        if not df_t.empty:
            cols = {c.lower(): c for c in df_t.columns}
            name_col = cols.get("name")
            schema_col = cols.get("schema_name")
            for _, row in df_t.iterrows():
                tname = str(row[name_col]) if name_col is not None else str(row.iloc[1])
                sname = str(row[schema_col]) if schema_col is not None else str(row.iloc[3])
                if sname.upper() == "AIRBYTE_INTERNAL" and tname.upper().startswith(prefix_upper):
                    internal_tables.add(tname.upper())
    finally:
        dest.close()

    airbyte_dests: set[str] = set()
    airbyte_conns: set[str] = set()
    if sandbox_cfg.airbyte_credential_path is not None and sandbox_cfg.airbyte_credential_path.is_file():
        headers, workspace_id = _build_auth_headers(sandbox_cfg.airbyte_credential_path)
        base_url = sandbox_cfg.airbyte_host_url.rstrip("/")
        params: dict[str, str] = {"limit": "100"}
        if workspace_id:
            params["workspaceIds"] = workspace_id
        dests = _paginated_get(f"{base_url}/destinations", headers=headers, params=params, timeout_sec=15.0)
        conns = _paginated_get(f"{base_url}/connections", headers=headers, params=params, timeout_sec=15.0)
        dest_schema_map: dict[str, str] = {}
        for d in dests:
            did = str(d.get("destinationId") or "").strip()
            cfg = d.get("configuration") or {}
            if not did or not isinstance(cfg, dict):
                continue
            dschema = str(cfg.get("schema") or "").strip().lower()
            dest_schema_map[did] = dschema
            if dschema.startswith(prefix_lower):
                airbyte_dests.add(did)
        for c in conns:
            cid = str(c.get("connectionId") or "").strip()
            did = str(c.get("destinationId") or "").strip()
            ns_fmt = str(c.get("namespaceFormat") or "").strip().lower()
            if cid and (
                dest_schema_map.get(did, "").startswith(prefix_lower)
                or ns_fmt.startswith(prefix_lower)
            ):
                airbyte_conns.add(cid)

    proc = subprocess.run(
        [_resolve_docker_bin(), "ps", "-a", "--filter", "name=^elt-rl-", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    containers = {line.strip() for line in proc.stdout.splitlines() if line.strip()}

    return {
        "schemas": schemas,
        "internal_tables": internal_tables,
        "airbyte_destinations": airbyte_dests,
        "airbyte_connections": airbyte_conns,
        "containers": containers,
    }


@pytest.mark.tinker
def test_single_tinker_rl_optimization_step(
    mini_books_root: Path,
    tmp_path: Path,
) -> None:
    """Test 3A: 1-step Tinker RL optimization on local DuckDB + dbt-duckdb fixture."""
    cfg = load_recipe_config(LOCAL_CONFIG_PATH)
    log_dir = tmp_path / "tinker_rl_step_logs"
    duckdb_root = tmp_path / "duckdb_root"
    duckdb_root.mkdir(parents=True, exist_ok=True)

    model_override = os.environ.get("ELT_TEST_MODEL") or None
    renderer_override = os.environ.get("ELT_TEST_RENDERER") or None
    max_turns_raw = os.environ.get("ELT_TEST_MAX_TURNS")
    max_turns_override = int(max_turns_raw) if max_turns_raw else None
    group_size_raw = os.environ.get("ELT_TEST_GROUP_SIZE")
    group_size_override = int(group_size_raw) if group_size_raw else None

    train_cfg = build_train_config(
        cfg,
        num_steps=1,
        remove_constant_reward_groups=False,
        log_path_override=log_dir,
        local_fixture_root_override=mini_books_root,
        local_db_root_override=duckdb_root,
        model_name_override=model_override,
        renderer_name_override=renderer_override,
        max_turns_override=max_turns_override,
        group_size_override=group_size_override,
    )
    asyncio.run(rl_train.main(train_cfg))

    effective_group_size = group_size_override if group_size_override is not None else cfg.group_size
    require_nonzero = os.environ.get("ELT_TEST_REQUIRE_NONZERO_REWARD", "1") != "0"
    _assert_step0_metrics_and_checkpoint(
        log_dir,
        label="local_duckdb / mini_books",
        expected_episodes=effective_group_size,
        require_nonzero_reward=require_nonzero,
    )

    # Confirm per-rollout DuckDB namespaces were torn down cleanly
    leftover_dbs = list(duckdb_root.rglob("*.duckdb"))
    assert not leftover_dbs, f"Leftover DuckDB files after RL step cleanup: {leftover_dbs}"


@pytest.mark.credentialed
@pytest.mark.tinker
def test_single_tinker_rl_optimization_step_snowflake_books(tmp_path: Path) -> None:
    """Test 3B: 1-step Tinker RL optimization on official ELT-Bench `books` + live Snowflake."""
    cfg = load_recipe_config(SNOWFLAKE_CONFIG_PATH)
    assert cfg.elt_bench_root is not None
    assert cfg.destination.credential_path is not None and cfg.destination.credential_path.is_file()
    assert cfg.sandbox.airbyte_credential_path is not None and cfg.sandbox.airbyte_credential_path.is_file()

    log_dir = tmp_path / "tinker_rl_snowflake_logs"
    model_override = os.environ.get("ELT_TEST_MODEL") or None
    renderer_override = os.environ.get("ELT_TEST_RENDERER") or None
    max_turns_override = int(os.environ.get("ELT_TEST_MAX_TURNS", "100"))
    group_size_override = int(os.environ.get("ELT_TEST_GROUP_SIZE", "2"))

    before = _snapshot_snowflake_and_runtime_resources(cfg.destination, cfg.sandbox)

    train_cfg = build_train_config(
        cfg,
        num_steps=1,
        remove_constant_reward_groups=False,
        log_path_override=log_dir,
        model_name_override=model_override,
        renderer_name_override=renderer_override,
        max_turns_override=max_turns_override,
        group_size_override=group_size_override,
    )
    asyncio.run(rl_train.main(train_cfg))

    require_nonzero = os.environ.get("ELT_TEST_REQUIRE_NONZERO_REWARD", "0") == "1"
    step0 = _assert_step0_metrics_and_checkpoint(
        log_dir,
        label="snowflake / books",
        expected_episodes=group_size_override,
        require_nonzero_reward=require_nonzero,
    )

    # Confirm all concurrent rollouts graded against live Snowflake + Airbyte provenance
    assert float(step0.get("env/all/airbyte_provenance_checked", 0.0)) == 1.0
    assert float(step0.get("env/all/airbyte_provenance_ok", 0.0)) == 1.0

    # Confirm zero leaked Snowflake schemas, AIRBYTE_INTERNAL raw tables, Airbyte objects, or containers
    after = _snapshot_snowflake_and_runtime_resources(cfg.destination, cfg.sandbox)
    for resource_kind in (
        "schemas",
        "internal_tables",
        "airbyte_destinations",
        "airbyte_connections",
        "containers",
    ):
        leaked = after[resource_kind] - before[resource_kind]
        assert not leaked, f"Leaked {resource_kind} after Snowflake RL step: {sorted(leaked)}"
