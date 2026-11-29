"""Offline unit tests for Task 3 RL training hardening fixes (#1 through #7)."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

import pytest
from tinker_cookbook.renderers.base import Message, ToolCall, UnparsedToolCall
from tinker_cookbook.rl.rollout_strategy import RetryOnFailure

from elt_bench_rl.config import (
    DestinationConfig,
    GraderConfig,
    RolloutRecipeConfig,
    SandboxConfig,
    TaskSpec,
)
from elt_bench_rl.destinations import (
    DatabricksDestination,
    RedshiftDestination,
    SnowflakeDestination,
)
from elt_bench_rl.destinations import databricks as dbx_mod
from elt_bench_rl.destinations import redshift as rs_mod
from elt_bench_rl.destinations import snowflake as sf_mod
from elt_bench_rl.destinations.base import Stage1Report, Stage1TableResult
from elt_bench_rl.env import ELTRolloutEnv, ELTTaskGroupBuilder
from elt_bench_rl.grader.reward import ELTGrader
from elt_bench_rl.sandbox.local import LocalSubprocessSandbox
from elt_bench_rl.train import build_train_config
from test_integration_local import _OfflineByteRenderer
from test_tinker_rl_step import _assert_step0_metrics_and_checkpoint


def _tc(name: str, args: dict[str, Any], call_id: str) -> ToolCall:
    return ToolCall(
        type="function",
        id=call_id,
        function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)),
    )


def _assistant_msg(*calls: ToolCall) -> Message:
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}  # type: ignore[return-value]


def _malformed_tool_msg(raw_text: str = "{bad json") -> Message:
    return {  # type: ignore[return-value]
        "role": "assistant",
        "content": "",
        "unparsed_tool_calls": [
            UnparsedToolCall(raw_text=raw_text, error="Invalid JSON arguments")
        ],
    }


# ---------------------------------------------------------------------------
# Fix #1: Retry cleanup, shallow-copy safety, and mid-step exception cleanup
# ---------------------------------------------------------------------------


def test_group_builder_cleanup_tears_down_retried_envs_and_isolates_shallow_copies(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    default_grader_config: GraderConfig,
) -> None:
    """Fix #1: make_envs() preserves envs across retries and __copy__ isolates shallow copies."""
    builder = ELTTaskGroupBuilder(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        model_name="offline-mock",
        group_size=2,
        renderer_override=_OfflineByteRenderer(),
    )

    async def _run() -> None:
        # Simulate RetryOnFailure / MinViableGroup calling make_envs() twice on the same builder
        first_batch = await builder.make_envs()
        second_batch = await builder.make_envs()
        all_envs = [*first_batch, *second_batch]
        assert len(all_envs) == 4
        for env in all_envs:
            assert isinstance(env, ELTRolloutEnv)
            await env.setup()
            assert env.host_workspace is not None and env.host_workspace.is_dir()

        # Single builder.cleanup() must tear down BOTH attempts' workspaces & DuckDB files
        await builder.cleanup()
        for env in all_envs:
            assert isinstance(env, ELTRolloutEnv)
            assert env.host_workspace is not None and not env.host_workspace.exists()
        assert local_dest_config.local_db_root is not None
        assert list(local_dest_config.local_db_root.rglob("*.duckdb")) == []

        # Shallow copies (used by RLTestSetEvaluator) must NOT share _created_envs
        b1 = copy.copy(builder)
        b2 = copy.copy(builder)
        e1 = await b1.make_envs()
        e2 = await b2.make_envs()
        assert isinstance(e1[0], ELTRolloutEnv) and isinstance(e2[0], ELTRolloutEnv)
        await e1[0].setup()
        await e2[0].setup()
        await b1.cleanup()
        assert e1[0].host_workspace is not None and not e1[0].host_workspace.exists()
        assert e2[0].host_workspace is not None and e2[0].host_workspace.is_dir()
        await b2.cleanup()
        assert not e2[0].host_workspace.exists()

    asyncio.run(_run())


def test_env_step_exception_triggers_immediate_cleanup(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    default_grader_config: GraderConfig,
) -> None:
    """Fix #1: An unhandled exception inside _inner_env.step() still cleans up workspace/DB."""
    env = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        renderer=_OfflineByteRenderer(),
        max_turns=5,
    )

    async def _run() -> None:
        init_res = await env.initial_observation()
        assert isinstance(init_res, tuple)
        assert env.host_workspace is not None and env.host_workspace.is_dir()
        assert env._inner_env is not None

        async def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("simulated inner step crash")

        env._inner_env.step = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="simulated inner step crash"):
            await env.step([ord("a")])

        assert not env.host_workspace.exists()
        assert local_dest_config.local_db_root is not None
        assert list(local_dest_config.local_db_root.rglob("*.duckdb")) == []

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Fix #2: Strict RL step-0 metrics assertions
# ---------------------------------------------------------------------------


def test_step0_metrics_assertion_requires_trained_tokens_and_episodes(tmp_path: Path) -> None:
    """Fix #2: Reject zero trained tokens, wrong episode count, or zero reward when required."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    base_row: dict[str, Any] = {
        "progress/batch": 0,
        "optim/lr": 1e-5,
        "env/all/total_episodes": 2,
        "env/all/el_table_frac": 1.0,
        "env/all/grading_seconds": 0.5,
        "env/all/turns": 4.0,
        "env/all/reward": 0.6,
        "env/all/reward/total": 0.6,
        "tokens/trained": 1200,
    }
    (log_dir / "checkpoints.jsonl").write_text(
        json.dumps({"state_path": "tinker://demo/weights/final"}) + "\n", encoding="utf-8"
    )

    # Zero trained tokens must fail
    (log_dir / "metrics.jsonl").write_text(
        json.dumps({**base_row, "tokens/trained": 0}) + "\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="tokens/trained"):
        _assert_step0_metrics_and_checkpoint(log_dir, label="zero-tokens", expected_episodes=2)

    # Zero reward must fail when require_nonzero_reward=True
    (log_dir / "metrics.jsonl").write_text(
        json.dumps({**base_row, "env/all/reward": 0.0, "env/all/reward/total": 0.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="positive execution-derived reward"):
        _assert_step0_metrics_and_checkpoint(
            log_dir, label="zero-reward", expected_episodes=2, require_nonzero_reward=True
        )

    # Valid mixed-reward step passes cleanly
    (log_dir / "metrics.jsonl").write_text(json.dumps(base_row) + "\n", encoding="utf-8")
    out = _assert_step0_metrics_and_checkpoint(
        log_dir, label="valid", expected_episodes=2, require_nonzero_reward=True
    )
    assert out["tokens/trained"] == 1200


# ---------------------------------------------------------------------------
# Fix #3 & Fix #7: ParseErrorPolicy recovery, step_message fallback, turns count
# ---------------------------------------------------------------------------


def test_content_parse_errors_retry_before_terminating_and_step_message_still_grades(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    default_grader_config: GraderConfig,
) -> None:
    """Fix #3 & #7: Up to 2 consecutive malformed tool calls retry; 3rd ends & still grades."""
    # Part A: 2 malformed tool calls recover and reach valid submit
    env_recover = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        max_turns=10,
        max_consecutive_parse_errors=2,
    )

    async def _run_recover() -> None:
        await env_recover.setup()
        r1, d1, _ = await env_recover.step_message(
            _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "a1"))
        )
        assert not d1 and r1 == 0.0

        # 2 consecutive malformed tool calls -> retried with corrective message, reward stays 0.0
        r2, d2, m2 = await env_recover.step_message(_malformed_tool_msg())
        assert not d2 and r2 == 0.0 and m2.get("parse_error") == 1.0
        r3, d3, m3 = await env_recover.step_message(_malformed_tool_msg())
        assert not d3 and r3 == 0.0 and m3.get("parse_error") == 1.0

        # Valid submit recovers cleanly and grades Stage-1 tables
        r4, d4, m4 = await env_recover.step_message(_assistant_msg(_tc("submit", {"summary": "done"}, "s1")))
        assert d4
        assert r4 == pytest.approx(0.20)
        assert m4["el_pass"] == 1.0
        assert m4["turns"] == 4.0
        assert env_recover.host_workspace is not None and not env_recover.host_workspace.exists()

    asyncio.run(_run_recover())

    # Part B: 3 consecutive malformed tool calls exceed max_consecutive=2 -> ends & STILL grades!
    env_exhaust = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        max_turns=10,
        max_consecutive_parse_errors=2,
    )

    async def _run_exhaust() -> None:
        await env_exhaust.setup()
        _, d1, _ = await env_exhaust.step_message(
            _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "b1"))
        )
        assert not d1
        _, d2, _ = await env_exhaust.step_message(_malformed_tool_msg())
        assert not d2
        _, d3, _ = await env_exhaust.step_message(_malformed_tool_msg())
        assert not d3
        r4, d4, m4 = await env_exhaust.step_message(_malformed_tool_msg())
        assert d4
        assert m4.get("parse_error") == 1.0
        assert r4 == pytest.approx(0.20)
        assert m4["el_pass"] == 1.0
        assert m4["turns"] == 4.0
        assert env_exhaust.last_grade is not None
        assert env_exhaust.host_workspace is not None and not env_exhaust.host_workspace.exists()

    asyncio.run(_run_exhaust())


def test_truncated_length_turn_counted_in_turns_metric(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    default_grader_config: GraderConfig,
) -> None:
    """Fix #7: A truncated turn (stop_reason='length') is counted in grader `turns` metric."""
    env = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        renderer=_OfflineByteRenderer(),
        max_turns=10,
    )

    async def _run() -> None:
        init_res = await env.initial_observation()
        assert isinstance(init_res, tuple)
        load_tokens = _OfflineByteRenderer.encode_assistant_turn(
            _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "t1"))
        )
        s1 = await env.step(load_tokens, extra={"stop_reason": "stop"})
        assert not s1.episode_done
        s2 = await env.step([ord("x")], extra={"stop_reason": "length"})
        assert s2.episode_done
        assert s2.metrics["turns"] == 2.0
        assert s2.reward == pytest.approx(0.20)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Fix #4: Fault tolerance, async RL, resume/wandb knobs, and validation
# ---------------------------------------------------------------------------


def test_build_train_config_fault_tolerance_async_and_validation(tmp_path: Path) -> None:
    """Fix #4: RetryOnFailure default, AsyncConfig wiring, resume/wandb, and invalid inputs."""
    base = RolloutRecipeConfig(
        elt_bench_root=tmp_path,
        train_tasks=("books",),
        batch_size=2,
        num_epochs=3,
        max_steps=5,
        remove_constant_reward_groups=True,
        max_rollout_retries=3,
        per_rollout_timeout_sec=900.0,
        async_sampling_steps_ahead=2,
        load_checkpoint_path="tinker://run/weights/0001",
        wandb_project="elt-rl",
        wandb_name="smoke-async",
    )
    train_cfg = build_train_config(base, log_path_override=tmp_path / "logs")
    assert train_cfg.max_tokens == 4096
    assert train_cfg.num_epochs == 3
    assert train_cfg.max_steps == 5
    assert train_cfg.remove_constant_reward_groups is True
    assert train_cfg.load_checkpoint_path == "tinker://run/weights/0001"
    assert train_cfg.wandb_project == "elt-rl"
    assert train_cfg.wandb_name == "smoke-async"
    assert isinstance(train_cfg.rollout_error_tolerance, RetryOnFailure)
    assert train_cfg.rollout_error_tolerance.max_retries == 3
    assert train_cfg.rollout_error_tolerance.per_rollout_timeout == 900.0
    assert train_cfg.async_config is not None
    assert train_cfg.async_config.groups_per_batch == 2
    assert train_cfg.async_config.sampling_steps_ahead == 2
    assert train_cfg.async_config.loss_fn == "stable_reinforce"

    # Zero retries disables fault tolerance cleanly
    failfast_cfg = build_train_config(
        RolloutRecipeConfig(
            elt_bench_root=tmp_path,
            train_tasks=("books",),
            max_rollout_retries=0,
            per_rollout_timeout_sec=0.0,
        ),
        log_path_override=tmp_path / "logs_ff",
    )
    assert failfast_cfg.rollout_error_tolerance is False

    # Validation checks
    with pytest.raises(ValueError, match="train_tasks"):
        build_train_config(
            RolloutRecipeConfig(elt_bench_root=tmp_path, train_tasks=()),
            log_path_override=tmp_path / "logs_err1",
        )
    with pytest.raises(ValueError, match="positive"):
        build_train_config(base, num_steps=0, log_path_override=tmp_path / "logs_err2")
    with pytest.raises(ValueError, match="num_epochs"):
        build_train_config(base, num_epochs_override=0, log_path_override=tmp_path / "logs_err3")


# ---------------------------------------------------------------------------
# Fix #5: Local sandbox secret stripping + cloud provenance fail-closed
# ---------------------------------------------------------------------------


def test_local_sandbox_strips_secret_env_vars_from_bash_and_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix #5A: TINKER_API_KEY and warehouse/cloud secrets are never leaked to bash subprocesses."""
    monkeypatch.setenv("TINKER_API_KEY", "tinker-super-secret")
    monkeypatch.setenv("ELT_SNOWFLAKE_AGENT_PASSWORD", "sf-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("MY_CUSTOM_TOKEN", "tok-secret")
    monkeypatch.setenv("ELT_BENIGN_NOT_ALLOWED", "elt-prefix")
    monkeypatch.setenv("SAFE_TEST_MARKER", "visible-value")

    ws = tmp_path / "ws"
    ws.mkdir()
    sb = LocalSubprocessSandbox(SandboxConfig(backend="local"))
    sb.start(ws, "envtest")
    try:
        res = sb.exec_bash("env")
        assert res.exit_code == 0
        for forbidden in (
            "TINKER_API_KEY",
            "tinker-super-secret",
            "ELT_SNOWFLAKE_AGENT_PASSWORD",
            "sf-secret",
            "AWS_SECRET_ACCESS_KEY",
            "aws-secret",
            "MY_CUSTOM_TOKEN",
            "tok-secret",
            "ELT_BENIGN_NOT_ALLOWED",
        ):
            assert forbidden not in res.stdout
        assert "SAFE_TEST_MARKER=visible-value" in res.stdout

        replay_res = sb.run_trusted_replay(["/usr/bin/env"], cwd=str(ws))
        assert replay_res.exit_code == 0
        assert "TINKER_API_KEY" not in replay_res.stdout
        assert "SAFE_TEST_MARKER=visible-value" in replay_res.stdout
    finally:
        sb.close()


@pytest.mark.parametrize(
    "dest_cls,backend_name",
    [
        (SnowflakeDestination, "snowflake"),
        (DatabricksDestination, "databricks"),
        (RedshiftDestination, "redshift"),
    ],
)
def test_cloud_destinations_fail_closed_when_provenance_required_without_airbyte_creds(
    tmp_path: Path,
    dest_cls: type[Any],
    backend_name: str,
) -> None:
    """Fix #5B: Cloud warehouses must fail closed if airbyte_credential_path is omitted."""
    dest = dest_cls(DestinationConfig(backend=backend_name, database="elt_rl"))
    assert dest.supports_airbyte_control_plane is True

    passing_stage1 = Stage1Report(
        tables={
            "author": Stage1TableResult(
                table="author",
                status="identical",
                reference_rows=2,
                run_rows=2,
                columns_total=2,
                columns_matching=2,
                has_airbyte_provenance=True,
            )
        },
        passed_tables=1,
        total_tables=1,
        el_table_frac=1.0,
        el_pass=True,
    )
    dest.check_stage1_content = lambda *_a, **_kw: passing_stage1  # type: ignore[method-assign]

    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    (gt_dir / "authors.csv").write_text("author_id\n1\n", encoding="utf-8")
    task = TaskSpec(
        task_name="books",
        input_dir=tmp_path,
        expected_raw_tables={"author": 2},
        target_models=("authors",),
        sort_keys={"authors": ("author_id",)},
        ground_truth_dir=gt_dir,
    )

    grader = ELTGrader(GraderConfig(require_airbyte_provenance=True, replay_transformations=False))
    grade = grader.grade(
        destination=dest,
        sandbox=None,
        task=task,
        physical_schema="books__r1",
        host_workspace=tmp_path,
        turns=1,
        max_turns=10,
        submitted=True,
        airbyte_credential_path=None,
    )
    assert grade.reward == 0.0
    assert grade.metrics["airbyte_provenance_checked"] == 1.0
    assert grade.metrics["airbyte_provenance_ok"] == 0.0
    assert grade.stage1.tables["author"].status == "missing_provenance"
    assert grade.provenance is not None and "airbyte_credential_path" in (grade.provenance.error or "")


# ---------------------------------------------------------------------------
# Fix #6: Module-level stage1_reference JSON & probe caches across instances
# ---------------------------------------------------------------------------


def test_stage1_reference_and_probe_caches_are_shared_across_destination_instances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix #6: Fresh DestinationBackend instances reuse module-level JSON and probe caches."""
    sf_mod._clear_stage1_caches()
    dbx_mod._clear_stage1_caches()
    rs_mod._clear_stage1_caches()

    # Snowflake: 2 separate instances share JSON parse + probe query
    sf_ref = tmp_path / "snowflake.json"
    sf_ref.write_text(
        json.dumps({"rules_version": sf_mod.RULES_VERSION, "probe": {"hash": "42"}, "tables": {}}),
        encoding="utf-8",
    )
    sf_cred = tmp_path / "sf_cred.json"
    sf_cred.write_text(json.dumps({"account": "acct_cache_test"}), encoding="utf-8")

    sf_loads = 0
    orig_sf_loads = sf_mod.json.loads

    def _counting_sf_loads(s: str) -> Any:
        nonlocal sf_loads
        sf_loads += 1
        return orig_sf_loads(s)

    monkeypatch.setattr(sf_mod.json, "loads", _counting_sf_loads)

    probe_calls = 0

    class _ProbeCursor:
        def execute(self, _sql: str) -> None:
            nonlocal probe_calls
            probe_calls += 1

        def fetchone(self) -> tuple[str]:
            return ("42",)

        def close(self) -> None:
            return None

    class _ProbeConn:
        def cursor(self) -> _ProbeCursor:
            return _ProbeCursor()

        def close(self) -> None:
            return None

    sf1 = SnowflakeDestination(DestinationConfig(backend="snowflake", credential_path=sf_cred))
    sf2 = SnowflakeDestination(DestinationConfig(backend="snowflake", credential_path=sf_cred))
    sf1._open_connection = lambda **_kw: _ProbeConn()  # type: ignore[method-assign]
    sf2._open_connection = lambda **_kw: _ProbeConn()  # type: ignore[method-assign]

    ref1 = sf1._load_stage1_ref(sf_ref)
    ref2 = sf2._load_stage1_ref(sf_ref)
    assert ref1 is ref2
    assert sf_loads == 1

    sf1._verify_probe("42")
    sf2._verify_probe("42")
    assert probe_calls == 1

    # Databricks & Redshift ref caches also share parsed objects across instances
    dbx_ref = tmp_path / "databricks.json"
    dbx_ref.write_text(json.dumps({"warehouse": "databricks", "tables": {}}), encoding="utf-8")
    d1 = DatabricksDestination(DestinationConfig(backend="databricks"))
    d2 = DatabricksDestination(DestinationConfig(backend="databricks"))
    assert d1._load_stage1_ref(dbx_ref) is d2._load_stage1_ref(dbx_ref)

    rs_ref = tmp_path / "redshift.json"
    rs_ref.write_text(
        json.dumps(
            {
                "warehouse": "redshift",
                "rules_version": rs_mod.RULES_VERSION,
                "probe": {"hash": "99"},
                "tables": {},
            }
        ),
        encoding="utf-8",
    )
    r1 = RedshiftDestination(DestinationConfig(backend="redshift"))
    r2 = RedshiftDestination(DestinationConfig(backend="redshift"))
    assert r1._load_stage1_ref(rs_ref) is r2._load_stage1_ref(rs_ref)

    sf_mod._clear_stage1_caches()
    dbx_mod._clear_stage1_caches()
    rs_mod._clear_stage1_caches()
