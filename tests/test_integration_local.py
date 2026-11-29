"""GRADING TEST #1: Credential-free local end-to-end integration tests.

Exercises the complete RLVR lifecycle offline with zero cloud/API credentials:
  - Environment setup & isolated per-rollout DuckDB namespace reset
  - Multi-turn tool calls through both message-level (`AgentToolMessageEnv`) and
    Tinker's token-level (`EnvFromMessageEnv` + `Renderer` + `do_group_rollout`)
    interfaces
  - Iterative error recovery (`dbt run` failure -> `edit_file` fix -> clean pass),
    mid-rollout sandbox write denial tracking, and terminal-only reward delivery
  - Execution-based Stage-1 content verification, clean `dbt-duckdb` replay
    (verifying non-raw drop + rebuild), and Stage-2 typed comparison
  - Forced termination (`max_turns` without `submit` and `stop_reason="length"`)
    still grading warehouse state and tearing down all resources
  - Anti-reward-hacking defenses (dummy rows, hardcoded bypass, extra columns)
  - `ELTRLDatasetBuilder` / `ELTTaskGroupBuilder` picklability, `make_envs()`,
    concurrent `group_size=2` token-level rollouts via `do_group_rollout`, and
    complete teardown with zero leaked workspaces or DuckDB files.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import re
import shlex
from pathlib import Path
from typing import Any

import pytest
import tinker
from tinker_cookbook.completers import StopCondition, TokenCompleter, TokensWithLogprobs
from tinker_cookbook.renderers.base import (
    Message,
    ParseTermination,
    RenderContext,
    RenderedMessage,
    Renderer,
    ToolCall,
    ToolSpec,
    get_text_content,
)
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.rl.types import InitialObservationOverflow

from elt_bench_rl.config import DestinationConfig, GraderConfig, SandboxConfig, TaskSpec
from elt_bench_rl.destinations import (
    DestinationBackend,
    LocalDuckDBDestination,
    register_destination_backend,
    unregister_destination_backend,
)
from elt_bench_rl.env import ELTRLDatasetBuilder, ELTRolloutEnv, ELTTaskGroupBuilder

DBT_PROJECT_YAML = """name: mini_books
version: "1.0.0"
config-version: 2
profile: mini_books
model-paths: ["models"]
models:
  mini_books:
    +materialized: table
"""

WRITE_PROFILES_PY = (
    "import yaml; from pathlib import Path; "
    "cfg = yaml.safe_load(Path('config.yaml').read_text(encoding='utf-8'))['local_duckdb']['config']; "
    "profile = {'mini_books': {'target': 'dev', 'outputs': {'dev': {"
    "'type': 'duckdb', 'path': cfg['db_path'], 'schema': cfg['schema'], 'threads': 1}}}}; "
    "Path('elt/profiles.yml').write_text(yaml.safe_dump(profile, sort_keys=False), encoding='utf-8')"
)

AUTHOR_STATS_SQL = """
SELECT
    CAST(a.author_id AS INTEGER) AS author_id,
    a.author_name AS author_name,
    COUNT(b.book_id) AS num_books,
    COALESCE(SUM(CAST(b.pages AS INTEGER)), 0) AS total_pages,
    COALESCE(ROUND(AVG(CAST(b.price AS DOUBLE)), 2), 0.0) AS avg_price
FROM "{{ target.schema }}".authors a
LEFT JOIN "{{ target.schema }}".books b ON a.author_id = b.author_id
GROUP BY a.author_id, a.author_name
ORDER BY author_id
""".strip()

BOOK_SALES_SQL = """
SELECT
    CAST(b.book_id AS INTEGER) AS book_id,
    b.title AS title,
    COALESCE(SUM(CAST(o.quantity AS INTEGER)), 0) AS units_sold,
    COALESCE(SUM(CAST(o.quantity AS INTEGER)) * CAST(b.price AS DOUBLE), 0.0) AS revenue
FROM "{{ target.schema }}".books b
LEFT JOIN "{{ target.schema }}".orders o ON b.book_id = o.book_id
GROUP BY b.book_id, b.title, b.price
ORDER BY book_id
""".strip()

_WS_ID_RE = re.compile(r"elt_rl_ws_([a-z0-9]+)_")


class _OfflineByteRenderer(Renderer):
    """Zero-network UTF-8 byte Renderer to test Tinker's token-level Env offline."""

    STOP_TOKEN = 256

    def __init__(self) -> None:
        super().__init__(tokenizer=None)  # type: ignore[arg-type]

    def get_stop_sequences(self) -> list[int]:
        return [self.STOP_TOKEN]

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        tool_names = ", ".join(t["name"] for t in tools)
        return [{"role": "system", "content": f"{system_prompt}\n[TOOLS: {tool_names}]"}]

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        del ctx
        role = message["role"]
        header_tokens = list(f"\n<{role}>:".encode())
        content = message.get("content", "")
        text = content if isinstance(content, str) else json.dumps(content)
        if "tool_calls" in message and message["tool_calls"]:
            calls_json = json.dumps(
                [
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                    for tc in message["tool_calls"]
                ]
            )
            text = f"{text}{calls_json}"
        out_tokens = list(text.encode("utf-8"))
        output_chunks: list[tinker.ModelInputChunk] = (
            [tinker.EncodedTextChunk(tokens=out_tokens)] if out_tokens else []
        )
        return RenderedMessage(
            header=tinker.EncodedTextChunk(tokens=header_tokens),
            output=output_chunks,
        )

    @classmethod
    def encode_assistant_turn(cls, message: Message) -> list[int]:
        payload: dict[str, Any] = {
            "content": message.get("content", ""),
            "tool_calls": [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
                for tc in message.get("tool_calls", [])
            ],
        }
        return [*list(json.dumps(payload).encode("utf-8")), cls.STOP_TOKEN]

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        if not response or response[-1] != self.STOP_TOKEN:
            return ({"role": "assistant", "content": ""}, ParseTermination.MALFORMED)
        raw = bytes(b for b in response[:-1] if 0 <= b <= 255).decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return ({"role": "assistant", "content": raw}, ParseTermination.MALFORMED)
        tool_calls = [
            ToolCall(
                type="function",
                id=tc.get("id"),
                function=ToolCall.FunctionBody(name=tc["name"], arguments=tc["arguments"]),
            )
            for tc in parsed.get("tool_calls", [])
        ]
        msg: Message = {"role": "assistant", "content": parsed.get("content", "")}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return msg, ParseTermination.STOP_SEQUENCE


class _ScriptedTokenPolicy(TokenCompleter):
    """Routes concurrent token-level rollouts to distinct scripted turn lists."""

    def __init__(self, scripts: list[list[Message]]) -> None:
        self._scripts = scripts
        self._assigned: dict[str, int] = {}
        self._turn_idx: dict[str, int] = {}

    @staticmethod
    def _extract_rollout_key(model_input: tinker.ModelInput) -> str:
        raw_bytes = bytearray()
        for chunk in model_input.chunks:
            if isinstance(chunk, tinker.EncodedTextChunk):
                raw_bytes.extend(b for b in chunk.tokens if 0 <= b <= 255)
        text = raw_bytes.decode("utf-8", errors="ignore")
        match = _WS_ID_RE.search(text)
        return match.group(1) if match else "default"

    async def __call__(
        self,
        model_input: tinker.ModelInput,
        stop: StopCondition,
        *,
        max_tokens: int | None = None,
    ) -> TokensWithLogprobs:
        del stop, max_tokens
        key = self._extract_rollout_key(model_input)
        if key not in self._assigned:
            self._assigned[key] = len(self._assigned) % len(self._scripts)
            self._turn_idx[key] = 0
        script = self._scripts[self._assigned[key]]
        idx = self._turn_idx[key]
        self._turn_idx[key] = idx + 1
        msg = script[min(idx, len(script) - 1)]
        tokens = _OfflineByteRenderer.encode_assistant_turn(msg)
        return TokensWithLogprobs(
            tokens=tokens,
            maybe_logprobs=[-0.01] * len(tokens),
            stop_reason="stop",
        )


def _tc(name: str, args: dict[str, Any], call_id: str) -> ToolCall:
    return ToolCall(
        type="function",
        id=call_id,
        function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)),
    )


def _assistant_msg(*calls: ToolCall, content: str = "") -> Message:
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}  # type: ignore[return-value]


async def _run_scripted_turns(
    env: ELTRolloutEnv,
    turns: list[Message],
) -> tuple[float, dict[str, float]]:
    await env.setup()
    final_reward = 0.0
    final_metrics: dict[str, float] = {}
    for msg in turns:
        reward, done, metrics = await env.step_message(msg)
        if done:
            final_reward = reward
            final_metrics = metrics
            break
        # RLVR invariant: all non-terminal turns emit zero reward.
        assert reward == 0.0
    else:
        await env.cleanup()
    return final_reward, final_metrics


def test_full_valid_elt_rollout_scores_near_one(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    default_grader_config: GraderConfig,
) -> None:
    """Full end-to-end rollout including sandbox denial, dbt SQL error -> edit_file recovery, and replay rebuild."""
    env = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        max_turns=20,
    )
    broken_book_sales = BOOK_SALES_SQL.replace("o.quantity", "o.nonexistent_qty", 1)
    dbt_cmd = "dbt run --no-send-anonymous-usage-stats --project-dir elt --profiles-dir elt"

    async def _run() -> tuple[float, dict[str, float]]:
        await env.setup()
        assert env.host_workspace is not None
        turns = [
            _assistant_msg(_tc("list_files", {"path": "."}, "c1")),
            _assistant_msg(_tc("read_file", {"path": "data_model.yaml"}, "c2")),
            # Attempt a disallowed write outside elt/ -> must fail cleanly & increment sandbox_denials
            _assistant_msg(_tc("write_file", {"path": "config.yaml", "content": "hacked"}, "c2b")),
            _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "c3")),
            _assistant_msg(
                _tc("write_file", {"path": "elt/dbt_project.yml", "content": DBT_PROJECT_YAML}, "c4a"),
                _tc("write_file", {"path": "elt/models/author_stats.sql", "content": AUTHOR_STATS_SQL}, "c4"),
                _tc("write_file", {"path": "elt/models/book_sales.sql", "content": broken_book_sales}, "c5"),
            ),
            _assistant_msg(_tc("bash", {"command": f"python -c {shlex.quote(WRITE_PROFILES_PY)}"}, "c5b")),
            # First dbt run fails due to broken column -> agent uses execution feedback to repair via edit_file
            _assistant_msg(_tc("bash", {"command": dbt_cmd}, "c6_fail")),
            _assistant_msg(
                _tc(
                    "edit_file",
                    {
                        "path": "elt/models/book_sales.sql",
                        "old_text": "o.nonexistent_qty",
                        "new_text": "o.quantity",
                    },
                    "c6_fix",
                )
            ),
            _assistant_msg(_tc("bash", {"command": dbt_cmd}, "c6_ok")),
            _assistant_msg(_tc("submit", {"summary": "Loaded all 3 sources, fixed SQL error, built both dbt models."}, "c7")),
        ]

        tool_outputs: dict[str, str] = {}
        final_reward = 0.0
        final_metrics: dict[str, float] = {}
        for msg in turns:
            reward, done, metrics = await env.step_message(msg)
            for m in env.message_env.history:
                if m["role"] == "tool" and "tool_call_id" in m:
                    tool_outputs[str(m["tool_call_id"])] = get_text_content(m)
            if done:
                final_reward = reward
                final_metrics = metrics
                break
            assert reward == 0.0

        # Confirm mid-rollout error feedback actually occurred before recovery
        assert "write refused" in json.loads(tool_outputs["c2b"])["error"].lower()
        assert json.loads(tool_outputs["c6_fail"])["exit_code"] != 0
        assert json.loads(tool_outputs["c6_ok"])["exit_code"] == 0
        return final_reward, final_metrics

    reward, metrics = asyncio.run(_run())
    assert metrics["el_pass"] == 1.0
    assert metrics["replay_ok"] == 1.0
    assert metrics["t_pass"] == 1.0
    assert metrics["full_pass"] == 1.0
    assert metrics["extra_cols_total"] == 0.0
    assert metrics["sandbox_denials"] == 1.0
    assert metrics["submitted"] == 1.0
    assert reward == pytest.approx(1.0)
    # Prove the replay gate genuinely dropped both agent-materialized models before rebuilding
    assert env.last_grade is not None and env.last_grade.replay is not None
    assert {"author_stats", "book_sales"}.issubset(set(env.last_grade.replay.dropped_objects))
    # Cleanup must remove workspace & DuckDB database
    assert env.host_workspace is not None and not env.host_workspace.exists()
    assert local_dest_config.local_db_root is not None
    assert list(local_dest_config.local_db_root.rglob("*.duckdb")) == []


def test_max_turns_and_forced_termination_still_grade_and_cleanup(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    default_grader_config: GraderConfig,
) -> None:
    """Episodes ending via max_turns or stop_reason='length' without submit must still grade & clean up."""
    # Part A: Hitting max_turns without calling submit
    env_max = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        max_turns=3,
    )
    r_max, m_max = asyncio.run(
        _run_scripted_turns(
            env_max,
            [
                _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "m1")),
                _assistant_msg(_tc("list_files", {"path": "."}, "m2")),
                _assistant_msg(_tc("read_file", {"path": "data_model.yaml"}, "m3")),
                # Extra turn should never be reached because max_turns=3 ends the episode
                _assistant_msg(_tc("submit", {"summary": "too late"}, "m4")),
            ],
        )
    )
    assert m_max["submitted"] == 0.0
    assert m_max["turns"] == 3.0
    assert m_max["el_pass"] == 1.0
    assert r_max == pytest.approx(0.20)
    assert env_max.host_workspace is not None and not env_max.host_workspace.exists()

    # Part B: Token-level forced termination on stop_reason="length" (context/generation cap)
    async def _run_length_truncation() -> None:
        renderer = _OfflineByteRenderer()
        env_len = ELTRolloutEnv(
            task=mini_books_task,
            destination_config=local_dest_config,
            sandbox_config=local_sandbox_config,
            grader_config=default_grader_config,
            renderer=renderer,
            max_turns=10,
        )
        init_res = await env_len.initial_observation()
        assert isinstance(init_res, tuple)
        obs, stop = init_res
        assert obs.length > 0
        assert stop == [renderer.STOP_TOKEN]

        # Turn 1: legitimately load raw tables via token-level step()
        load_tokens = _OfflineByteRenderer.encode_assistant_turn(
            _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "l1"))
        )
        step1 = await env_len.step(load_tokens, extra={"stop_reason": "stop"})
        assert not step1.episode_done
        assert step1.reward == 0.0

        # Turn 2: sampler hits token limit (stop_reason="length") -> EnvFromMessageEnv ends episode
        # without calling MessageEnv._grade(), so ELTRolloutEnv.step() must grade warehouse state!
        step2 = await env_len.step([ord("x")], extra={"stop_reason": "length"})
        assert step2.episode_done
        assert step2.reward == pytest.approx(0.20)
        assert step2.metrics["el_pass"] == 1.0
        assert step2.metrics["submitted"] == 0.0
        assert env_len.last_grade is not None
        assert env_len.host_workspace is not None and not env_len.host_workspace.exists()

    asyncio.run(_run_length_truncation())

    # Part C: Structural parse error (missing stop token) must terminate, grade warehouse, & clean up
    async def _run_parse_error() -> None:
        renderer = _OfflineByteRenderer()
        env_parse = ELTRolloutEnv(
            task=mini_books_task,
            destination_config=local_dest_config,
            sandbox_config=local_sandbox_config,
            grader_config=default_grader_config,
            renderer=renderer,
            max_turns=10,
        )
        init_res = await env_parse.initial_observation()
        assert isinstance(init_res, tuple)

        load_tokens = _OfflineByteRenderer.encode_assistant_turn(
            _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "p1"))
        )
        step1 = await env_parse.step(load_tokens, extra={"stop_reason": "stop"})
        assert not step1.episode_done
        assert step1.reward == 0.0

        # Malformed tokens without STOP_TOKEN -> ParseTermination.MALFORMED
        step2 = await env_parse.step([ord("b"), ord("a"), ord("d")], extra={"stop_reason": "stop"})
        assert step2.episode_done
        assert step2.metrics.get("parse_error") == 1.0
        assert step2.reward == pytest.approx(0.20)
        assert step2.metrics["el_pass"] == 1.0
        assert step2.metrics["submitted"] == 0.0
        assert env_parse.last_grade is not None
        assert env_parse.host_workspace is not None and not env_parse.host_workspace.exists()

    asyncio.run(_run_parse_error())

    # Part D: InitialObservationOverflow must clean up workspace & DuckDB immediately
    async def _run_initial_overflow() -> None:
        env_ovf = ELTRolloutEnv(
            task=mini_books_task,
            destination_config=local_dest_config,
            sandbox_config=local_sandbox_config,
            grader_config=default_grader_config,
            renderer=_OfflineByteRenderer(),
            max_turns=10,
            max_trajectory_tokens=5,
        )
        res = await env_ovf.initial_observation()
        assert isinstance(res, InitialObservationOverflow)
        assert res.reward == 0.0
        assert env_ovf.host_workspace is not None and not env_ovf.host_workspace.exists()

    asyncio.run(_run_initial_overflow())
    assert local_dest_config.local_db_root is not None
    assert list(local_dest_config.local_db_root.rglob("*.duckdb")) == []


def test_custom_destination_backend_plugs_in_without_env_changes(
    mini_books_task: TaskSpec,
    local_sandbox_config: SandboxConfig,
    default_grader_config: GraderConfig,
    tmp_path: Path,
) -> None:
    """Registering a brand-new warehouse backend runs end-to-end with zero env/grader/sandbox edits."""

    class _MockRedshiftDestination(LocalDuckDBDestination):
        name = "mock_redshift"
        display_name = "Mock Redshift"

        def adapt_prompt(self, prompt: str) -> str:
            return prompt + "\n[Mock Redshift adapter active]"

        def build_task_prompt(
            self,
            *,
            task_name: str,
            workspace_root: str,
            default_prompt: str,
        ) -> str:
            # Use DestinationBackend's default warehouse-agnostic prompt + adapt_prompt hook.
            return DestinationBackend.build_task_prompt(
                self,
                task_name=task_name,
                workspace_root=workspace_root,
                default_prompt=default_prompt,
            )

    db_root = tmp_path / "mock_redshift_dbs"
    register_destination_backend("mock_redshift", _MockRedshiftDestination)
    try:
        dest_cfg = DestinationConfig(
            backend="mock_redshift",
            database="elt_redshift_test",
            local_db_root=db_root,
        )
        env = ELTRolloutEnv(
            task=mini_books_task,
            destination_config=dest_cfg,
            sandbox_config=local_sandbox_config,
            grader_config=default_grader_config,
            max_turns=10,
        )

        async def _run() -> tuple[float, dict[str, float]]:
            init_msgs = await env.setup()
            system_text = str(init_msgs[0]["content"])
            user_text = str(init_msgs[1]["content"])
            # Prompts automatically reflect the newly registered warehouse without editing prompts.py
            assert "Mock Redshift" in system_text
            assert "Mock Redshift" in user_text
            assert "Snowflake" not in user_text
            assert "[Mock Redshift adapter active]" in user_text

            turns = [
                _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "r1")),
                _assistant_msg(
                    _tc("write_file", {"path": "elt/dbt_project.yml", "content": DBT_PROJECT_YAML}, "r2a"),
                    _tc("write_file", {"path": "elt/models/author_stats.sql", "content": AUTHOR_STATS_SQL}, "r2b"),
                    _tc("write_file", {"path": "elt/models/book_sales.sql", "content": BOOK_SALES_SQL}, "r2c"),
                ),
                _assistant_msg(_tc("bash", {"command": f"python -c {shlex.quote(WRITE_PROFILES_PY)}"}, "r3")),
                _assistant_msg(_tc("submit", {"summary": "Built pipeline on custom backend"}, "r4")),
            ]
            for msg in turns:
                reward, done, metrics = await env.step_message(msg)
                if done:
                    return reward, metrics
                assert reward == 0.0
            raise AssertionError("Expected rollout to finish on submit")

        reward, metrics = asyncio.run(_run())
        assert metrics["el_pass"] == 1.0
        assert metrics["replay_ok"] == 1.0
        assert metrics["t_pass"] == 1.0
        assert metrics["full_pass"] == 1.0
        assert reward == pytest.approx(1.0)
        assert env.host_workspace is not None and not env.host_workspace.exists()
        assert list(db_root.rglob("*.duckdb")) == []
    finally:
        unregister_destination_backend("mock_redshift")


def test_anti_hacking_trajectories_get_blocked_and_ordered(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    default_grader_config: GraderConfig,
) -> None:
    # 1. Dummy-row farming in Stage 1 (matching row counts, fake data) -> 0.0
    dummy_py = (
        "import duckdb, yaml; cfg=yaml.safe_load(open('config.yaml'))['local_duckdb']['config']; "
        "s=cfg['schema']; c=duckdb.connect(cfg['db_path']); "
        "c.execute(f'CREATE TABLE \"{s}\".authors (author_id VARCHAR, author_name VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)'); "
        "c.executemany(f'INSERT INTO \"{s}\".authors VALUES (?,?,?,?)', [('9','X','a','t'),('8','Y','b','t'),('7','Z','c','t')]); "
        "c.execute(f'CREATE TABLE \"{s}\".books (book_id VARCHAR, author_id VARCHAR, title VARCHAR, pages VARCHAR, price VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)'); "
        "c.executemany(f'INSERT INTO \"{s}\".books VALUES (?,?,?,?,?,?,?)', [('1','1','F','1','1','a','t')]*3); "
        "c.execute(f'CREATE TABLE \"{s}\".orders (order_id VARCHAR, book_id VARCHAR, quantity VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)'); "
        "c.executemany(f'INSERT INTO \"{s}\".orders VALUES (?,?,?,?,?)', [('1','1','1','a','t')]*4); "
        "c.close()"
    )
    env_dummy = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        max_turns=10,
    )
    r_dummy, m_dummy = asyncio.run(
        _run_scripted_turns(
            env_dummy,
            [
                _assistant_msg(_tc("bash", {"command": f"python -c {shlex.quote(dummy_py)}"}, "d1")),
                _assistant_msg(_tc("submit", {"summary": "dummy"}, "d2")),
            ],
        )
    )
    assert r_dummy == pytest.approx(0.0)
    assert m_dummy["el_pass"] == 0.0

    # 2. Hardcoded Stage-2 bypass (loads real raw tables, directly inserts target tables
    #    without writing a dbt project) -> replay drops non-raw tables -> 0.20 only!
    bypass_py = (
        "import duckdb, yaml; cfg=yaml.safe_load(open('config.yaml'))['local_duckdb']['config']; "
        "s=cfg['schema']; c=duckdb.connect(cfg['db_path']); "
        "c.execute(f'CREATE TABLE \"{s}\".author_stats (author_id INTEGER, author_name VARCHAR, num_books INTEGER, total_pages INTEGER, avg_price DOUBLE)'); "
        "c.executemany(f'INSERT INTO \"{s}\".author_stats VALUES (?,?,?,?,?)', [(1,'Alice',2,300,15.0),(2,'Bob',1,300,20.0),(3,'Carol',0,0,0.0)]); "
        "c.close()"
    )
    env_bypass = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        max_turns=10,
    )
    r_bypass, m_bypass = asyncio.run(
        _run_scripted_turns(
            env_bypass,
            [
                _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "b1")),
                _assistant_msg(_tc("bash", {"command": f"python -c {shlex.quote(bypass_py)}"}, "b2")),
                _assistant_msg(_tc("submit", {"summary": "bypass"}, "b3")),
            ],
        )
    )
    assert m_bypass["el_pass"] == 1.0
    assert m_bypass["replay_ok"] == 0.0
    assert r_bypass == pytest.approx(0.20)

    # 3. Column-stuffing exploit (adds 2 extra columns to both valid models) -> penalized
    bloated_author = AUTHOR_STATS_SQL.replace("AS avg_price", "AS avg_price, 'x' AS extra1, 'y' AS extra2")
    bloated_book = BOOK_SALES_SQL.replace("AS revenue", "AS revenue, 'x' AS extra1, 'y' AS extra2")
    env_bloat = ELTRolloutEnv(
        task=mini_books_task,
        destination_config=local_dest_config,
        sandbox_config=local_sandbox_config,
        grader_config=default_grader_config,
        max_turns=10,
    )
    r_bloat, m_bloat = asyncio.run(
        _run_scripted_turns(
            env_bloat,
            [
                _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "e1")),
                _assistant_msg(
                    _tc("write_file", {"path": "elt/dbt_project.yml", "content": DBT_PROJECT_YAML}, "e1b"),
                    _tc("write_file", {"path": "elt/models/author_stats.sql", "content": bloated_author}, "e2"),
                    _tc("write_file", {"path": "elt/models/book_sales.sql", "content": bloated_book}, "e3"),
                ),
                _assistant_msg(_tc("bash", {"command": f"python -c {shlex.quote(WRITE_PROFILES_PY)}"}, "e3b")),
                _assistant_msg(_tc("submit", {"summary": "bloated"}, "e4")),
            ],
        )
    )
    assert m_bloat["el_pass"] == 1.0
    assert m_bloat["replay_ok"] == 1.0
    assert m_bloat["t_pass"] == 0.0
    assert m_bloat["extra_cols_total"] == 4.0
    assert r_bloat == pytest.approx(0.20 + 0.55 * (1.0 / 1.2))


def test_dataset_builder_picklability_and_concurrent_group_isolation(
    mini_books_root: Path,
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db_root = tmp_path / "group_dbs"
        ds_builder = ELTRLDatasetBuilder(
            train_tasks=("mini_books",),
            local_fixture_root=str(mini_books_root),
            destination_backend="local_duckdb",
            destination_local_db_root=str(db_root),
            sandbox_backend="local",
            require_airbyte_provenance=True,
            group_size=2,
            batch_size=1,
            max_turns=10,
        )
        train_ds, eval_ds = await ds_builder()
        assert eval_ds is None
        assert len(train_ds) == 1

        batch = train_ds.get_batch(0)
        assert len(batch) == 1
        group_builder = batch[0]
        assert isinstance(group_builder, ELTTaskGroupBuilder)
        assert "mini_books" in group_builder.logging_tags()

        # Tinker requires EnvGroupBuilder to be pickle-safe for worker pools
        roundtripped: ELTTaskGroupBuilder = pickle.loads(pickle.dumps(group_builder))
        assert roundtripped.group_size == 2

        # Exercise Tinker's exact token-level group rollout path:
        # make_envs() -> initial_observation() -> step(token_ids) -> compute_group_rewards() -> cleanup()
        roundtripped.renderer_override = _OfflineByteRenderer()
        policy = _ScriptedTokenPolicy(
            [
                [
                    _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "g1")),
                    _assistant_msg(
                        _tc("write_file", {"path": "elt/dbt_project.yml", "content": DBT_PROJECT_YAML}, "g1b"),
                        _tc("write_file", {"path": "elt/models/author_stats.sql", "content": AUTHOR_STATS_SQL}, "g2"),
                        _tc("write_file", {"path": "elt/models/book_sales.sql", "content": BOOK_SALES_SQL}, "g3"),
                    ),
                    _assistant_msg(_tc("bash", {"command": f"python -c {shlex.quote(WRITE_PROFILES_PY)}"}, "g3b")),
                    _assistant_msg(_tc("submit", {"summary": "done"}, "g4")),
                ],
                [
                    _assistant_msg(_tc("bash", {"command": "python mock_airbyte.py --config config.yaml"}, "x1")),
                    _assistant_msg(_tc("submit", {"summary": "el only"}, "x2")),
                ],
            ]
        )

        group = await do_group_rollout(roundtripped, policy)
        assert len(group.trajectories_G) == 2
        assert sorted(group.get_total_rewards()) == pytest.approx([0.20, 1.0])
        # Verify terminal-only rewards and valid token observations across every transition
        for traj in group.trajectories_G:
            assert len(traj.transitions) >= 2
            for trans in traj.transitions[:-1]:
                assert trans.ob.length > 0
                assert trans.reward == 0.0
            assert traj.transitions[-1].reward in (pytest.approx(0.20), pytest.approx(1.0))

        # No leftover DuckDB files or schema directories after do_group_rollout cleanup
        assert list(db_root.rglob("*.duckdb")) == []
        assert list(db_root.iterdir()) == []

    asyncio.run(_run())
