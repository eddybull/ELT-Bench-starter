"""Tinker RLVR environment, group builder, and RL dataset for ELT-Bench.

Reuses ``tinker_cookbook.tool_use`` (``@tool``, ``simple_tool_result``,
``error_tool_result``, ``AgentToolMessageEnv``, ``build_agent_tool_env``) and
``tinker_cookbook.rl.types`` (``Env``, ``EnvGroupBuilder``, ``RLDataset``,
``RLDatasetBuilder``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import chz
import tinker
from tinker_cookbook import model_info
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.renderers import Message, Renderer, get_renderer
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy, RolloutLimits
from tinker_cookbook.rl.rollout_presets import RolloutConfig
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    InitialObservationOverflow,
    Metrics,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
    Trajectory,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.tool_use import (
    AgentToolMessageEnv,
    Tool,
    ToolResult,
    build_agent_tool_env,
    error_tool_result,
    simple_tool_result,
    tool,
)

from elt_bench_rl.config import DestinationConfig, GraderConfig, SandboxConfig, TaskSpec
from elt_bench_rl.destinations import (
    DestinationBackend,
    get_destination_backend,
    resolve_elt_bench_destination,
)
from elt_bench_rl.grader.reward import ELTGrader, GradeResult
from elt_bench_rl.prompts import build_initial_messages
from elt_bench_rl.sandbox import RolloutSandbox, create_sandbox
from elt_bench_rl.tasks import load_elt_bench_task, load_local_fixture_task

logger = logging.getLogger(__name__)


def copy_task_workspace(src_input_dir: Path, dst_workspace: Path) -> None:
    """Copy a task input bundle into an isolated workspace, excluding host credentials."""
    dst_workspace.mkdir(parents=True, exist_ok=True)
    for item in src_input_dir.iterdir():
        if item.name.endswith("_credential.json"):
            continue
        target = dst_workspace / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    (dst_workspace / "elt").mkdir(parents=True, exist_ok=True)


def make_physical_schema(task_name: str, rollout_id: str) -> str:
    """Generate a unique, warehouse-safe physical schema name for one rollout."""
    clean_task = "".join(c if c.isalnum() or c == "_" else "_" for c in task_name.lower())
    clean_id = "".join(c for c in rollout_id.lower() if c.isalnum())[:12]
    return f"{clean_task}__r{clean_id}"


class _ELTToolSuite:
    """Stateful tool handlers bound to one rollout sandbox."""

    def __init__(self, sandbox: RolloutSandbox) -> None:
        self._sandbox = sandbox
        self.submitted: bool = False
        self.submit_summary: str = ""
        self.tool_call_counts: dict[str, int] = {}

    def _record_call(self, name: str) -> None:
        self.tool_call_counts[name] = self.tool_call_counts.get(name, 0) + 1

    def build_tools(self) -> list[Tool]:
        return [
            self.bash,
            self.read_file,
            self.write_file,
            self.edit_file,
            self.list_files,
            self.submit,
        ]

    @tool
    async def bash(
        self,
        command: Annotated[str, "Shell command to execute inside the rollout workspace"],
        timeout_sec: Annotated[int | None, "Optional timeout in seconds"] = None,
    ) -> ToolResult:
        """Execute a bash command inside the isolated ELT workspace container."""
        self._record_call("bash")
        try:
            res = await asyncio.to_thread(self._sandbox.exec_bash, command, timeout_sec)
            payload = {
                "exit_code": res.exit_code,
                "timed_out": res.timed_out,
                "stdout": res.stdout,
                "stderr": res.stderr,
            }
            return simple_tool_result(
                json.dumps(payload, ensure_ascii=False),
                name="bash",
                metrics={"bash_duration_sec": res.duration_sec},
            )
        except Exception as exc:
            return error_tool_result(str(exc), name="bash")

    @tool
    async def read_file(
        self,
        path: Annotated[str, "Path relative to workspace or absolute inside /workspace"],
        start_line: Annotated[int, "1-indexed starting line number"] = 1,
        end_line: Annotated[int, "1-indexed inclusive ending line number"] = 400,
    ) -> ToolResult:
        """Read lines from a file inside the task workspace."""
        self._record_call("read_file")
        try:
            content = await asyncio.to_thread(self._sandbox.read_file, path, start_line, end_line)
            return simple_tool_result(content, name="read_file")
        except Exception as exc:
            return error_tool_result(str(exc), name="read_file")

    @tool
    async def write_file(
        self,
        path: Annotated[str, "Target file path strictly under elt/"],
        content: Annotated[str, "Complete file contents to write"],
    ) -> ToolResult:
        """Create or overwrite a file under the writable elt/ directory."""
        self._record_call("write_file")
        try:
            msg = await asyncio.to_thread(self._sandbox.write_file, path, content)
            return simple_tool_result(msg, name="write_file")
        except Exception as exc:
            return error_tool_result(str(exc), name="write_file")

    @tool
    async def edit_file(
        self,
        path: Annotated[str, "Target file path strictly under elt/"],
        old_text: Annotated[str, "Exact text to replace"],
        new_text: Annotated[str, "Replacement text"],
    ) -> ToolResult:
        """Replace an exact substring inside a file under elt/."""
        self._record_call("edit_file")
        try:
            msg = await asyncio.to_thread(self._sandbox.edit_file, path, old_text, new_text)
            return simple_tool_result(msg, name="edit_file")
        except Exception as exc:
            return error_tool_result(str(exc), name="edit_file")

    @tool
    async def list_files(
        self,
        path: Annotated[str, "Directory path relative to workspace"] = ".",
    ) -> ToolResult:
        """List files and subdirectories inside the task workspace."""
        self._record_call("list_files")
        try:
            listing = await asyncio.to_thread(self._sandbox.list_files, path)
            return simple_tool_result(listing, name="list_files")
        except Exception as exc:
            return error_tool_result(str(exc), name="list_files")

    @tool
    async def submit(
        self,
        summary: Annotated[str, "Brief summary of the completed ELT pipeline"] = "",
    ) -> ToolResult:
        """Submit the finished ELT pipeline for host-side warehouse grading and end the episode."""
        self._record_call("submit")
        self.submitted = True
        self.submit_summary = summary
        return simple_tool_result(
            json.dumps({"status": "submitted", "summary": summary}),
            name="submit",
            should_stop=True,
        )


class ELTRolloutEnv(Env):
    """Single-use Tinker ``Env`` managing one isolated ELT-Bench rollout.

    Delegates multi-turn tool orchestration and token rendering to
    ``tinker_cookbook.tool_use.build_agent_tool_env`` (with sequential tool
    execution), runs execution-based warehouse grading once at episode end, and
    guarantees idempotent cleanup of container, Airbyte, schema, and temp files.
    """

    def __init__(
        self,
        *,
        task: TaskSpec,
        destination_config: DestinationConfig,
        sandbox_config: SandboxConfig,
        grader_config: GraderConfig,
        renderer: Renderer | None = None,
        max_turns: int = 40,
        max_trajectory_tokens: int | None = None,
        max_generation_tokens: int | None = None,
        rollout_id: str | None = None,
        failed_parse_reward: float = 0.0,
        terminate_on_parse_error: bool = True,
        max_consecutive_parse_errors: int = 2,
    ) -> None:
        self.task = task
        self.destination_config = destination_config
        self.sandbox_config = sandbox_config
        self.grader_config = grader_config
        self.renderer = renderer
        self.max_turns = max_turns
        self.max_trajectory_tokens = max_trajectory_tokens
        self.max_generation_tokens = max_generation_tokens
        self.failed_parse_reward = failed_parse_reward
        self.terminate_on_parse_error = terminate_on_parse_error
        self.max_consecutive_parse_errors = max(0, int(max_consecutive_parse_errors))

        self.rollout_id = rollout_id or uuid.uuid4().hex[:10]
        self.physical_schema = make_physical_schema(task.task_name, self.rollout_id)

        self._destination: DestinationBackend | None = None
        self._sandbox: RolloutSandbox | None = None
        self._host_workspace: Path | None = None
        self._tool_suite: _ELTToolSuite | None = None
        self._msg_env: AgentToolMessageEnv | None = None
        self._inner_env: EnvFromMessageEnv | None = None
        self._grader = ELTGrader(grader_config)
        self._initialized = False
        self._cleaned_up = False
        self._step_calls = 0
        self.last_grade: GradeResult | None = None

    @property
    def message_env(self) -> AgentToolMessageEnv:
        """Access the underlying ``AgentToolMessageEnv`` (after ``setup()``)."""
        assert self._msg_env is not None, "Call setup() or initial_observation() first"
        return self._msg_env

    @property
    def host_workspace(self) -> Path | None:
        return self._host_workspace

    @property
    def tool_call_counts(self) -> dict[str, int]:
        return dict(self._tool_suite.tool_call_counts) if self._tool_suite is not None else {}

    def _build_parse_error_policy(self) -> ParseErrorPolicy | None:
        if self.max_consecutive_parse_errors <= 0:
            return None
        return ParseErrorPolicy(
            max_consecutive=self.max_consecutive_parse_errors,
            penalty_per_error=0.0,
            terminal_reward=0.0,
        )

    def _build_rollout_config(self) -> RolloutConfig:
        return RolloutConfig(
            limits=RolloutLimits(max_turns=self.max_turns),
            parse_errors=self._build_parse_error_policy(),
            tool_execution="sequential",
        )

    async def _grade_terminal(self, messages: list[Message]) -> tuple[float, dict[str, float]]:
        del messages
        assert self._destination is not None
        assert self._sandbox is not None
        assert self._host_workspace is not None
        assert self._tool_suite is not None
        assert self._msg_env is not None

        turns = max(1, self._step_calls, self._msg_env._turn_count)
        try:
            grade = await asyncio.to_thread(
                self._grader.grade,
                self._destination,
                self._sandbox,
                self.task,
                self.physical_schema,
                self._host_workspace,
                turns=turns,
                max_turns=self.max_turns,
                submitted=self._tool_suite.submitted,
                sandbox_denials=self._sandbox.denial_count,
                airbyte_host_url=self.sandbox_config.airbyte_host_url,
                airbyte_credential_path=self.sandbox_config.airbyte_credential_path,
            )
            self.last_grade = grade
            return grade.reward, dict(grade.metrics)
        except Exception as exc:
            logger.exception("Terminal grading failed for rollout %s: %s", self.rollout_id, exc)
            return 0.0, {"grading_error": 1.0, "reward": 0.0}

    async def setup(self) -> list[Message]:
        """Prepare isolated workspace, warehouse schema, sandbox, and tool env."""
        if self._initialized:
            assert self._msg_env is not None
            return await self._msg_env.initial_observation()

        host_ws = Path(tempfile.mkdtemp(prefix=f"elt_rl_ws_{self.rollout_id}_"))
        self._host_workspace = host_ws
        dest = get_destination_backend(self.destination_config)
        self._destination = dest
        sandbox = create_sandbox(self.sandbox_config)
        self._sandbox = sandbox

        try:
            await asyncio.to_thread(copy_task_workspace, self.task.input_dir, host_ws)
            await asyncio.to_thread(dest.prepare_namespace, self.physical_schema)
            config_yaml = host_ws / "config.yaml"
            if config_yaml.is_file():
                await asyncio.to_thread(dest.rewrite_task_config, config_yaml, self.physical_schema)
            await asyncio.to_thread(
                sandbox.start,
                host_ws,
                self.rollout_id,
                database=self.destination_config.database,
                physical_schema=self.physical_schema,
            )
        except Exception:
            await self.cleanup()
            raise

        self._tool_suite = _ELTToolSuite(sandbox)
        tools = self._tool_suite.build_tools()
        raw_messages = build_initial_messages(
            task_name=self.task.task_name,
            destination_backend=dest.name,
            destination_display_name=dest.display_name,
            workspace_root=sandbox.workspace_root,
            task_prompt_builder=dest.build_task_prompt,
        )
        system_prompt = raw_messages[0]["content"]
        user_prompt = raw_messages[1]["content"]

        if self.renderer is not None:
            tool_specs = [t.to_spec() for t in tools]
            try:
                prefix_messages = self.renderer.create_conversation_prefix_with_tools(
                    tool_specs, system_prompt=system_prompt
                )
            except NotImplementedError:
                prefix_messages = [{"role": "system", "content": system_prompt}]
            initial_messages: list[Message] = [
                *prefix_messages,
                {"role": "user", "content": user_prompt},
            ]
        else:
            initial_messages = [
                {"role": m["role"], "content": m["content"]}  # type: ignore[misc]
                for m in raw_messages
            ]

        rollout_cfg = self._build_rollout_config()
        if self.renderer is not None:
            self._inner_env = build_agent_tool_env(
                renderer=self.renderer,
                tools=tools,
                initial_messages=initial_messages,
                reward_fn=self._grade_terminal,
                rollout_config=rollout_cfg,
                max_turns=self.max_turns,
                failed_parse_reward=self.failed_parse_reward,
                terminate_on_parse_error=self.terminate_on_parse_error,
                max_trajectory_tokens=self.max_trajectory_tokens,
                max_generation_tokens=self.max_generation_tokens,
                context_overflow_reward=0.0,
            )
            assert isinstance(self._inner_env.message_env, AgentToolMessageEnv)
            self._msg_env = self._inner_env.message_env
        else:
            self._msg_env = AgentToolMessageEnv(
                tools=tools,
                initial_messages=initial_messages,
                max_turns=self.max_turns,
                reward_fn=self._grade_terminal,
                failed_parse_reward=self.failed_parse_reward,
                terminate_on_parse_error=self.terminate_on_parse_error,
                parse_error_policy=rollout_cfg.parse_errors,
                tool_execution="sequential",
            )

        self._initialized = True
        return await self._msg_env.initial_observation()

    async def initial_observation(
        self,
    ) -> tuple[Observation, StopCondition] | InitialObservationOverflow:
        """Tinker ``Env.initial_observation`` entrypoint."""
        if self.renderer is None:
            raise RuntimeError(
                "ELTRolloutEnv.initial_observation() requires a Renderer; "
                "use setup() + message_env.step() for renderer-free local message rollouts."
            )
        await self.setup()
        assert self._inner_env is not None
        res = await self._inner_env.initial_observation()
        if isinstance(res, InitialObservationOverflow):
            await self.cleanup()
        return res

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        """Tinker ``Env.step`` entrypoint with guaranteed cleanup on episode end or error."""
        if self._inner_env is None:
            raise RuntimeError("ELTRolloutEnv has not been initialized via initial_observation()")
        self._step_calls += 1
        try:
            result = await self._inner_env.step(action, extra=extra)
        except BaseException:
            await self.cleanup()
            raise
        if result.episode_done:
            # If the episode terminated on a parse error or context overflow without
            # invoking AgentToolMessageEnv._grade(), grade warehouse state anyway so
            # crashed/aborted rollouts never escape grading.
            if self.last_grade is None and self._destination is not None:
                reward, metrics = await self._grade_terminal([])
                result = StepResult(
                    reward=reward,
                    episode_done=True,
                    next_observation=result.next_observation,
                    next_stop_condition=result.next_stop_condition,
                    metrics={**result.metrics, **metrics},
                    logs=result.logs,
                )
            await self.cleanup()
        return result

    async def step_message(self, message: Message) -> tuple[float, bool, dict[str, float]]:
        """Renderer-free message step helper for offline/scripted rollouts & tests."""
        assert self._msg_env is not None, "Call setup() first"
        self._step_calls += 1
        try:
            res = await self._msg_env.step(message)
        except BaseException:
            await self.cleanup()
            raise
        reward = float(res.reward)
        metrics = dict(res.metrics)
        if res.episode_done:
            if self.last_grade is None and self._destination is not None:
                graded_reward, graded_metrics = await self._grade_terminal([])
                reward = graded_reward
                metrics = {**metrics, **graded_metrics}
            await self.cleanup()
        return reward, bool(res.episode_done), metrics

    async def cleanup(self) -> None:
        """Idempotently tear down sandbox, Airbyte resources, warehouse schema, and temp dir."""
        if self._cleaned_up:
            return
        self._cleaned_up = True

        if self._sandbox is not None:
            try:
                await asyncio.to_thread(self._sandbox.close)
            except Exception as exc:
                logger.warning("Sandbox cleanup error (%s): %s", self.rollout_id, exc)
            finally:
                self._sandbox = None

        if self._destination is not None:
            try:
                if self.sandbox_config.cleanup_namespace:
                    await asyncio.to_thread(
                        self._destination.cleanup_namespace, self.physical_schema
                    )
            except Exception as exc:
                logger.warning("Namespace cleanup error (%s): %s", self.physical_schema, exc)
            finally:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._destination.close)
                self._destination = None

        if self._host_workspace is not None and self.sandbox_config.cleanup_workspace:
            try:
                await asyncio.to_thread(shutil.rmtree, self._host_workspace, True)
            except Exception as exc:
                logger.warning("Workspace cleanup error (%s): %s", self._host_workspace, exc)


def resolve_renderer(model_name: str, renderer_name: str | None = None) -> Renderer:
    """Resolve a ``tinker_cookbook`` Renderer for ``model_name``."""
    resolved_name = renderer_name or model_info.get_recommended_renderer_name(model_name)
    tokenizer = get_tokenizer(model_name)
    return get_renderer(resolved_name, tokenizer)


@dataclass
class ELTTaskGroupBuilder(EnvGroupBuilder):
    """Pickle-safe ``EnvGroupBuilder`` spawning ``group_size`` isolated ELT rollouts."""

    task: TaskSpec
    destination_config: DestinationConfig
    sandbox_config: SandboxConfig
    grader_config: GraderConfig
    model_name: str
    renderer_name: str | None = None
    group_size: int = 2
    max_turns: int = 40
    max_trajectory_tokens: int | None = None
    max_generation_tokens: int | None = None
    renderer_override: Renderer | None = field(default=None, repr=False)
    _created_envs: list[ELTRolloutEnv] = field(default_factory=list, init=False, repr=False)

    def __copy__(self) -> ELTTaskGroupBuilder:
        copied = self.__class__.__new__(self.__class__)
        copied.__dict__.update(self.__dict__)
        copied._created_envs = []
        return copied

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_created_envs"] = []
        state["renderer_override"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._created_envs = []

    async def make_envs(self) -> Sequence[Env]:
        renderer = (
            self.renderer_override
            if self.renderer_override is not None
            else resolve_renderer(self.model_name, self.renderer_name)
        )
        envs: list[ELTRolloutEnv] = [
            ELTRolloutEnv(
                task=self.task,
                destination_config=self.destination_config,
                sandbox_config=self.sandbox_config,
                grader_config=self.grader_config,
                renderer=renderer,
                max_turns=self.max_turns,
                max_trajectory_tokens=self.max_trajectory_tokens,
                max_generation_tokens=self.max_generation_tokens,
            )
            for _ in range(self.group_size)
        ]
        # Preserve envs from any prior make_envs() calls (e.g. RetryOnFailure / MinViableGroup
        # retries) via a new list so shallow copies never share mutable state.
        self._created_envs = [*self._created_envs, *envs]
        return envs

    async def compute_group_rewards(
        self,
        trajectory_group: list[Trajectory],
        env_group: Sequence[Env],
    ) -> list[tuple[float, Metrics]]:
        # Defense-in-depth cleanup after all group trajectories complete.
        for env in env_group:
            if isinstance(env, ELTRolloutEnv):
                try:
                    await env.cleanup()
                except Exception as exc:
                    logger.warning("Group cleanup warning: %s", exc)
        return [(0.0, {}) for _ in trajectory_group]

    async def cleanup(self) -> None:
        for env in self._created_envs:
            try:
                await env.cleanup()
            except Exception as exc:
                logger.warning("EnvGroupBuilder.cleanup warning: %s", exc)
        self._created_envs = []

    def logging_tags(self) -> list[str]:
        return [self.task.task_name, self.destination_config.backend, "elt_bench", "rlvr"]


class ELTRLDataset(RLDataset):
    """Batched RL dataset yielding ``ELTTaskGroupBuilder`` groups."""

    def __init__(self, builders: Sequence[ELTTaskGroupBuilder], batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._builders = list(builders)
        self._batch_size = batch_size

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self._batch_size
        return self._builders[start : start + self._batch_size]

    def __len__(self) -> int:
        if not self._builders:
            return 0
        return max(1, (len(self._builders) + self._batch_size - 1) // self._batch_size)


@chz.chz
class ELTRLDatasetBuilder(RLDatasetBuilder):
    """``chz``-configured ``RLDatasetBuilder`` for ELT-Bench Tinker RLVR."""

    train_tasks: tuple[str, ...] = ("books",)
    eval_tasks: tuple[str, ...] = ()
    elt_bench_root: str | None = None
    local_fixture_root: str | None = None
    destination_backend: str = "local_duckdb"
    destination_database: str = "elt_rl"
    destination_credential_path: str | None = None
    destination_agent_credential_path: str | None = None
    destination_role: str | None = None
    destination_warehouse: str | None = None
    destination_stage1_workers: int = 8
    destination_local_db_root: str | None = None
    destination_options_json: str = "{}"
    sandbox_backend: str = "local"
    docker_image: str = "elt-swe:offline"
    docker_network: str = "elt-docker_elt_network"
    sandbox_network_mode: str = "unrestricted"
    default_command_timeout_sec: int = 300
    max_command_timeout_sec: int = 600
    max_output_chars: int = 12_000
    airbyte_host_url: str = "http://localhost:8000/api/public/v1"
    airbyte_credential_path: str | None = None
    cleanup_workspace: bool = True
    cleanup_namespace: bool = True
    comparison_rule: str = "typed"
    replay_transformations: bool = True
    require_airbyte_provenance: bool = False
    replay_timeout_sec: int = 300
    weight_el: float = 0.20
    weight_t: float = 0.55
    weight_t_bonus: float = 0.25
    weight_efficiency: float = 0.00
    extra_col_penalty: float = 0.10
    model_name: str = "Qwen/Qwen3-8B"
    renderer_name: str | None = None
    group_size: int = 2
    batch_size: int = 1
    max_turns: int = 40
    max_trajectory_tokens: int | None = None
    max_generation_tokens: int | None = None
    num_repeats: int = 1

    def _load_task(self, task_name: str) -> TaskSpec:
        if self.local_fixture_root:
            return load_local_fixture_task(self.local_fixture_root, task_name)
        if self.elt_bench_root:
            dest_name = resolve_elt_bench_destination(self.destination_backend)
            return load_elt_bench_task(
                self.elt_bench_root,
                task_name,
                destination=dest_name,
            )
        raise ValueError("Set either elt_bench_root or local_fixture_root on ELTRLDatasetBuilder")

    def _build_configs(self) -> tuple[DestinationConfig, SandboxConfig, GraderConfig]:
        dest_cfg = DestinationConfig(
            backend=self.destination_backend,
            database=self.destination_database,
            credential_path=(
                Path(self.destination_credential_path).resolve()
                if self.destination_credential_path
                else None
            ),
            agent_credential_path=(
                Path(self.destination_agent_credential_path).resolve()
                if self.destination_agent_credential_path
                else None
            ),
            role=self.destination_role,
            warehouse=self.destination_warehouse,
            stage1_workers=self.destination_stage1_workers,
            local_db_root=(
                Path(self.destination_local_db_root).resolve()
                if self.destination_local_db_root
                else None
            ),
            options=tuple(sorted((json.loads(self.destination_options_json) or {}).items())),
        )
        sb_cfg = SandboxConfig(
            backend=self.sandbox_backend,  # type: ignore[arg-type]
            docker_image=self.docker_image,
            docker_network=self.docker_network,
            network_mode=self.sandbox_network_mode,  # type: ignore[arg-type]
            default_command_timeout_sec=self.default_command_timeout_sec,
            max_command_timeout_sec=self.max_command_timeout_sec,
            max_output_chars=self.max_output_chars,
            airbyte_host_url=self.airbyte_host_url,
            airbyte_credential_path=(
                Path(self.airbyte_credential_path).resolve()
                if self.airbyte_credential_path
                else None
            ),
            cleanup_workspace=self.cleanup_workspace,
            cleanup_namespace=self.cleanup_namespace,
        )
        gr_cfg = GraderConfig(
            comparison_rule=self.comparison_rule,  # type: ignore[arg-type]
            replay_transformations=self.replay_transformations,
            require_airbyte_provenance=self.require_airbyte_provenance,
            replay_timeout_sec=self.replay_timeout_sec,
            weight_el=self.weight_el,
            weight_t=self.weight_t,
            weight_t_bonus=self.weight_t_bonus,
            weight_efficiency=self.weight_efficiency,
            extra_col_penalty=self.extra_col_penalty,
        )
        return dest_cfg, sb_cfg, gr_cfg

    def _make_group_builder(self, task_name: str) -> ELTTaskGroupBuilder:
        task = self._load_task(task_name)
        dest_cfg, sb_cfg, gr_cfg = self._build_configs()
        return ELTTaskGroupBuilder(
            task=task,
            destination_config=dest_cfg,
            sandbox_config=sb_cfg,
            grader_config=gr_cfg,
            model_name=self.model_name,
            renderer_name=self.renderer_name,
            group_size=self.group_size,
            max_turns=self.max_turns,
            max_trajectory_tokens=self.max_trajectory_tokens,
            max_generation_tokens=self.max_generation_tokens,
        )

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        train_builders = [
            self._make_group_builder(task)
            for _ in range(max(1, self.num_repeats))
            for task in self.train_tasks
        ]
        train_ds = ELTRLDataset(train_builders, batch_size=self.batch_size)
        eval_ds = (
            ELTRLDataset(
                [self._make_group_builder(task) for task in self.eval_tasks],
                batch_size=self.batch_size,
            )
            if self.eval_tasks
            else None
        )
        return train_ds, eval_ds


# Ensure `tinker` stays imported for ModelInput typing / runtime checks.
_ = tinker.ModelInput
