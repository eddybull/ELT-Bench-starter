"""Standalone single-task ELT-Bench rollout CLI.

Runs one isolated rollout on an official ELT-Bench task (e.g., ``books`` on
Snowflake) or a local fixture using a Tinker SamplingClient policy, then prints
the structured execution-derived ``GradeResult`` JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import tempfile
from pathlib import Path

import tinker
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl.rollouts import do_single_rollout

from elt_bench_rl.config import RolloutRecipeConfig, TaskSpec, load_recipe_config
from elt_bench_rl.destinations import resolve_elt_bench_destination
from elt_bench_rl.env import ELTRolloutEnv, resolve_renderer
from elt_bench_rl.fixtures import build_mini_books_fixture
from elt_bench_rl.grader.reward import summarize_grade_result
from elt_bench_rl.tasks import load_elt_bench_task, load_local_fixture_task

logger = logging.getLogger(__name__)


def _resolve_task(
    cfg: RolloutRecipeConfig,
    task_name: str,
    *,
    auto_fixture_dir: Path | None = None,
) -> TaskSpec:
    if cfg.local_fixture_root is not None:
        return load_local_fixture_task(cfg.local_fixture_root, task_name)
    if auto_fixture_dir is not None:
        return load_local_fixture_task(auto_fixture_dir, task_name)
    if cfg.elt_bench_root is not None:
        dest = resolve_elt_bench_destination(cfg.destination.backend)
        return load_elt_bench_task(cfg.elt_bench_root, task_name, destination=dest)
    raise ValueError("Recipe config must set elt_bench_root or local_fixture_root")


async def run_tinker_rollout(
    cfg: RolloutRecipeConfig,
    *,
    task_name: str,
    model_name: str | None = None,
    renderer_name: str | None = None,
    max_turns: int | None = None,
    temperature: float = 0.7,
) -> dict[str, object]:
    """Execute one live rollout driven by a Tinker ``SamplingClient``."""
    model = model_name or cfg.model_name
    effective_renderer = (
        renderer_name
        if renderer_name is not None
        else (cfg.renderer_name if model == cfg.model_name else None)
    )
    temp_fixture: Path | None = None
    if (
        cfg.local_fixture_root is None
        and cfg.elt_bench_root is None
        and cfg.destination.backend == "local_duckdb"
    ):
        temp_fixture = Path(tempfile.mkdtemp(prefix="elt_rl_fixture_"))
        build_mini_books_fixture(temp_fixture)

    try:
        task = _resolve_task(cfg, task_name, auto_fixture_dir=temp_fixture)
        renderer = resolve_renderer(model, effective_renderer)

        service_client = tinker.ServiceClient()
        sampling_client = service_client.create_sampling_client(base_model=model)
        policy = TinkerTokenCompleter(
            sampling_client=sampling_client,
            max_tokens=cfg.max_tokens,
            temperature=temperature,
        )

        env = ELTRolloutEnv(
            task=task,
            destination_config=cfg.destination,
            sandbox_config=cfg.sandbox,
            grader_config=cfg.grader,
            renderer=renderer,
            max_turns=max_turns or cfg.max_turns,
            max_trajectory_tokens=cfg.max_trajectory_tokens,
            max_generation_tokens=cfg.max_tokens,
        )
        host_ws: Path | None = None
        try:
            traj = await do_single_rollout(policy, env)
            host_ws = env.host_workspace
            total_reward = sum(t.reward for t in traj.transitions)
            tool_calls = env.tool_call_counts
            report: dict[str, object] = {
                "task": task.task_name,
                "rollout_id": env.rollout_id,
                "physical_schema": env.physical_schema,
                "model": model,
                "num_transitions": len(traj.transitions),
                "stop_reason": traj.stop_reason,
                "tool_calls": tool_calls,
                "total_tool_calls": sum(tool_calls.values()),
                "total_reward": total_reward,
                "grade": summarize_grade_result(env.last_grade) if env.last_grade else None,
            }
        finally:
            await env.cleanup()
        report["workspace_removed"] = bool(host_ws is None or not host_ws.exists())
        return report
    finally:
        if temp_fixture is not None:
            shutil.rmtree(temp_fixture, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single ELT-Bench RLVR rollout.")
    parser.add_argument("--config", type=Path, required=True, help="Path to recipe YAML config")
    parser.add_argument("--task", default=None, help="Task name (defaults to first train_task)")
    parser.add_argument("--model", default=None, help="Override base model name")
    parser.add_argument(
        "--renderer",
        default=None,
        help="Override tinker-cookbook renderer name (auto-detected if --model changes)",
    )
    parser.add_argument("--max-turns", type=int, default=None, help="Override max turns")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--output-json", type=Path, default=None, help="Optional file to save report")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s %(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_recipe_config(args.config)
    task_name = args.task or cfg.train_tasks[0]
    report = asyncio.run(
        run_tinker_rollout(
            cfg,
            task_name=task_name,
            model_name=args.model,
            renderer_name=args.renderer,
            max_turns=args.max_turns,
            temperature=args.temperature,
        )
    )
    rendered = json.dumps(report, indent=2, default=str)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
