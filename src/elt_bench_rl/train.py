"""Tinker RLVR training entrypoint for ELT-Bench.

Directly reuses ``tinker_cookbook.rl.train.{Config, main}`` with
``ELTRLDatasetBuilder`` so synchronous/asynchronous rollout collection, GRPO
advantage estimation, KL regularization, checkpointing, and logging all come
from ``tinker-cookbook``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import tempfile
from pathlib import Path

from tinker_cookbook.rl import train as rl_train
from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.rollout_strategy import RetryOnFailure, RolloutStrategy

from elt_bench_rl.config import RolloutRecipeConfig, load_recipe_config
from elt_bench_rl.env import ELTRLDatasetBuilder
from elt_bench_rl.fixtures import build_mini_books_fixture


def build_train_config(
    cfg: RolloutRecipeConfig,
    *,
    num_steps: int | None = None,
    remove_constant_reward_groups: bool | None = None,
    log_path_override: Path | None = None,
    local_fixture_root_override: Path | None = None,
    local_db_root_override: Path | None = None,
    model_name_override: str | None = None,
    renderer_name_override: str | None = None,
    max_turns_override: int | None = None,
    group_size_override: int | None = None,
    num_epochs_override: int | None = None,
    async_steps_ahead_override: int | None = None,
    load_checkpoint_path_override: str | None = None,
    wandb_project_override: str | None = None,
    wandb_name_override: str | None = None,
) -> rl_train.Config:
    """Convert a ``RolloutRecipeConfig`` into a ``tinker_cookbook.rl.train.Config``."""
    if not cfg.train_tasks:
        raise ValueError("RolloutRecipeConfig.train_tasks must contain at least one task")

    effective_max_steps = num_steps if num_steps is not None else cfg.max_steps
    if effective_max_steps is not None and effective_max_steps <= 0:
        raise ValueError(f"num_steps / max_steps must be positive, got {effective_max_steps}")

    effective_epochs = num_epochs_override if num_epochs_override is not None else cfg.num_epochs
    if effective_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1, got {effective_epochs}")

    fixture_root = local_fixture_root_override or cfg.local_fixture_root
    local_db_root = local_db_root_override or cfg.destination.local_db_root
    effective_model = model_name_override or cfg.model_name
    effective_renderer = (
        renderer_name_override
        if renderer_name_override is not None
        else (cfg.renderer_name if effective_model == cfg.model_name else None)
    )
    effective_max_turns = max_turns_override if max_turns_override is not None else cfg.max_turns
    effective_group_size = (
        group_size_override if group_size_override is not None else cfg.group_size
    )
    effective_remove_constant = (
        remove_constant_reward_groups
        if remove_constant_reward_groups is not None
        else cfg.remove_constant_reward_groups
    )
    effective_async_ahead = (
        async_steps_ahead_override
        if async_steps_ahead_override is not None
        else cfg.async_sampling_steps_ahead
    )
    effective_load_ckpt = load_checkpoint_path_override or cfg.load_checkpoint_path
    effective_wandb_project = wandb_project_override or cfg.wandb_project
    effective_wandb_name = wandb_name_override or cfg.wandb_name

    num_tasks = len(cfg.train_tasks)
    repeats = (
        max(1, (effective_max_steps * cfg.batch_size + num_tasks - 1) // num_tasks)
        if effective_max_steps is not None
        else 1
    )

    dataset_builder = ELTRLDatasetBuilder(
        train_tasks=cfg.train_tasks,
        eval_tasks=cfg.eval_tasks,
        elt_bench_root=str(cfg.elt_bench_root) if cfg.elt_bench_root else None,
        local_fixture_root=str(fixture_root) if fixture_root else None,
        destination_backend=cfg.destination.backend,
        destination_database=cfg.destination.database,
        destination_credential_path=(
            str(cfg.destination.credential_path) if cfg.destination.credential_path else None
        ),
        destination_agent_credential_path=(
            str(cfg.destination.agent_credential_path)
            if cfg.destination.agent_credential_path
            else None
        ),
        destination_role=cfg.destination.role,
        destination_warehouse=cfg.destination.warehouse,
        destination_stage1_workers=cfg.destination.stage1_workers,
        destination_local_db_root=str(local_db_root) if local_db_root else None,
        destination_options_json=json.dumps(cfg.destination.options_dict, sort_keys=True),
        sandbox_backend=cfg.sandbox.backend,
        docker_image=cfg.sandbox.docker_image,
        docker_network=cfg.sandbox.docker_network,
        sandbox_network_mode=cfg.sandbox.network_mode,
        default_command_timeout_sec=cfg.sandbox.default_command_timeout_sec,
        max_command_timeout_sec=cfg.sandbox.max_command_timeout_sec,
        max_output_chars=cfg.sandbox.max_output_chars,
        airbyte_host_url=cfg.sandbox.airbyte_host_url,
        airbyte_credential_path=(
            str(cfg.sandbox.airbyte_credential_path) if cfg.sandbox.airbyte_credential_path else None
        ),
        cleanup_workspace=cfg.sandbox.cleanup_workspace,
        cleanup_namespace=cfg.sandbox.cleanup_namespace,
        comparison_rule=cfg.grader.comparison_rule,
        replay_transformations=cfg.grader.replay_transformations,
        require_airbyte_provenance=cfg.grader.require_airbyte_provenance,
        replay_timeout_sec=cfg.grader.replay_timeout_sec,
        weight_el=cfg.grader.weight_el,
        weight_t=cfg.grader.weight_t,
        weight_t_bonus=cfg.grader.weight_t_bonus,
        weight_efficiency=cfg.grader.weight_efficiency,
        extra_col_penalty=cfg.grader.extra_col_penalty,
        model_name=effective_model,
        renderer_name=effective_renderer,
        group_size=effective_group_size,
        batch_size=cfg.batch_size,
        max_turns=effective_max_turns,
        max_trajectory_tokens=cfg.max_trajectory_tokens,
        max_generation_tokens=cfg.max_tokens,
        num_repeats=repeats,
    )

    log_dir = (log_path_override or cfg.log_path).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    kl_reference_config = (
        rl_train.KLReferenceConfig(base_model=effective_model)
        if cfg.kl_penalty_coef > 0.0
        else None
    )

    rollout_error_tolerance: bool | RolloutStrategy = (
        RetryOnFailure(
            max_retries=max(0, cfg.max_rollout_retries),
            per_rollout_timeout=max(0.0, cfg.per_rollout_timeout_sec),
        )
        if (cfg.max_rollout_retries > 0 or cfg.per_rollout_timeout_sec > 0.0)
        else False
    )

    async_config: rl_train.AsyncConfig | None = None
    if effective_async_ahead is not None:
        async_loss = "stable_reinforce" if cfg.loss_fn == "importance_sampling" else cfg.loss_fn
        async_config = rl_train.AsyncConfig(
            groups_per_batch=cfg.batch_size,
            sampling_steps_ahead=effective_async_ahead,
            loss_fn=async_loss,  # type: ignore[arg-type]
        )

    return rl_train.Config(
        learning_rate=cfg.learning_rate,
        dataset_builder=dataset_builder,
        model_name=effective_model,
        recipe_name="elt_bench_rl",
        renderer_name=effective_renderer,
        max_tokens=cfg.max_tokens,
        lora_rank=cfg.lora_rank,
        loss_fn=cfg.loss_fn,  # type: ignore[arg-type]
        temperature=cfg.temperature,
        kl_penalty_coef=cfg.kl_penalty_coef,
        kl_reference_config=kl_reference_config,
        log_path=str(log_dir),
        load_checkpoint_path=effective_load_ckpt,
        wandb_project=effective_wandb_project,
        wandb_name=effective_wandb_name,
        eval_every=cfg.eval_every,
        save_every=cfg.save_every,
        num_epochs=effective_epochs,
        max_steps=effective_max_steps,
        remove_constant_reward_groups=effective_remove_constant,
        rollout_error_tolerance=rollout_error_tolerance,
        async_config=async_config,
        # Preserve execution-derived partial rewards (REWARD.md) even when a rollout hits
        # max_turns / max_tokens instead of letting Inkling presets clamp reward to 0.0.
        termination=TerminationRewardPolicy(zero_reward_on_limit=False),
        num_groups_to_log=1,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Tinker RLVR training on ELT-Bench.")
    parser.add_argument("--config", type=Path, required=True, help="Path to recipe YAML config")
    parser.add_argument("--num-steps", type=int, default=None, help="Limit total training batches")
    parser.add_argument("--num-epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--log-path", type=Path, default=None, help="Override log output directory")
    parser.add_argument("--model", type=str, default=None, help="Override Tinker model name")
    parser.add_argument(
        "--renderer",
        type=str,
        default=None,
        help="Override renderer name (auto-detected when --model changes and --renderer is omitted)",
    )
    parser.add_argument("--max-turns", type=int, default=None, help="Override max agent turns")
    parser.add_argument("--group-size", type=int, default=None, help="Override GRPO group size")
    parser.add_argument(
        "--async-steps-ahead",
        type=int,
        default=None,
        help="Enable async RL with sampling running N steps ahead of training",
    )
    parser.add_argument(
        "--load-checkpoint-path",
        type=str,
        default=None,
        help="Initialize weights from an existing Tinker checkpoint URI",
    )
    parser.add_argument("--wandb-project", type=str, default=None, help="Optional W&B project name")
    parser.add_argument("--wandb-name", type=str, default=None, help="Optional W&B run name")
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=None,
        help="Optional local fixture root (for offline DuckDB destination)",
    )
    parser.add_argument(
        "--remove-constant-reward-groups",
        action="store_true",
        default=None,
        help="Skip GRPO groups whose trajectories all share the same reward",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s %(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_recipe_config(args.config)

    temp_fixture_dir: Path | None = None
    fixture_override = args.fixture_root
    if (
        fixture_override is None
        and cfg.local_fixture_root is None
        and cfg.elt_bench_root is None
        and cfg.destination.backend == "local_duckdb"
    ):
        temp_fixture_dir = Path(tempfile.mkdtemp(prefix="elt_rl_mini_books_"))
        fixture_override = build_mini_books_fixture(temp_fixture_dir)

    try:
        train_cfg = build_train_config(
            cfg,
            num_steps=args.num_steps,
            remove_constant_reward_groups=args.remove_constant_reward_groups,
            log_path_override=args.log_path,
            local_fixture_root_override=fixture_override,
            model_name_override=args.model,
            renderer_name_override=args.renderer,
            max_turns_override=args.max_turns,
            group_size_override=args.group_size,
            num_epochs_override=args.num_epochs,
            async_steps_ahead_override=args.async_steps_ahead,
            load_checkpoint_path_override=args.load_checkpoint_path,
            wandb_project_override=args.wandb_project,
            wandb_name_override=args.wandb_name,
        )
        asyncio.run(rl_train.main(train_cfg))
    finally:
        if temp_fixture_dir is not None:
            shutil.rmtree(temp_fixture_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
