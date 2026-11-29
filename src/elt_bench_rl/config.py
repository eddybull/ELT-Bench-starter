"""Configuration dataclasses for ELT-Bench RLVR rollouts and training.

All configuration objects are frozen, pickle-safe dataclasses (no live database
connections, Docker clients, or open file handles) so they can safely live on
``EnvGroupBuilder`` instances across worker boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass(frozen=True)
class TaskSpec:
    """Immutable specification of one ELT-Bench task (host-side metadata)."""

    task_name: str
    input_dir: Path
    expected_raw_tables: dict[str, int]
    target_models: tuple[str, ...]
    sort_keys: dict[str, tuple[str, ...]]
    ground_truth_dir: Path
    eval_sql_dir: Path | None = None
    stage1_reference_path: Path | None = None
    local_raw_reference_dir: Path | None = None


@dataclass(frozen=True)
class DestinationConfig:
    """Configuration for a pluggable warehouse backend.

    Any backend-specific YAML keys (e.g., Databricks ``http_path`` / ``hostname``,
    Redshift ``host`` / ``port`` / ``s3_bucket_name``, ``sync_delay_seconds``) are
    preserved in ``options`` so new destinations plug in without editing core config
    or training env code.
    """

    backend: str = "local_duckdb"
    database: str = "elt_rl"
    credential_path: Path | None = None
    agent_credential_path: Path | None = None
    # Common optional overrides (used by Snowflake / other adapters as applicable)
    role: str | None = None
    warehouse: str | None = None
    stage1_workers: int = 8
    # Local DuckDB root directory (None -> managed temporary directory)
    local_db_root: Path | None = None
    # Arbitrary warehouse-specific key/value options (hashable, pickle-safe)
    options: tuple[tuple[str, Any], ...] = ()

    @property
    def options_dict(self) -> dict[str, Any]:
        return dict(self.options)


@dataclass(frozen=True)
class SandboxConfig:
    """Configuration for per-rollout workspace & command execution."""

    backend: Literal["docker", "local"] = "local"
    docker_image: str = "elt-swe:offline"
    docker_network: str = "elt-docker_elt_network"
    network_mode: Literal["unrestricted", "restricted_linux"] = "unrestricted"
    default_command_timeout_sec: int = 300
    max_command_timeout_sec: int = 600
    max_output_chars: int = 12_000
    airbyte_host_url: str = "http://localhost:8000/api/public/v1"
    airbyte_credential_path: Path | None = None
    cleanup_workspace: bool = True
    cleanup_namespace: bool = True


@dataclass(frozen=True)
class GraderConfig:
    """Configuration for execution-based two-stage grading and reward calculation."""

    comparison_rule: Literal["typed", "rtol"] = "typed"
    replay_transformations: bool = True
    require_airbyte_provenance: bool = False
    replay_timeout_sec: int = 300
    # Staged reward weights (alpha + beta + gamma = 1.0)
    weight_el: float = 0.20
    weight_t: float = 0.55
    weight_t_bonus: float = 0.25
    weight_efficiency: float = 0.00
    extra_col_penalty: float = 0.10


@dataclass(frozen=True)
class RolloutRecipeConfig:
    """Top-level YAML-serializable recipe config for rollout or RL training."""

    elt_bench_root: Path | None = None
    local_fixture_root: Path | None = None
    train_tasks: tuple[str, ...] = ("books",)
    eval_tasks: tuple[str, ...] = ()
    destination: DestinationConfig = field(default_factory=DestinationConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    grader: GraderConfig = field(default_factory=GraderConfig)
    # RL / model knobs
    model_name: str = "Qwen/Qwen3-8B"
    renderer_name: str | None = None
    max_turns: int = 40
    max_tokens: int = 4096
    max_trajectory_tokens: int | None = None
    group_size: int = 2
    batch_size: int = 1
    learning_rate: float = 1e-5
    lora_rank: int = 32
    loss_fn: str = "importance_sampling"
    temperature: float = 1.0
    kl_penalty_coef: float = 0.0
    eval_every: int = 0
    save_every: int = 0
    num_epochs: int = 1
    max_steps: int | None = None
    remove_constant_reward_groups: bool = False
    max_rollout_retries: int = 2
    per_rollout_timeout_sec: float = 0.0
    async_sampling_steps_ahead: int | None = None
    load_checkpoint_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    log_path: Path = Path("runs/elt_rl")


def _opt_path(raw: Any, base_dir: Path) -> Path | None:
    if raw is None or raw == "":
        return None
    p = Path(str(raw)).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def load_recipe_config(path: str | Path) -> RolloutRecipeConfig:
    """Load a ``RolloutRecipeConfig`` from a YAML file.

    Relative paths inside the YAML file are resolved relative to the YAML file's
    parent directory (or project root when referenced via ``../``).
    """
    cfg_path = Path(path).expanduser().resolve()
    base_dir = cfg_path.parent
    with cfg_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")

    dest_raw = raw.get("destination", {}) or {}
    known_dest_keys = {
        "backend",
        "database",
        "credential_path",
        "agent_credential_path",
        "role",
        "warehouse",
        "stage1_workers",
        "local_db_root",
        "options",
    }
    extra_dest_opts: dict[str, Any] = {}
    if isinstance(dest_raw.get("options"), dict):
        extra_dest_opts.update(dest_raw["options"])
    for k, v in dest_raw.items():
        if k not in known_dest_keys:
            extra_dest_opts[str(k)] = v
    dest = DestinationConfig(
        backend=dest_raw.get("backend", "local_duckdb"),
        database=str(dest_raw.get("database", "elt_rl")),
        credential_path=_opt_path(dest_raw.get("credential_path"), base_dir),
        agent_credential_path=_opt_path(dest_raw.get("agent_credential_path"), base_dir),
        role=dest_raw.get("role"),
        warehouse=dest_raw.get("warehouse"),
        stage1_workers=int(dest_raw.get("stage1_workers", 8)),
        local_db_root=_opt_path(dest_raw.get("local_db_root"), base_dir),
        options=tuple(sorted(extra_dest_opts.items())),
    )

    sb_raw = raw.get("sandbox", {}) or {}
    sandbox = SandboxConfig(
        backend=sb_raw.get("backend", "local"),
        docker_image=str(sb_raw.get("docker_image", "elt-swe:offline")),
        docker_network=str(sb_raw.get("docker_network", "elt-docker_elt_network")),
        network_mode=sb_raw.get("network_mode", "unrestricted"),
        default_command_timeout_sec=int(sb_raw.get("default_command_timeout_sec", 300)),
        max_command_timeout_sec=int(sb_raw.get("max_command_timeout_sec", 600)),
        max_output_chars=int(sb_raw.get("max_output_chars", 12_000)),
        airbyte_host_url=str(sb_raw.get("airbyte_host_url", "http://localhost:8000/api/public/v1")),
        airbyte_credential_path=_opt_path(sb_raw.get("airbyte_credential_path"), base_dir),
        cleanup_workspace=bool(sb_raw.get("cleanup_workspace", True)),
        cleanup_namespace=bool(sb_raw.get("cleanup_namespace", True)),
    )

    gr_raw = raw.get("grader", {}) or {}
    grader = GraderConfig(
        comparison_rule=gr_raw.get("comparison_rule", "typed"),
        replay_transformations=bool(gr_raw.get("replay_transformations", True)),
        require_airbyte_provenance=bool(gr_raw.get("require_airbyte_provenance", False)),
        replay_timeout_sec=int(gr_raw.get("replay_timeout_sec", 300)),
        weight_el=float(gr_raw.get("weight_el", 0.20)),
        weight_t=float(gr_raw.get("weight_t", 0.55)),
        weight_t_bonus=float(gr_raw.get("weight_t_bonus", 0.25)),
        weight_efficiency=float(gr_raw.get("weight_efficiency", 0.00)),
        extra_col_penalty=float(gr_raw.get("extra_col_penalty", 0.10)),
    )

    log_path = _opt_path(raw.get("log_path", "runs/elt_rl"), base_dir) or Path("runs/elt_rl")

    return RolloutRecipeConfig(
        elt_bench_root=_opt_path(raw.get("elt_bench_root"), base_dir),
        local_fixture_root=_opt_path(raw.get("local_fixture_root"), base_dir),
        train_tasks=tuple(raw.get("train_tasks", ("books",))),
        eval_tasks=tuple(raw.get("eval_tasks", ())),
        destination=dest,
        sandbox=sandbox,
        grader=grader,
        model_name=str(raw.get("model_name", "Qwen/Qwen3-8B")),
        renderer_name=raw.get("renderer_name"),
        max_turns=int(raw.get("max_turns", 40)),
        max_tokens=int(raw.get("max_tokens", 4096)),
        max_trajectory_tokens=(
            int(raw["max_trajectory_tokens"])
            if raw.get("max_trajectory_tokens") is not None
            else None
        ),
        group_size=int(raw.get("group_size", 2)),
        batch_size=int(raw.get("batch_size", 1)),
        learning_rate=float(raw.get("learning_rate", 1e-5)),
        lora_rank=int(raw.get("lora_rank", 32)),
        loss_fn=str(raw.get("loss_fn", "importance_sampling")),
        temperature=float(raw.get("temperature", 1.0)),
        kl_penalty_coef=float(raw.get("kl_penalty_coef", 0.0)),
        eval_every=int(raw.get("eval_every", 0)),
        save_every=int(raw.get("save_every", 0)),
        num_epochs=int(raw.get("num_epochs", 1)),
        max_steps=int(raw["max_steps"]) if raw.get("max_steps") is not None else None,
        remove_constant_reward_groups=bool(raw.get("remove_constant_reward_groups", False)),
        max_rollout_retries=int(raw.get("max_rollout_retries", 2)),
        per_rollout_timeout_sec=float(raw.get("per_rollout_timeout_sec", 0.0)),
        async_sampling_steps_ahead=(
            int(raw["async_sampling_steps_ahead"])
            if raw.get("async_sampling_steps_ahead") is not None
            else None
        ),
        load_checkpoint_path=raw.get("load_checkpoint_path"),
        wandb_project=raw.get("wandb_project"),
        wandb_name=raw.get("wandb_name"),
        log_path=log_path,
    )
