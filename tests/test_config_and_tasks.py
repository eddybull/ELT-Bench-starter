"""Tests for YAML recipe config loading, train config assembly, and ELT-Bench task loading."""

from __future__ import annotations

from pathlib import Path

from elt_bench_rl.config import (
    DestinationConfig,
    GraderConfig,
    RolloutRecipeConfig,
    SandboxConfig,
    load_recipe_config,
)
from elt_bench_rl.env import ELTRLDatasetBuilder
from elt_bench_rl.fixtures import build_mini_books_fixture
from elt_bench_rl.tasks import load_elt_bench_task
from elt_bench_rl.train import build_train_config

REPO_ROOT = Path(__file__).resolve().parents[1]
ELT_BENCH_ROOT = REPO_ROOT / "ELT-Bench"


def test_recipe_configs_parse_cleanly(mini_books_root: Path, tmp_path: Path) -> None:
    local_cfg = load_recipe_config(REPO_ROOT / "configs" / "local_mock.yaml")
    assert local_cfg.destination.backend == "local_duckdb"
    assert local_cfg.sandbox.backend == "local"

    sf_cfg = load_recipe_config(REPO_ROOT / "configs" / "snowflake_books.yaml")
    assert sf_cfg.destination.backend == "snowflake"
    assert sf_cfg.sandbox.backend == "docker"
    assert sf_cfg.max_turns == 100
    assert sf_cfg.max_trajectory_tokens == 32000
    assert "books" in sf_cfg.train_tasks

    dbx_cfg = load_recipe_config(REPO_ROOT / "configs" / "databricks_books.yaml")
    assert dbx_cfg.destination.backend == "databricks"
    assert dbx_cfg.sandbox.backend == "docker"
    assert dbx_cfg.max_turns == 100
    assert "books" in dbx_cfg.train_tasks

    rs_cfg = load_recipe_config(REPO_ROOT / "configs" / "redshift_books.yaml")
    assert rs_cfg.destination.backend == "redshift"
    assert rs_cfg.sandbox.backend == "docker"
    assert rs_cfg.max_turns == 100
    assert "books" in rs_cfg.train_tasks

    smoke_cfg = load_recipe_config(REPO_ROOT / "configs" / "tinker_rl_smoke.yaml")
    assert smoke_cfg.max_trajectory_tokens == 16000
    assert smoke_cfg.max_turns == 12
    train_cfg = build_train_config(
        smoke_cfg,
        num_steps=1,
        log_path_override=tmp_path / "logs",
        local_fixture_root_override=mini_books_root,
    )
    assert train_cfg.recipe_name == "elt_bench_rl"
    assert train_cfg.model_name == smoke_cfg.model_name
    assert train_cfg.max_steps == 1
    assert train_cfg.termination is not None
    assert train_cfg.termination.zero_reward_on_limit is False


def test_build_train_config_propagates_all_destination_sandbox_and_grader_fields(
    tmp_path: Path,
) -> None:
    agent_cred = tmp_path / "agent_sf_credential.json"
    agent_cred.write_text("{}", encoding="utf-8")
    duckdb_root = tmp_path / "duckdb_root"
    recipe = RolloutRecipeConfig(
        elt_bench_root=tmp_path,
        train_tasks=("books", "music", "movies"),
        destination=DestinationConfig(
            backend="snowflake",
            database="custom_db",
            agent_credential_path=agent_cred,
            role="CUSTOM_ROLE",
            warehouse="CUSTOM_WH",
            stage1_workers=4,
            options=(("http_path", "/sql/1.0/warehouses/demo"), ("sync_delay_seconds", 5)),
        ),
        sandbox=SandboxConfig(
            backend="docker",
            default_command_timeout_sec=120,
            max_command_timeout_sec=480,
            max_output_chars=9000,
            cleanup_workspace=False,
            cleanup_namespace=False,
        ),
        grader=GraderConfig(
            comparison_rule="rtol",
            replay_transformations=False,
            require_airbyte_provenance=True,
            replay_timeout_sec=180,
            weight_el=0.25,
            weight_t=0.50,
            weight_t_bonus=0.25,
            weight_efficiency=0.0,
            extra_col_penalty=0.20,
        ),
        model_name="Qwen/Qwen3-8B",
        renderer_name="qwen3_disable_thinking",
        max_tokens=1536,
        max_trajectory_tokens=48000,
        loss_fn="ppo",
        temperature=0.8,
        kl_penalty_coef=0.02,
        eval_every=5,
        save_every=10,
    )
    train_cfg = build_train_config(
        recipe,
        num_steps=2,
        log_path_override=tmp_path / "logs",
        local_db_root_override=duckdb_root,
        model_name_override="thinkingmachines/Inkling-2-Mini:peft:65536:free",
        max_turns_override=15,
        group_size_override=4,
    )
    assert train_cfg.max_steps == 2
    assert train_cfg.model_name == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    # Renderer auto-clears when model overrides the YAML model_name
    assert train_cfg.renderer_name is None
    assert train_cfg.loss_fn == "ppo"
    assert train_cfg.temperature == 0.8
    assert train_cfg.kl_penalty_coef == 0.02
    assert train_cfg.kl_reference_config is not None
    assert (
        train_cfg.kl_reference_config.base_model
        == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    )
    assert train_cfg.eval_every == 5
    assert train_cfg.save_every == 10
    assert train_cfg.termination is not None
    assert train_cfg.termination.zero_reward_on_limit is False
    # Verify effective_termination() does NOT clamp rewards even for Inkling models
    assert train_cfg.effective_termination() is not None
    assert train_cfg.effective_termination().zero_reward_on_limit is False  # type: ignore[union-attr]

    builder = train_cfg.dataset_builder
    assert isinstance(builder, ELTRLDatasetBuilder)
    assert builder.max_trajectory_tokens == 48000
    assert builder.max_generation_tokens == 1536
    assert builder.max_turns == 15
    assert builder.group_size == 4
    assert builder.renderer_name is None
    dest_cfg, sb_cfg, gr_cfg = builder._build_configs()
    assert dest_cfg.agent_credential_path == agent_cred.resolve()
    assert dest_cfg.local_db_root == duckdb_root.resolve()
    assert dest_cfg.role == "CUSTOM_ROLE"
    assert dest_cfg.warehouse == "CUSTOM_WH"
    assert dest_cfg.stage1_workers == 4
    assert dest_cfg.options_dict == {
        "http_path": "/sql/1.0/warehouses/demo",
        "sync_delay_seconds": 5,
    }
    assert sb_cfg.default_command_timeout_sec == 120
    assert sb_cfg.max_command_timeout_sec == 480
    assert sb_cfg.max_output_chars == 9000
    assert sb_cfg.cleanup_workspace is False
    assert sb_cfg.cleanup_namespace is False
    assert gr_cfg.comparison_rule == "rtol"
    assert gr_cfg.replay_transformations is False
    assert gr_cfg.require_airbyte_provenance is True
    assert gr_cfg.replay_timeout_sec == 180
    assert gr_cfg.weight_el == 0.25
    assert gr_cfg.weight_t == 0.50
    assert gr_cfg.extra_col_penalty == 0.20


def test_build_mini_books_fixture_helper_is_self_contained(tmp_path: Path) -> None:
    root = build_mini_books_fixture(tmp_path / "fixture")
    assert (root / "inputs" / "mini_books" / "config.yaml").is_file()
    assert (root / "inputs" / "mini_books" / "mock_airbyte.py").is_file()
    assert (root / "ground_truth" / "mini_books" / "author_stats.csv").is_file()
    assert (root / "ground_truth" / "mini_books" / "book_sales.csv").is_file()


def test_load_official_books_task_metadata_when_present() -> None:
    if not (ELT_BENCH_ROOT / "inputs" / "books").is_dir():
        return
    task = load_elt_bench_task(ELT_BENCH_ROOT, "books", destination="snowflake")
    assert task.task_name == "books"
    assert len(task.expected_raw_tables) == 15
    assert set(task.target_models) == {"authors", "customers", "publishers"}
    assert task.stage1_reference_path is not None and task.stage1_reference_path.is_file()
    assert task.eval_sql_dir is not None and task.eval_sql_dir.is_dir()
