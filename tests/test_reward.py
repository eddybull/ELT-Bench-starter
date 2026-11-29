"""Unit tests validating the exact RLVR reward hierarchy and replay/gating safeguards."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
import yaml

from elt_bench_rl.config import DestinationConfig, GraderConfig, SandboxConfig, TaskSpec
from elt_bench_rl.destinations.local import LocalDuckDBDestination
from elt_bench_rl.grader.reward import ELTGrader, compute_reward_from_scores
from elt_bench_rl.sandbox.local import LocalSubprocessSandbox


def _write_duckdb_dbt_project(
    ws: Path,
    db_path: Path,
    schema: str,
    models: dict[str, str],
) -> Path:
    elt_dir = ws / "elt"
    models_dir = elt_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (elt_dir / "dbt_project.yml").write_text(
        'name: mini_books\nversion: "1.0.0"\nconfig-version: 2\nprofile: mini_books\n'
        'model-paths: ["models"]\nmodels:\n  mini_books:\n    +materialized: table\n',
        encoding="utf-8",
    )
    profile = {
        "mini_books": {
            "target": "dev",
            "outputs": {
                "dev": {
                    "type": "duckdb",
                    "path": str(db_path),
                    "schema": schema,
                    "threads": 1,
                }
            },
        }
    }
    (elt_dir / "profiles.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    for name, sql in models.items():
        (models_dir / f"{name}.sql").write_text(sql, encoding="utf-8")
    return models_dir


def test_reward_hierarchy_matches_design_table() -> None:
    cfg = GraderConfig()

    # 1. Crash / turn-1 give-up / dummy rows -> 0.000
    r_zero = compute_reward_from_scores(
        el_table_frac=0.0,
        el_pass=False,
        model_scores=[],
        t_pass=False,
        turns=1,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_zero == pytest.approx(0.0)

    # 2. Loads 8/15 real raw tables, skips transforms -> 0.1067
    r_partial_el = compute_reward_from_scores(
        el_table_frac=8 / 15,
        el_pass=False,
        model_scores=[0.0, 0.0, 0.0],
        t_pass=False,
        turns=30,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_partial_el == pytest.approx(0.20 * (8 / 15))

    # 3. Cherry-picks Postgres only (5/15 tables) + 1/3 models -> 0.1278 (< 0.200 full EL!)
    r_cherry_pick = compute_reward_from_scores(
        el_table_frac=5 / 15,
        el_pass=False,
        model_scores=[1.0, 0.0, 0.0],
        t_pass=False,
        turns=25,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_cherry_pick == pytest.approx(0.20 * (5 / 15) + 0.55 * (5 / 15) * (1 / 3))

    # 4. Loads 15/15, skips transforms (EL camping) -> 0.200
    r_el_only = compute_reward_from_scores(
        el_table_frac=1.0,
        el_pass=True,
        model_scores=[0.0, 0.0, 0.0],
        t_pass=False,
        turns=20,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_el_only == pytest.approx(0.200)

    # 5. 15/15 + 1/3 models exact -> 0.3833
    r_one_model = compute_reward_from_scores(
        el_table_frac=1.0,
        el_pass=True,
        model_scores=[1.0, 0.0, 0.0],
        t_pass=False,
        turns=30,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_one_model == pytest.approx(0.20 + 0.55 / 3)

    # 6. 14/15 raw tables + 2/3 exact models -> 0.5289 (gives Stage-2 gradient, < 15/15 + 2/3)
    r_partial_el_two_models = compute_reward_from_scores(
        el_table_frac=14 / 15,
        el_pass=False,
        model_scores=[1.0, 1.0, 0.0],
        t_pass=False,
        turns=40,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_partial_el_two_models == pytest.approx(
        0.20 * (14 / 15) + 0.55 * (14 / 15) * (2 / 3)
    )

    # 7. 15/15 raw tables + 2/3 exact models -> 0.5667
    r_two_models = compute_reward_from_scores(
        el_table_frac=1.0,
        el_pass=True,
        model_scores=[1.0, 1.0, 0.0],
        t_pass=False,
        turns=40,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_two_models == pytest.approx(0.20 + 0.55 * (2 / 3))

    # 8. All 3 models match values with 2 extra cols (s_m = 1 / 1.2), T_pass=False -> 0.6583
    r_bloated = compute_reward_from_scores(
        el_table_frac=1.0,
        el_pass=True,
        model_scores=[1.0 / 1.2, 1.0 / 1.2, 1.0 / 1.2],
        t_pass=False,
        turns=20,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_bloated == pytest.approx(0.20 + 0.55 / 1.2)

    # 9. All 3 models match on partial EL (14/15) -> NO gamma completion bonus!
    r_partial_el_all_t = compute_reward_from_scores(
        el_table_frac=14 / 15,
        el_pass=False,
        model_scores=[1.0, 1.0, 1.0],
        t_pass=True,
        turns=50,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_partial_el_all_t == pytest.approx((0.20 + 0.55) * (14 / 15))

    # 10. 15/15 + all 3 models exact, replay failed (T_pass=False) -> 0.750
    r_replay_failed = compute_reward_from_scores(
        el_table_frac=1.0,
        el_pass=True,
        model_scores=[1.0, 1.0, 1.0],
        t_pass=False,
        turns=20,
        max_turns=100,
        submitted=True,
        config=cfg,
    )
    assert r_replay_failed == pytest.approx(0.750)

    # 11. Exact full pass -> 1.000 (independent of turns/submit since efficiency term removed)
    r_full_pass = compute_reward_from_scores(
        el_table_frac=1.0,
        el_pass=True,
        model_scores=[1.0, 1.0, 1.0],
        t_pass=True,
        turns=100,
        max_turns=100,
        submitted=False,
        config=cfg,
    )
    assert r_full_pass == pytest.approx(1.000)

    # Verify strict monotonic ordering
    assert (
        r_zero
        < r_partial_el
        < r_cherry_pick
        < r_el_only
        < r_one_model
        < r_partial_el_two_models
        < r_two_models
        < r_bloated
        < r_partial_el_all_t
        < r_replay_failed
        < r_full_pass
    )


def test_partial_replay_failure_blocks_t_pass_and_full_pass(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    tmp_path: Path,
) -> None:
    """If dbt replay exits non-zero (e.g. a broken extra model), T_pass/full_pass must stay False."""
    dest = LocalDuckDBDestination(local_dest_config)
    schema = "mini_books__r_replay_gate"
    dest.prepare_namespace(schema)
    sandbox = LocalSubprocessSandbox(local_sandbox_config)

    try:
        conn = duckdb.connect(str(dest.db_path(schema)))
        try:
            conn.execute(
                f'CREATE TABLE "{schema}"."authors" '
                "(author_id VARCHAR, author_name VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
            )
            conn.executemany(
                f'INSERT INTO "{schema}"."authors" VALUES (?, ?, ?, ?)',
                [("1", "Alice", "r1", "t1"), ("2", "Bob", "r2", "t1"), ("3", "Carol", "r3", "t1")],
            )
            conn.execute(
                f'CREATE TABLE "{schema}"."books" '
                "(book_id VARCHAR, author_id VARCHAR, title VARCHAR, pages VARCHAR, price VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
            )
            conn.executemany(
                f'INSERT INTO "{schema}"."books" VALUES (?, ?, ?, ?, ?, ?, ?)',
                [
                    ("10", "1", "Alpha", "100", "12.50", "r1", "t1"),
                    ("11", "1", "Beta", "200", "17.50", "r2", "t1"),
                    ("12", "2", "Gamma", "300", "20.00", "r3", "t1"),
                ],
            )
            conn.execute(
                f'CREATE TABLE "{schema}"."orders" '
                "(order_id VARCHAR, book_id VARCHAR, quantity VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
            )
            conn.executemany(
                f'INSERT INTO "{schema}"."orders" VALUES (?, ?, ?, ?, ?)',
                [
                    ("100", "10", "2", "r1", "t1"),
                    ("101", "10", "1", "r2", "t1"),
                    ("102", "12", "4", "r3", "t1"),
                    ("103", "11", "2", "r4", "t1"),
                ],
            )
        finally:
            conn.close()

        ws = tmp_path / "ws"
        models_dir = _write_duckdb_dbt_project(
            ws,
            dest.db_path(schema),
            schema,
            {
                "author_stats": (
                    "SELECT CAST(a.author_id AS INTEGER) AS author_id, a.author_name, "
                    "COUNT(b.book_id) AS num_books, "
                    "COALESCE(SUM(CAST(b.pages AS INTEGER)), 0) AS total_pages, "
                    "COALESCE(ROUND(AVG(CAST(b.price AS DOUBLE)), 2), 0.0) AS avg_price "
                    'FROM "{{ target.schema }}".authors a '
                    'LEFT JOIN "{{ target.schema }}".books b ON a.author_id = b.author_id '
                    "GROUP BY a.author_id, a.author_name ORDER BY author_id"
                ),
                "book_sales": (
                    "SELECT CAST(b.book_id AS INTEGER) AS book_id, b.title, "
                    "COALESCE(SUM(CAST(o.quantity AS INTEGER)), 0) AS units_sold, "
                    "COALESCE(SUM(CAST(o.quantity AS INTEGER)) * CAST(b.price AS DOUBLE), 0.0) AS revenue "
                    'FROM "{{ target.schema }}".books b '
                    'LEFT JOIN "{{ target.schema }}".orders o ON b.book_id = o.book_id '
                    "GROUP BY b.book_id, b.title, b.price ORDER BY book_id"
                ),
                # Extra broken model causes dbt replay to exit non-zero (replay_ok == False),
                # even though both target models materialize and match ground truth!
                "z_broken_model": 'SELECT * FROM "{{ target.schema }}".nonexistent_table_that_breaks_replay',
            },
        )
        sandbox.start(ws, "replay_gate")

        grader = ELTGrader(
            GraderConfig(
                replay_transformations=True,
                require_airbyte_provenance=True,
            )
        )
        grade = grader.grade(
            dest,
            sandbox,
            mini_books_task,
            schema,
            ws,
            turns=5,
            max_turns=20,
            submitted=True,
        )
        assert grade.metrics["el_pass"] == 1.0
        assert grade.metrics["replay_ok"] == 0.0
        assert grade.metrics["t_model_exact_frac"] == 1.0
        # T_pass and full_pass MUST be blocked because replay failed!
        assert grade.metrics["t_pass"] == 0.0
        assert grade.metrics["full_pass"] == 0.0
        # Gets R_EL (0.20) + R_EL * R_T (0.55), NO +0.25 completion bonus
        assert grade.reward == pytest.approx(0.75)

        # Removing the broken model restores clean replay -> T_pass and full_pass succeed
        (models_dir / "z_broken_model.sql").unlink()
        clean_grade = grader.grade(
            dest,
            sandbox,
            mini_books_task,
            schema,
            ws,
            turns=5,
            max_turns=20,
            submitted=True,
        )
        assert clean_grade.metrics["replay_ok"] == 1.0
        assert clean_grade.metrics["t_pass"] == 1.0
        assert clean_grade.metrics["full_pass"] == 1.0
        assert clean_grade.reward == pytest.approx(1.0)
    finally:
        sandbox.close()
        dest.cleanup_namespace(schema)
        dest.close()


def test_partial_stage1_gets_soft_stage2_credit_and_drops_unverified_raw_tables(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    local_sandbox_config: SandboxConfig,
    tmp_path: Path,
) -> None:
    """Partial Stage 1 (2/3 raw tables) earns scaled Stage-2 credit on verified tables only."""
    dest = LocalDuckDBDestination(local_dest_config)
    schema = "mini_books__r_partial_el"
    dest.prepare_namespace(schema)
    sandbox = LocalSubprocessSandbox(local_sandbox_config)

    try:
        conn = duckdb.connect(str(dest.db_path(schema)))
        try:
            # `authors` and `books` pass Stage 1 (valid content + Airbyte metadata)
            conn.execute(
                f'CREATE TABLE "{schema}"."authors" '
                "(author_id VARCHAR, author_name VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
            )
            conn.executemany(
                f'INSERT INTO "{schema}"."authors" VALUES (?, ?, ?, ?)',
                [("1", "Alice", "r1", "t1"), ("2", "Bob", "r2", "t1"), ("3", "Carol", "r3", "t1")],
            )
            conn.execute(
                f'CREATE TABLE "{schema}"."books" '
                "(book_id VARCHAR, author_id VARCHAR, title VARCHAR, pages VARCHAR, price VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
            )
            conn.executemany(
                f'INSERT INTO "{schema}"."books" VALUES (?, ?, ?, ?, ?, ?, ?)',
                [
                    ("10", "1", "Alpha", "100", "12.50", "r1", "t1"),
                    ("11", "1", "Beta", "200", "17.50", "r2", "t1"),
                    ("12", "2", "Gamma", "300", "20.00", "r3", "t1"),
                ],
            )
            # `orders` has real values but NO Airbyte provenance -> FAILS Stage 1!
            # Replay MUST drop this unverified raw table so `book_sales` cannot cheat off it!
            conn.execute(
                f'CREATE TABLE "{schema}"."orders" (order_id VARCHAR, book_id VARCHAR, quantity VARCHAR)'
            )
            conn.executemany(
                f'INSERT INTO "{schema}"."orders" VALUES (?, ?, ?)',
                [("100", "10", "2"), ("101", "10", "1"), ("102", "12", "4"), ("103", "11", "2")],
            )
        finally:
            conn.close()

        ws = tmp_path / "ws"
        _write_duckdb_dbt_project(
            ws,
            dest.db_path(schema),
            schema,
            {
                # `author_stats` only depends on verified `authors` + `books` -> succeeds cleanly!
                "author_stats": (
                    "SELECT CAST(a.author_id AS INTEGER) AS author_id, a.author_name, "
                    "COUNT(b.book_id) AS num_books, "
                    "COALESCE(SUM(CAST(b.pages AS INTEGER)), 0) AS total_pages, "
                    "COALESCE(ROUND(AVG(CAST(b.price AS DOUBLE)), 2), 0.0) AS avg_price "
                    'FROM "{{ target.schema }}".authors a '
                    'LEFT JOIN "{{ target.schema }}".books b ON a.author_id = b.author_id '
                    "GROUP BY a.author_id, a.author_name ORDER BY author_id"
                ),
                # `book_sales` depends on unverified `orders` -> MUST fail during replay once `orders` is dropped!
                "book_sales": (
                    "SELECT CAST(b.book_id AS INTEGER) AS book_id, b.title, "
                    "COALESCE(SUM(CAST(o.quantity AS INTEGER)), 0) AS units_sold, "
                    "COALESCE(SUM(CAST(o.quantity AS INTEGER)) * CAST(b.price AS DOUBLE), 0.0) AS revenue "
                    'FROM "{{ target.schema }}".books b '
                    'LEFT JOIN "{{ target.schema }}".orders o ON b.book_id = o.book_id '
                    "GROUP BY b.book_id, b.title, b.price ORDER BY book_id"
                ),
            },
        )
        sandbox.start(ws, "partial_el")

        grader = ELTGrader(
            GraderConfig(
                replay_transformations=True,
                require_airbyte_provenance=True,
            )
        )
        grade = grader.grade(
            dest,
            sandbox,
            mini_books_task,
            schema,
            ws,
            turns=5,
            max_turns=20,
            submitted=True,
        )
        assert grade.stage1.passed_tables == 2
        assert not grade.stage1.el_pass
        assert grade.replay is not None and "orders" in grade.replay.dropped_objects
        assert grade.models["author_stats"].exact_match
        assert not grade.models["book_sales"].exact_match
        assert grade.models["book_sales"].score == 0.0
        assert grade.metrics["full_pass"] == 0.0
        # R = 0.20 * (2/3) + 0.55 * (2/3) * (1/2) + 0 = 0.316667
        assert grade.reward == pytest.approx(0.20 * (2 / 3) + 0.55 * (2 / 3) * 0.5)
    finally:
        sandbox.close()
        dest.cleanup_namespace(schema)
        dest.close()
