"""Task loading utilities for official ELT-Bench repos and local test fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from elt_bench_rl.config import TaskSpec

_INPUTS_DIR_BY_DEST: dict[str, str] = {
    "snowflake": "inputs",
    "databricks": "inputs_databricks",
    "redshift": "inputs_redshift",
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _discover_target_models(ground_truth_dir: Path) -> tuple[str, ...]:
    if not ground_truth_dir.is_dir():
        raise FileNotFoundError(f"Ground-truth directory does not exist: {ground_truth_dir}")
    models = sorted(p.stem for p in ground_truth_dir.iterdir() if p.is_file() and p.suffix == ".csv")
    if not models:
        raise ValueError(f"No ground-truth CSV files found in {ground_truth_dir}")
    return tuple(models)


def _resolve_inputs_subdir(dest_key: str) -> str:
    """Resolve the ELT-Bench inputs directory name for any destination backend."""
    return _INPUTS_DIR_BY_DEST.get(dest_key, f"inputs_{dest_key}")


def load_elt_bench_task(
    elt_bench_root: str | Path,
    task_name: str,
    destination: str = "snowflake",
    *,
    inputs_dir: str | Path | None = None,
    ground_truth_root: str | Path | None = None,
) -> TaskSpec:
    """Load an official ELT-Bench task from a cloned ``ELT-Bench`` repository.

    All answer-bearing paths (``ground_truth_dir``, ``eval_sql_dir``,
    ``stage1_reference_path``) remain strictly host-side and are never copied
    into an agent sandbox.
    """
    root = Path(elt_bench_root).expanduser().resolve()
    dest_key = destination.lower()

    resolved_inputs = (
        Path(inputs_dir).expanduser().resolve()
        if inputs_dir is not None
        else root / _resolve_inputs_subdir(dest_key)
    )
    task_input_dir = resolved_inputs / task_name
    if not task_input_dir.is_dir():
        raise FileNotFoundError(
            f"Task input bundle not found: {task_input_dir}. "
            f"Run `python setup/write_config.py --destination {dest_key}` in ELT-Bench."
        )

    eval_dir = root / "evaluation"
    table_map = _read_json(eval_dir / "table.json")
    if task_name not in table_map:
        raise KeyError(f"Task {task_name!r} not found in {eval_dir / 'table.json'}")
    expected_raw_tables = {str(k): int(v) for k, v in table_map[task_name].items()}

    sort_key_map = _read_json(eval_dir / "sort_key.json")
    raw_sort_keys = sort_key_map.get(task_name, {})
    sort_keys = {str(m): tuple(str(c) for c in cols) for m, cols in raw_sort_keys.items()}

    gt_root = (
        Path(ground_truth_root).expanduser().resolve()
        if ground_truth_root is not None
        else root / "ground_truth" / f"gt_{dest_key}"
    )
    gt_task_dir = gt_root / task_name
    target_models = _discover_target_models(gt_task_dir)

    eval_sql_dir = eval_dir / "sql" / task_name
    stage1_ref = eval_dir / "stage1_reference" / f"{dest_key}.json"

    return TaskSpec(
        task_name=task_name,
        input_dir=task_input_dir,
        expected_raw_tables=expected_raw_tables,
        target_models=target_models,
        sort_keys=sort_keys,
        ground_truth_dir=gt_task_dir,
        eval_sql_dir=eval_sql_dir if eval_sql_dir.is_dir() else None,
        stage1_reference_path=stage1_ref if stage1_ref.is_file() else None,
        local_raw_reference_dir=None,
    )


def load_local_fixture_task(fixture_root: str | Path, task_name: str = "mini_books") -> TaskSpec:
    """Load a self-contained local fixture task for credential-free testing.

    Expected directory layout under ``fixture_root``::

        fixture_root/
          inputs/<task_name>/           # mounted/copied to agent workspace
          evaluation/
            table.json
            sort_key.json
            sql/<task_name>/*.sql       # optional
            raw_reference/<task_name>/*.csv
          ground_truth/<task_name>/*.csv
    """
    root = Path(fixture_root).expanduser().resolve()
    task_input_dir = root / "inputs" / task_name
    if not task_input_dir.is_dir():
        raise FileNotFoundError(f"Fixture input dir not found: {task_input_dir}")

    eval_dir = root / "evaluation"
    table_map = _read_json(eval_dir / "table.json")
    expected_raw_tables = {str(k): int(v) for k, v in table_map[task_name].items()}

    sort_key_path = eval_dir / "sort_key.json"
    raw_sort_keys = _read_json(sort_key_path).get(task_name, {}) if sort_key_path.is_file() else {}
    sort_keys = {str(m): tuple(str(c) for c in cols) for m, cols in raw_sort_keys.items()}

    gt_task_dir = root / "ground_truth" / task_name
    target_models = _discover_target_models(gt_task_dir)

    eval_sql_dir = eval_dir / "sql" / task_name
    raw_ref_dir = eval_dir / "raw_reference" / task_name

    return TaskSpec(
        task_name=task_name,
        input_dir=task_input_dir,
        expected_raw_tables=expected_raw_tables,
        target_models=target_models,
        sort_keys=sort_keys,
        ground_truth_dir=gt_task_dir,
        eval_sql_dir=eval_sql_dir if eval_sql_dir.is_dir() else None,
        stage1_reference_path=None,
        local_raw_reference_dir=raw_ref_dir if raw_ref_dir.is_dir() else None,
    )


def list_elt_bench_tasks(
    elt_bench_root: str | Path,
    destination: str = "snowflake",
) -> list[str]:
    """Return all task names that have both generated inputs and ground truth."""
    root = Path(elt_bench_root).expanduser().resolve()
    dest_key = destination.lower()
    inputs_dir = root / _resolve_inputs_subdir(dest_key)
    gt_dir = root / "ground_truth" / f"gt_{dest_key}"
    table_map = _read_json(root / "evaluation" / "table.json")
    available = [
        name
        for name in sorted(table_map)
        if (inputs_dir / name).is_dir() and (gt_dir / name).is_dir()
    ]
    return available
