"""System and task prompt templates for ELT-Bench RLVR rollouts."""

from __future__ import annotations

from collections.abc import Callable

SYSTEM_PROMPT_TEMPLATE = """You are a data engineer skilled in databases, SQL, and building end-to-end ELT pipelines.
Your working directory is `{workspace_root}`. It contains all task specifications, schemas, documentation, and configuration files.
You are ONLY allowed to create or modify files under `{workspace_root}/elt`. All other files in `{workspace_root}` are read-only.

Your goal is to build and execute a complete two-stage ELT pipeline targeting {destination_name}:
1. Stage 1 — Data Extraction & Loading (EL): Configure and run extraction/loading of all source tables specified in `{workspace_root}/config.yaml` into {destination_name}.
2. Stage 2 — Data Transformation (T): Implement reproducible SQL transformations matching `{workspace_root}/data_model.yaml`, materialize the final tables in {destination_name}, and verify your results.

TOOL USAGE:
- `list_files` / `read_file`: inspect `{workspace_root}/config.yaml`, `{workspace_root}/data_model.yaml`, `{workspace_root}/schemas/`, and `{workspace_root}/documentation/`.
- `write_file` / `edit_file`: create or update pipeline files strictly inside `{workspace_root}/elt`.
- `bash`: execute shell commands (`terraform`, `dbt`, `python`, etc.) inside `{workspace_root}`.
- `submit`: call this tool once your pipeline is complete and verified, or if you cannot make further progress.

Always inspect execution output carefully, fix errors iteratively, and ensure all transformations are reproducible when re-run cleanly from your submitted code in `{workspace_root}/elt`.
"""

WAREHOUSE_TASK_PROMPT = """Build the end-to-end ELT pipeline for task `{task_name}` targeting {destination_name} using Airbyte Terraform and dbt.

Stage 1 — Data Extraction & Loading:
1. Inspect `{workspace_root}/config.yaml`, `{workspace_root}/documentation/`, and `{workspace_root}/elt/main.tf`. Do NOT delete the provided Terraform provider pin in `{workspace_root}/elt/main.tf`.
2. Configure the Airbyte provider, all required sources (from `config.yaml`), the {destination_name} destination (targeting the exact `database` and `schema` in `config.yaml`), and connections for every listed source table under `{workspace_root}/elt/`.
3. Run `terraform init` and `terraform apply -auto-approve -parallelism=1` in `{workspace_root}/elt`.
4. Trigger all Airbyte sync jobs via the Airbyte API (refer to `{workspace_root}/documentation/trigger_job.md`) and monitor completion with `{workspace_root}/check_job_status.py`. Fix and retry any failed sync before moving to Stage 2.

Stage 2 — Data Transformation:
1. Initialize a dbt project inside `{workspace_root}/elt` configured for the {destination_name} `database` and `schema` in `{workspace_root}/config.yaml`, removing any default example models.
2. Read `{workspace_root}/data_model.yaml` and `{workspace_root}/schemas/` carefully. Write one dbt SQL model per target table with the exact requested column names, types, aggregations, NULL handling, and tie-breaking logic.
3. Run `dbt run`, verify all target models materialize cleanly and match the specification without extra unexpected columns.
4. Note: during grading, the evaluator verifies raw source tables by content hash and re-runs your submitted dbt project cleanly after dropping transformed tables. Make sure your dbt project reproduces every target table cleanly.
5. Call `submit` with a brief summary when finished.
"""

SNOWFLAKE_TASK_PROMPT = WAREHOUSE_TASK_PROMPT

LOCAL_TASK_PROMPT = """Build the end-to-end ELT pipeline for task `{task_name}` targeting the local DuckDB warehouse using dbt (`dbt-duckdb`).

Stage 1 — Data Extraction & Loading:
1. Inspect `{workspace_root}/config.yaml`, `{workspace_root}/data_model.yaml`, and `{workspace_root}/schemas/`.
2. Run the extraction/loading loader specified in `{workspace_root}/config.yaml` (e.g., `python {workspace_root}/mock_airbyte.py --config {workspace_root}/config.yaml`) so all raw source tables are loaded into the target DuckDB schema.

Stage 2 — Data Transformation:
1. Create a dbt project inside `{workspace_root}/elt` (`dbt_project.yml` with `+materialized: table` and `profiles.yml` with `type: duckdb`, `path` and `schema` matching `local_duckdb.config` in `{workspace_root}/config.yaml`).
2. Write one dbt SQL model per target table in `{workspace_root}/elt/models/<model_name>.sql` (referencing raw tables via `{{{{ target.schema }}}}.<table>`) matching every column and requirement in `{workspace_root}/data_model.yaml` without extra unexpected columns.
3. Run `dbt run --no-send-anonymous-usage-stats --project-dir {workspace_root}/elt --profiles-dir {workspace_root}/elt` and verify all target tables materialize cleanly.
4. Note: during grading, the evaluator verifies raw source tables by content and re-runs your submitted dbt project cleanly after dropping non-raw tables.
5. Call `submit` with a brief summary when finished.
"""


def build_initial_messages(
    *,
    task_name: str,
    destination_backend: str,
    destination_display_name: str,
    workspace_root: str = "/workspace",
    prompt_adapter: Callable[[str], str] | None = None,
    task_prompt_builder: Callable[..., str] | None = None,
) -> list[dict[str, str]]:
    """Construct the system + user messages for an ELT-Bench rollout."""
    del destination_backend
    system = SYSTEM_PROMPT_TEMPLATE.format(
        workspace_root=workspace_root,
        destination_name=destination_display_name,
    )
    default_user = WAREHOUSE_TASK_PROMPT.format(
        task_name=task_name,
        workspace_root=workspace_root,
        destination_name=destination_display_name,
    )
    if task_prompt_builder is not None:
        user = task_prompt_builder(
            task_name=task_name,
            workspace_root=workspace_root,
            default_prompt=default_user,
        )
    elif prompt_adapter is not None:
        user = prompt_adapter(default_user)
    else:
        user = default_user
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
