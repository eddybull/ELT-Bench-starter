"""Terminal execution-based ELT-Bench grader and RLVR reward calculator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from elt_bench_rl.config import GraderConfig, TaskSpec
from elt_bench_rl.destinations.base import DestinationBackend, Stage1Report
from elt_bench_rl.grader.comparator import ModelGradeResult, score_model
from elt_bench_rl.grader.provenance import (
    AirbyteProvenanceReport,
    apply_airbyte_provenance,
    verify_airbyte_provenance,
)
from elt_bench_rl.grader.replay import ReplayResult, _ReplaySandbox, replay_transformations


@dataclass(frozen=True)
class GradeResult:
    """Complete execution-derived grading outcome and training metrics."""

    reward: float
    stage1: Stage1Report
    replay: ReplayResult | None
    models: dict[str, ModelGradeResult]
    metrics: dict[str, float]
    provenance: AirbyteProvenanceReport | None = None


def compute_reward_from_scores(
    *,
    el_table_frac: float,
    el_pass: bool,
    model_scores: list[float],
    t_pass: bool,
    turns: int = 0,
    max_turns: int = 1,
    submitted: bool = True,
    config: GraderConfig,
) -> float:
    """Compute scalar reward ``R ∈ [0, 1]`` from Stage-1 and Stage-2 outcomes.

    Soft-gated staged formula::

        R = alpha * R_EL
            + beta * R_EL * R_T
            + gamma * EL_pass * T_pass

    (Optionally adds ``weight_efficiency * full_pass * submitted * (1 - turns / max_turns)``
    if ``config.weight_efficiency > 0``.)
    """
    el_p = 1.0 if el_pass else 0.0
    t_p = 1.0 if t_pass else 0.0
    full_pass = el_p * t_p

    r_el = max(0.0, min(1.0, float(el_table_frac)))
    r_t = (sum(model_scores) / len(model_scores)) if (r_el > 0.0 and model_scores) else 0.0
    r_t = max(0.0, min(1.0, r_t))
    submitted_f = 1.0 if submitted else 0.0
    eff = max(0.0, min(1.0, 1.0 - (max(0, turns) / max(1, max_turns))))

    reward = (
        config.weight_el * r_el
        + config.weight_t * r_el * r_t
        + config.weight_t_bonus * full_pass
        + config.weight_efficiency * full_pass * submitted_f * eff
    )
    return float(max(0.0, min(1.0, reward)))


class ELTGrader:
    """Host-side, stateless, terminal execution grader for ELT-Bench rollouts."""

    def __init__(self, config: GraderConfig) -> None:
        self.config = config

    def grade(
        self,
        destination: DestinationBackend,
        sandbox: _ReplaySandbox | None,
        task: TaskSpec,
        physical_schema: str,
        host_workspace: Path,
        *,
        turns: int,
        max_turns: int,
        submitted: bool,
        sandbox_denials: int = 0,
        airbyte_host_url: str | None = None,
        airbyte_credential_path: Path | None = None,
        airbyte_provenance: AirbyteProvenanceReport | None = None,
    ) -> GradeResult:
        """Run Stage 1 -> clean dbt replay -> Stage 2 and compute ``R ∈ [0, 1]``."""
        t0 = time.perf_counter()

        # Stage 1: Content-verified extraction & loading
        stage1 = destination.check_stage1_content(
            physical_schema,
            task,
            require_airbyte_provenance=self.config.require_airbyte_provenance,
        )

        # Control-plane Airbyte provenance verification (unforgeable host API check)
        prov_report = airbyte_provenance
        if self.config.require_airbyte_provenance:
            if prov_report is None and airbyte_credential_path is not None:
                prov_report = verify_airbyte_provenance(
                    airbyte_host_url=airbyte_host_url or "http://localhost:8000/api/public/v1",
                    airbyte_credential_path=airbyte_credential_path,
                    database=destination.config.database,
                    physical_schema=physical_schema,
                )
            elif prov_report is None and destination.supports_airbyte_control_plane:
                prov_report = AirbyteProvenanceReport(
                    checked=True,
                    ok=False,
                    verified_tables=frozenset(),
                    stream_rows_synced={},
                    error=(
                        f"require_airbyte_provenance=True on {destination.name!r} "
                        "requires sandbox.airbyte_credential_path"
                    ),
                )
            if prov_report is not None:
                stage1 = apply_airbyte_provenance(
                    stage1,
                    prov_report,
                    require_provenance=True,
                )

        replay_res: ReplayResult | None = None
        model_results: dict[str, ModelGradeResult] = {}

        # Stage 2 runs whenever at least one Stage-1 raw table passed (R_EL > 0);
        # only verified raw tables are preserved across the clean replay gate.
        verified_raw_tables = [t for t, r in stage1.tables.items() if r.passed]
        if stage1.el_table_frac > 0.0 and verified_raw_tables:
            if self.config.replay_transformations:
                replay_res = replay_transformations(
                    destination=destination,
                    sandbox=sandbox,
                    task=task,
                    physical_schema=physical_schema,
                    host_workspace=host_workspace,
                    verified_raw_tables=verified_raw_tables,
                    timeout_sec=self.config.replay_timeout_sec,
                )
            else:
                replay_res = ReplayResult(
                    ok=True,
                    dropped_objects=(),
                    detail="replay disabled",
                    duration_sec=0.0,
                )

            for model in task.target_models:
                model_results[model] = self._grade_one_model(
                    destination=destination,
                    task=task,
                    physical_schema=physical_schema,
                    model=model,
                )

        t_scores = [res.score for res in model_results.values()]
        t_exact_count = sum(1 for res in model_results.values() if res.exact_match)
        n_models = len(task.target_models)
        replay_ok = bool(replay_res is not None and replay_res.ok)
        t_pass = (
            stage1.el_table_frac > 0.0
            and replay_ok
            and n_models > 0
            and (t_exact_count == n_models)
        )
        t_score_mean = (
            (sum(t_scores) / n_models) if (stage1.el_table_frac > 0.0 and n_models > 0) else 0.0
        )
        extra_cols_total = sum(len(res.extra_cols) for res in model_results.values())

        reward = compute_reward_from_scores(
            el_table_frac=stage1.el_table_frac,
            el_pass=stage1.el_pass,
            model_scores=t_scores,
            t_pass=t_pass,
            turns=turns,
            max_turns=max_turns,
            submitted=submitted,
            config=self.config,
        )

        elapsed = time.perf_counter() - t0
        full_pass = stage1.el_pass and t_pass
        metrics: dict[str, float] = {
            "reward": reward,
            "el_pass": 1.0 if stage1.el_pass else 0.0,
            "el_table_frac": stage1.el_table_frac,
            "airbyte_provenance_checked": (
                1.0 if (prov_report is not None and prov_report.checked) else 0.0
            ),
            "airbyte_provenance_ok": (
                1.0 if (prov_report is not None and prov_report.ok) else 0.0
            ),
            "replay_ok": 1.0 if replay_ok else 0.0,
            "t_pass": 1.0 if t_pass else 0.0,
            "t_model_exact_frac": (t_exact_count / n_models) if n_models > 0 else 0.0,
            "t_score": t_score_mean,
            "extra_cols_total": float(extra_cols_total),
            "full_pass": 1.0 if full_pass else 0.0,
            "submitted": 1.0 if submitted else 0.0,
            "turns": float(turns),
            "sandbox_denials": float(sandbox_denials),
            "grading_seconds": round(elapsed, 4),
        }

        return GradeResult(
            reward=reward,
            stage1=stage1,
            replay=replay_res,
            models=model_results,
            metrics=metrics,
            provenance=prov_report,
        )

    def _grade_one_model(
        self,
        *,
        destination: DestinationBackend,
        task: TaskSpec,
        physical_schema: str,
        model: str,
    ) -> ModelGradeResult:
        gt_csv = task.ground_truth_dir / f"{model}.csv"
        try:
            df_gt = pd.read_csv(gt_csv, dtype=str, keep_default_na=True)
            sql_path = (task.eval_sql_dir / f"{model}.sql") if task.eval_sql_dir else None
            if sql_path is not None and sql_path.is_file():
                query = sql_path.read_text(encoding="utf-8")
                df_cand = destination.query_evaluation_sql(
                    sql=query,
                    logical_schema=task.task_name,
                    physical_schema=physical_schema,
                )
            else:
                df_cand = destination.fetch_table(physical_schema, model)

            return score_model(
                model=model,
                df_gt=df_gt,
                df_candidate=df_cand,
                keys=task.sort_keys.get(model, ()),
                rule=self.config.comparison_rule,
                extra_col_penalty=self.config.extra_col_penalty,
                normalize=True,
            )
        except Exception as exc:
            return ModelGradeResult(
                model=model,
                status="error",
                exact_match=False,
                content_match=False,
                score=0.0,
                row_count_match=False,
                keys_matched=False,
                matched_cols=(),
                unmatched_cols=(),
                missed_cols=(),
                extra_cols=(),
                error=str(exc)[:500],
            )


def summarize_grade_result(result: GradeResult) -> dict[str, Any]:
    """Serialize a ``GradeResult`` to a JSON-friendly diagnostic dict."""
    return {
        "reward": result.reward,
        "metrics": result.metrics,
        "stage1": {
            "passed_tables": result.stage1.passed_tables,
            "total_tables": result.stage1.total_tables,
            "el_pass": result.stage1.el_pass,
            "tables": {
                name: {
                    "status": r.status,
                    "reference_rows": r.reference_rows,
                    "run_rows": r.run_rows,
                    "has_airbyte_provenance": r.has_airbyte_provenance,
                    "error": r.error,
                }
                for name, r in result.stage1.tables.items()
            },
        },
        "provenance": (
            {
                "checked": result.provenance.checked,
                "ok": result.provenance.ok,
                "verified_tables": sorted(result.provenance.verified_tables),
                "verified_by_stream_stats": sorted(result.provenance.verified_by_stream_stats),
                "matched_connection_ids": list(result.provenance.matched_connection_ids),
                "succeeded_job_ids": list(result.provenance.succeeded_job_ids),
                "error": result.provenance.error,
            }
            if result.provenance is not None
            else None
        ),
        "replay": (
            {
                "ok": result.replay.ok,
                "dropped_objects": list(result.replay.dropped_objects),
                "detail": result.replay.detail,
                "duration_sec": round(result.replay.duration_sec, 4),
            }
            if result.replay is not None
            else None
        ),
        "models": {
            name: {
                "status": m.status,
                "exact_match": m.exact_match,
                "content_match": m.content_match,
                "score": m.score,
                "matched_cols": list(m.matched_cols),
                "unmatched_cols": list(m.unmatched_cols),
                "missed_cols": list(m.missed_cols),
                "extra_cols": list(m.extra_cols),
                "error": m.error,
            }
            for name, m in result.models.items()
        },
    }
