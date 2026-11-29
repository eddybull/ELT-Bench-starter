"""Stateless Stage-2 table comparator and per-model scoring.

Ports the deterministic sorting (``sort_by_keys``) and type-aware numeric/text
comparison (``rule="typed"`` / ``"rtol"``) from ``ELT-Bench/evaluation/eva_stage2.py``
without any disk CSV caching or ``os.chdir`` side effects, and adds smooth
extra-column decay (``1 / (1 + extra_col_penalty * e_m)``) to penalize schema
bloat / column stuffing.
"""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

import numpy as np
import pandas as pd

_INT_LITERAL = re.compile(r"[-+]?\d+(\.0*)?")


@dataclass(frozen=True)
class ModelGradeResult:
    """Structured Stage-2 grading outcome for a single target data model."""

    model: str
    status: Literal["ok", "error"]
    exact_match: bool
    content_match: bool
    score: float
    row_count_match: bool
    keys_matched: bool
    matched_cols: tuple[str, ...]
    unmatched_cols: tuple[str, ...]
    missed_cols: tuple[str, ...]
    extra_cols: tuple[str, ...]
    error: str | None = None


def normalize_frame_for_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Round-trip a DataFrame through an in-memory CSV as strings.

    Matches upstream ``eva_stage2.py``'s determinism (avoiding int-vs-float
    or ``Decimal``-vs-``str`` type discrepancies between fresh DB fetches and
    ground-truth CSVs) without touching disk.
    """
    if df.empty and len(df.columns) == 0:
        return df.copy()
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf, dtype=str, keep_default_na=True)


def _sort_series_key(col: pd.Series) -> pd.Series:
    num = pd.to_numeric(col, errors="coerce")
    n_non_null = int(col.notna().sum())
    if n_non_null > 0 and int(num.notna().sum()) == n_non_null:
        return num
    return col.astype("string").str.strip().str.lower()


def sort_by_keys(df: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Sort ``df`` by unique ``keys`` (case-insensitive) with deterministic tie-breaking."""
    if df.empty:
        return df.reset_index(drop=True)

    lower = {c.lower(): c for c in df.columns}
    resolved: list[str] = []
    for k in keys:
        actual = lower.get(k.lower())
        if actual is not None and actual not in resolved:
            resolved.append(actual)

    ordered_cols = resolved + [c for c in df.columns if c not in resolved]
    if not ordered_cols:
        return df.reset_index(drop=True)

    aux = pd.DataFrame({c: _sort_series_key(df[c]) for c in ordered_cols})
    order = aux.sort_values(by=ordered_cols, kind="mergesort", na_position="last").index
    return df.loc[order].reset_index(drop=True)


def _to_numeric_if_possible(s: pd.Series) -> pd.Series:
    coerced = pd.to_numeric(s, errors="coerce")
    if int(coerced.isna().sum()) == int(s.isna().sum()):
        return coerced
    return s


def _vectors_match_rtol(
    v1: pd.Series,
    v2: pd.Series,
    rtol: float = 1e-2,
    atol: float = 1e-9,
) -> bool:
    if len(v1) != len(v2):
        return False

    n1 = _to_numeric_if_possible(v1.reset_index(drop=True))
    n2 = _to_numeric_if_possible(v2.reset_index(drop=True))
    if pd.api.types.is_numeric_dtype(n1) and pd.api.types.is_numeric_dtype(n2):
        a = n1.to_numpy(dtype=float)
        b = n2.to_numpy(dtype=float)
        nan_match = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=False)
        return bool(np.all(nan_match | close))

    for a_val, b_val in zip(v1, v2, strict=True):
        if pd.isna(a_val) and pd.isna(b_val):
            continue
        if pd.isna(a_val) or pd.isna(b_val):
            return False
        if isinstance(a_val, str) and isinstance(b_val, str):
            if a_val.strip().lower() != b_val.strip().lower():
                return False
        elif a_val != b_val:
            return False
    return True


def _decimals(v: str) -> int:
    try:
        exp = Decimal(v.strip()).normalize().as_tuple().exponent
    except (InvalidOperation, ValueError):
        return 0
    return max(0, -exp) if isinstance(exp, int) else 0


def _column_decimals(s: pd.Series) -> int:
    clean = s.dropna().astype(str).str.strip()
    if clean.empty:
        return 0
    plain = clean.str.fullmatch(r"[-+]?\d*\.?\d*")
    frac = (
        clean[plain]
        .str.split(".", n=1)
        .str[1]
        .astype("string")
        .fillna("")
        .str.rstrip("0")
        .str.len()
    )
    max_dec = int(frac.max()) if len(frac) else 0
    for val in clean[~plain].unique():
        max_dec = max(max_dec, _decimals(str(val)))
    return max_dec


def _vectors_match_typed(
    gold: pd.Series,
    out: pd.Series,
    rtol: float = 1e-2,
    atol: float = 1e-9,
    noise: float = 1e-9,
    min_decimals: int = 1,
) -> bool:
    if len(gold) != len(out):
        return False
    gold_s = gold.reset_index(drop=True)
    out_s = out.reset_index(drop=True)
    n1 = _to_numeric_if_possible(gold_s)
    n2 = _to_numeric_if_possible(out_s)
    if not (pd.api.types.is_numeric_dtype(n1) and pd.api.types.is_numeric_dtype(n2)):
        return _vectors_match_rtol(gold_s, out_s, rtol=rtol, atol=atol)

    a = n1.to_numpy(dtype=float)
    b = n2.to_numpy(dtype=float)
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if np.any(nan_a != nan_b):
        return False
    keep = ~nan_a
    a_k, b_k = a[keep], b[keep]
    if len(a_k) == 0:
        return True
    if not np.all(np.isclose(a_k, b_k, rtol=rtol, atol=atol)):
        return False

    diff = np.abs(a_k - b_k)
    gold_decimals = _column_decimals(gold_s)
    if gold_decimals == 0:
        ok = (diff <= atol + noise * np.abs(b_k)) & (diff < 0.5)
        gs = gold_s[keep].astype(str).str.strip().to_numpy()
        os_ = out_s[keep].astype(str).str.strip().to_numpy()
        for i in np.where((np.abs(a_k) >= 2**53) | (np.abs(b_k) >= 2**53))[0]:
            if _INT_LITERAL.fullmatch(str(gs[i])) and _INT_LITERAL.fullmatch(str(os_[i])):
                ok[i] = Decimal(str(gs[i])) == Decimal(str(os_[i]))
            elif _INT_LITERAL.fullmatch(str(gs[i])):
                ok[i] = a_k[i] == b_k[i]
            else:
                ok[i] = diff[i] <= atol + noise * abs(b_k[i])
        return bool(np.all(ok))

    places = max(min(gold_decimals, _column_decimals(out_s)), min_decimals)
    return bool(np.all(diff <= 10.0 ** (-places) * 1.000001 + atol + noise * np.abs(b_k)))


def check_correctness(
    df_gt: pd.DataFrame,
    df: pd.DataFrame,
    rule: Literal["typed", "rtol"] = "typed",
) -> dict[str, Any]:
    """Compare each ground-truth column against candidate ``df`` (case-insensitive)."""
    if rule not in ("typed", "rtol"):
        raise ValueError(f"Unknown comparison rule: {rule!r}")
    vectors_match = _vectors_match_typed if rule == "typed" else _vectors_match_rtol

    matched_cols: list[str] = []
    unmatched_cols: list[str] = []
    missed_cols: list[str] = []
    df_cols_lower = {c.lower(): c for c in df.columns}
    gt_cols_lower = {c.lower() for c in df_gt.columns}

    for gold_col in df_gt.columns:
        actual_col = df_cols_lower.get(gold_col.lower())
        if actual_col is None:
            missed_cols.append(gold_col)
            continue
        if vectors_match(df_gt[gold_col], df[actual_col]):
            matched_cols.append(gold_col)
        else:
            unmatched_cols.append(gold_col)

    extra_cols = sorted(c for c in df.columns if c.lower() not in gt_cols_lower)

    return {
        "status": "ok",
        "match": (not unmatched_cols and not missed_cols),
        "matched": matched_cols,
        "unmatched": unmatched_cols,
        "missed": missed_cols,
        "extra": extra_cols,
        "rule": rule,
    }


def score_model(
    model: str,
    df_gt: pd.DataFrame,
    df_candidate: pd.DataFrame,
    keys: Sequence[str],
    *,
    rule: Literal["typed", "rtol"] = "typed",
    extra_col_penalty: float = 0.10,
    normalize: bool = True,
) -> ModelGradeResult:
    """Compute the per-model Stage-2 score ``s_m ∈ [0, 1]``.

    Rules:
      - All ground-truth columns present and matching values ->
        ``1 / (1 + extra_col_penalty * e_m)`` (``1.0`` and ``exact_match=True``
        iff ``e_m == 0``).
      - Otherwise -> ``0.0``.
    """
    gt_norm = normalize_frame_for_comparison(df_gt) if normalize else df_gt.copy()
    cand_norm = normalize_frame_for_comparison(df_candidate) if normalize else df_candidate.copy()

    gt_sorted = sort_by_keys(gt_norm, keys)
    cand_sorted = sort_by_keys(cand_norm, keys)
    res = check_correctness(gt_sorted, cand_sorted, rule=rule)

    matched = tuple(res["matched"])
    unmatched = tuple(res["unmatched"])
    missed = tuple(res["missed"])
    extra = tuple(res["extra"])
    extra_count = len(extra)
    content_match = bool(res["match"])
    row_count_match = len(cand_sorted) == len(gt_sorted)

    matched_lower = {c.lower() for c in matched}
    key_lower = {k.lower() for k in keys}
    gt_key_cols = [c for c in gt_sorted.columns if c.lower() in key_lower]
    keys_matched = bool(gt_key_cols) and all(c.lower() in matched_lower for c in gt_key_cols)

    if content_match:
        exact_match = extra_count == 0
        score = 1.0 if exact_match else (1.0 / (1.0 + extra_col_penalty * extra_count))
    else:
        exact_match = False
        score = 0.0

    return ModelGradeResult(
        model=model,
        status="ok",
        exact_match=exact_match,
        content_match=content_match,
        score=float(score),
        row_count_match=row_count_match,
        keys_matched=keys_matched,
        matched_cols=matched,
        unmatched_cols=unmatched,
        missed_cols=missed,
        extra_cols=extra,
    )
