"""Unit tests for Stage-2 comparator (sort_by_keys, rule='typed', extra-column penalties)."""

from __future__ import annotations

import pandas as pd
import pytest

from elt_bench_rl.grader.comparator import check_correctness, score_model, sort_by_keys


def test_sort_by_keys_handles_numeric_and_case_insensitive_order() -> None:
    df_a = pd.DataFrame({"ID": ["10", "2", "1"], "Name": ["b", "a", "c"]})
    df_b = pd.DataFrame({"id": ["1.0", "10.0", "2.0"], "name": ["C", "B", "A"]})
    sa = sort_by_keys(df_a, ["id"])
    sb = sort_by_keys(df_b, ["id"])
    assert list(sa["ID"]) == ["1", "2", "10"]
    assert list(sb["id"]) == ["1.0", "2.0", "10.0"]
    res = check_correctness(sa, sb, rule="typed")
    assert res["match"] is True
    assert res["extra"] == []


def test_typed_comparator_rejects_integer_off_by_one_and_nan_mismatch() -> None:
    gt = pd.DataFrame({"id": ["1", "2"], "cnt": ["100", "200"], "note": ["ok", None]})
    # 101 is within 1% of 100 (rtol=1e-2) but fails strict integer check under rule="typed"
    off_by_one = pd.DataFrame({"id": ["1", "2"], "cnt": ["101", "200"], "note": ["ok", None]})
    assert check_correctness(gt, off_by_one, rule="rtol")["match"] is True
    assert check_correctness(gt, off_by_one, rule="typed")["match"] is False

    # NaN vs value must fail
    nan_mismatch = pd.DataFrame({"id": ["1", "2"], "cnt": ["100", "200"], "note": ["ok", "extra"]})
    assert check_correctness(gt, nan_mismatch, rule="typed")["match"] is False


def test_typed_comparator_handles_large_integers_and_decimal_rounding() -> None:
    gt = pd.DataFrame({"big_id": ["9007199254740993"], "ratio": ["12.3456"]})
    wrong_last_digit = pd.DataFrame({"big_id": ["9007199254740994"], "ratio": ["12.3456"]})
    assert check_correctness(gt, wrong_last_digit, rule="typed")["match"] is False

    rounded_ok = pd.DataFrame({"big_id": ["9007199254740993"], "ratio": ["12.35"]})
    assert check_correctness(gt, rounded_ok, rule="typed")["match"] is True


def test_score_model_penalizes_extra_columns_smoothly_and_requires_full_match() -> None:
    gt = pd.DataFrame(
        {
            "author_id": ["1", "2", "3"],
            "author_name": ["Alice", "Bob", "Carol"],
            "num_books": ["2", "1", "0"],
            "avg_price": ["15.0", "20.0", "0.0"],
        }
    )

    # 1. Exact match -> 1.0
    exact = score_model("author_stats", gt, gt.copy(), keys=["author_id"])
    assert exact.exact_match is True
    assert exact.score == pytest.approx(1.0)

    # 2. Content match with 2 extra columns -> 1 / (1 + 0.1 * 2), exact_match=False
    bloated_df = gt.copy()
    bloated_df["debug_a"] = "x"
    bloated_df["debug_b"] = "y"
    bloated = score_model("author_stats", gt, bloated_df, keys=["author_id"])
    assert bloated.content_match is True
    assert bloated.exact_match is False
    assert bloated.extra_cols == ("debug_a", "debug_b")
    assert bloated.score == pytest.approx(1.0 / 1.2)

    # 3. Heavy column stuffing (20 extra cols) keeps decaying with no 0.50 flat floor
    stuffed_df = gt.copy()
    for i in range(20):
        stuffed_df[f"extra_{i}"] = "x"
    stuffed = score_model("author_stats", gt, stuffed_df, keys=["author_id"])
    assert stuffed.content_match is True
    assert stuffed.exact_match is False
    assert stuffed.score == pytest.approx(1.0 / 3.0)
    assert stuffed.score < bloated.score

    # 4. Partial column match (some columns wrong) -> 0.0 (no partial-column farming)
    partial_df = gt.copy()
    partial_df["avg_price"] = ["9.0", "9.0", "9.0"]
    res_partial = score_model("author_stats", gt, partial_df, keys=["author_id"])
    assert res_partial.content_match is False
    assert res_partial.score == pytest.approx(0.0)

    # 5. Wrong row count -> 0.0 even if prefix matches
    short_df = gt.iloc[:2].copy()
    res_short = score_model("author_stats", gt, short_df, keys=["author_id"])
    assert res_short.score == pytest.approx(0.0)
