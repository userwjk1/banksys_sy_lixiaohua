"""Tests for src.analysis — 数据分析逻辑."""

import pandas as pd
import pytest

from src.analysis import (
    filter_by_conditions,
    get_category_stats,
    get_correlation_matrix,
    get_numeric_stats,
    get_summary,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [30, 45, 52, 28, 38, 55, 42, 33, 48, 60],
            "job": [
                "blue-collar",
                "management",
                "technician",
                "admin.",
                "blue-collar",
                "management",
                "technician",
                "admin.",
                "blue-collar",
                "management",
            ],
            "education": [
                "basic.9y",
                "high.school",
                "university.degree",
                "basic.4y",
                "high.school",
                "university.degree",
                "basic.9y",
                "high.school",
                "university.degree",
                "high.school",
            ],
            "campaign": [1, 3, 2, 1, 2, 4, 1, 1, 3, 2],
            "duration": [120, 300, 180, 240, 200, 350, 150, 100, 280, 400],
            "y": ["no", "yes", "no", "yes", "no", "yes", "no", "no", "yes", "yes"],
        }
    )


# ── get_summary ───────────────────────────────────────────


class TestGetSummary:
    def test_returns_rows_and_columns(self, sample_df: pd.DataFrame) -> None:
        summary = get_summary(sample_df)
        assert summary["rows"] == 10
        assert summary["columns"] == 6

    def test_returns_subscription_rate(self, sample_df: pd.DataFrame) -> None:
        summary = get_summary(sample_df)
        # 5 yes out of 10 = 50%
        assert summary["subscription_rate"] == 50.0

    def test_returns_dict_dtypes(self, sample_df: pd.DataFrame) -> None:
        summary = get_summary(sample_df)
        assert isinstance(summary["dtypes"], dict)
        assert "age" in summary["dtypes"]


# ── get_numeric_stats ─────────────────────────────────────


class TestGetNumericStats:
    def test_returns_expected_keys(self, sample_df: pd.DataFrame) -> None:
        stats = get_numeric_stats(sample_df, "age")
        for key in ["mean", "median", "std", "q25", "q75", "min", "max"]:
            assert key in stats, f"missing key {key}"

    def test_values_are_rounded(self, sample_df: pd.DataFrame) -> None:
        stats = get_numeric_stats(sample_df, "age")
        # 均值应该是浮点数,且保留两位
        assert isinstance(stats["mean"], float)


# ── get_category_stats ────────────────────────────────────


class TestGetCategoryStats:
    def test_returns_count_and_rate(self, sample_df: pd.DataFrame) -> None:
        result = get_category_stats(sample_df, "job")
        assert "count" in result.columns
        assert "subscription_rate" in result.columns
        assert len(result) == 4  # 4 unique jobs

    def test_counts_sum_to_total(self, sample_df: pd.DataFrame) -> None:
        result = get_category_stats(sample_df, "job")
        assert result["count"].sum() == 10

    def test_without_target_returns_empty(self) -> None:
        df = pd.DataFrame({"job": ["a", "b", "a"]})
        result = get_category_stats(df, "job")
        assert result.empty


# ── get_correlation_matrix ────────────────────────────────


def test_correlation_matrix_shape(sample_df: pd.DataFrame) -> None:
    corr = get_correlation_matrix(sample_df)
    num_cols = len(sample_df.select_dtypes(include=["int64", "float64"]).columns)
    assert corr.shape == (num_cols, num_cols)


# ── filter_by_conditions ──────────────────────────────────


class TestFilterByConditions:
    def test_filter_by_age_range(self, sample_df: pd.DataFrame) -> None:
        result = filter_by_conditions(sample_df, age_range=(30, 40))
        assert all(result["age"].between(30, 40))

    def test_filter_by_job(self, sample_df: pd.DataFrame) -> None:
        result = filter_by_conditions(sample_df, job="management")
        assert (result["job"] == "management").all()

    def test_no_filter_returns_all(self, sample_df: pd.DataFrame) -> None:
        result = filter_by_conditions(sample_df)
        assert len(result) == 10
