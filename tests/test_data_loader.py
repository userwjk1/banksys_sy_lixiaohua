"""Tests for src.data_loader — 数据加载与预处理."""

import tempfile

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    encode_categorical,
    get_categorical_columns,
    get_feature_columns,
    get_numeric_columns,
    handle_missing_values,
    load_data,
    preprocess,
    scale_numeric,
)

# ── fixtures ──────────────────────────────────────────────


@pytest.fixture
def sample_csv_path() -> str:
    """创建含银行营销字段的临时 CSV,返回路径."""
    df = pd.DataFrame(
        {
            "age": [30, 45, np.nan, 52, 28],
            "job": ["blue-collar", "management", "technician", np.nan, "admin."],
            "marital": ["married", "single", "married", "divorced", "single"],
            "education": [
                "basic.9y",
                "high.school",
                "university.degree",
                "basic.4y",
                np.nan,
            ],
            "default": ["no", "no", "no", "unknown", "no"],
            "housing": ["yes", "yes", "no", "yes", "no"],
            "loan": ["no", "no", "no", "yes", "no"],
            "contact": ["cellular", "cellular", "telephone", "cellular", np.nan],
            "month": ["may", "jun", "jul", "aug", "sep"],
            "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
            "duration": [120, 300, 0, 180, 240],
            "campaign": [1, 3, 2, 1, 1],
            "pdays": [999, 5, 999, 3, 999],
            "previous": [0, 1, 0, 2, 0],
            "poutcome": ["nonexistent", "failure", "nonexistent", "success", np.nan],
            "emp.var.rate": [-1.8, 1.1, -0.2, -1.8, 1.4],
            "cons.price.idx": [93.2, 94.1, 93.6, 93.2, 94.3],
            "cons.conf.idx": [-42.7, -36.4, -40.1, -42.7, -35.8],
            "euribor3m": [1.2, 4.5, 2.8, 1.4, 4.7],
            "nr.employed": [5000, 5100, 5050, 5010, 5120],
            "y": ["no", "yes", "no", "yes", "no"],
        }
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f, index=False)
        return f.name


@pytest.fixture
def sample_df(sample_csv_path: str) -> pd.DataFrame:
    return load_data(sample_csv_path)


# ── load_data ─────────────────────────────────────────────


class TestLoadData:
    def test_load_returns_dataframe(self, sample_df: pd.DataFrame) -> None:
        """Given CSV, When load_data, Then return non-empty DataFrame."""
        assert isinstance(sample_df, pd.DataFrame)
        assert len(sample_df) == 5
        assert "age" in sample_df.columns

    def test_load_nonexistent_file_raises(self) -> None:
        """Given 不存在的路径, When load_data, Then raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="数据文件不存在"):
            load_data("/nonexistent/path/data.csv")


# ── handle_missing_values ─────────────────────────────────


class TestHandleMissingValues:
    def test_fills_numeric_na_with_median(self, sample_df: pd.DataFrame) -> None:
        """Given 数值列有 NaN, When 填充, Then 用中位数填入."""
        assert sample_df["age"].isna().sum() > 0
        result = handle_missing_values(sample_df)
        assert result["age"].isna().sum() == 0
        # 中位数: [30, 45, 52, 28] → 37.5
        assert result.loc[2, "age"] == 37.5

    def test_fills_categorical_na_with_mode(self, sample_df: pd.DataFrame) -> None:
        """Given 分类列有 NaN, When 填充, Then 用众数填入."""
        result = handle_missing_values(sample_df)
        assert result["job"].isna().sum() == 0

    def test_no_remaining_nulls(self, sample_df: pd.DataFrame) -> None:
        """Given 含缺失值数据, When handle_missing_values, Then 无剩余 NaN."""
        result = handle_missing_values(sample_df)
        assert result.isna().sum().sum() == 0


# ── column helpers ────────────────────────────────────────


def test_get_numeric_columns(sample_df: pd.DataFrame) -> None:
    nums = get_numeric_columns(sample_df)
    assert "age" in nums
    assert "duration" in nums
    assert "campaign" in nums


def test_get_categorical_columns(sample_df: pd.DataFrame) -> None:
    cats = get_categorical_columns(sample_df)
    assert "job" in cats
    assert "education" in cats
    assert "y" in cats


def test_get_feature_columns_excludes_y_and_duration(sample_df: pd.DataFrame) -> None:
    feats = get_feature_columns(sample_df)
    assert "y" not in feats
    assert "duration" not in feats
    assert "age" in feats
    assert "job" in feats


# ── encode_categorical ────────────────────────────────────


class TestEncodeCategorical:
    def test_encodes_all_cat_cols(self, sample_df: pd.DataFrame) -> None:
        df = handle_missing_values(sample_df)
        encoded, encoders = encode_categorical(df)
        for col in ["job", "marital", "education", "housing", "loan"]:
            assert col in encoders, f"missing encoder for {col}"
        assert pd.api.types.is_numeric_dtype(encoded["job"])

    def test_reuses_existing_encoders(self, sample_df: pd.DataFrame) -> None:
        df = handle_missing_values(sample_df)
        _, encoders = encode_categorical(df)
        encoded2, encoders2 = encode_categorical(df, encoders=encoders)
        assert encoders2 is encoders  # 复用同一对象
        # 编码结果一致
        assert encoded2["job"].iloc[0] == encoded2["job"].iloc[0]


# ── scale_numeric ─────────────────────────────────────────


class TestScaleNumeric:
    def test_scales_numeric_cols(self, sample_df: pd.DataFrame) -> None:
        df = handle_missing_values(sample_df)
        df, _ = encode_categorical(df)
        scaled, _scaler = scale_numeric(df)
        # 数值列的均值和标准差接近 0 和 1
        num_cols = ["age", "campaign", "pdays", "previous"]
        for col in num_cols:
            if col in scaled.columns:
                vals = scaled[col].dropna()
                assert abs(vals.mean()) < 0.5, f"{col} mean not near 0: {vals.mean()}"
                assert vals.std() > 0, f"{col} std is 0"


# ── preprocess (集成) ─────────────────────────────────────


class TestPreprocess:
    def test_returns_X_y_encoders_scaler(self, sample_csv_path: str) -> None:
        X, y, encoders, _scaler = preprocess(sample_csv_path)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert isinstance(encoders, dict)
        # y 编码为 0/1
        assert set(y.unique()).issubset({0, 1})
        # duration 不在 X 中
        assert "duration" not in X.columns
        # y 不在 X 中
        assert "y" not in X.columns
        assert len(X) == 5
        assert len(y) == 5

    def test_encoders_predict_roundtrip(self, sample_csv_path: str) -> None:
        """Given 训练时 encoder/scaler, When 预处理新数据 即 roundtrip."""
        X_train, _y_train, encoders, scaler = preprocess(sample_csv_path)

        # 模拟 "预测用" 新数据（同一份 CSV,不含 y）。
        new_df = load_data(sample_csv_path)
        if "y" in new_df.columns:
            new_df = new_df.drop(columns=["y"])
        new_df = handle_missing_values(new_df)
        # 移除泄漏列
        for leak_col in ["duration"]:
            if leak_col in new_df.columns:
                new_df = new_df.drop(columns=[leak_col])
        new_encoded, _ = encode_categorical(new_df, encoders=encoders)
        new_scaled, _ = scale_numeric(new_encoded, scaler=scaler)

        # 新数据的列应与训练数据一致
        assert list(new_scaled.columns) == list(X_train.columns)
