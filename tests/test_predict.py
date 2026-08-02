"""Tests for src.predict — 在线预测模块."""

import tempfile

import numpy as np
import pandas as pd
import pytest

from src.predict import PredictionError, load_model, predict
from src.train import train_and_save


@pytest.fixture
def sample_data_path() -> str:
    """生成训练数据并返回路径。"""
    np.random.seed(42)
    n = 200
    data = {
        "age": np.random.randint(20, 70, n),
        "job": np.random.choice(
            ["blue-collar", "management", "technician", "admin.", "services"], n
        ),
        "marital": np.random.choice(["married", "single", "divorced"], n),
        "education": np.random.choice(
            ["basic.9y", "high.school", "university.degree", "basic.4y"], n
        ),
        "housing": np.random.choice(["yes", "no"], n),
        "loan": np.random.choice(["yes", "no"], n),
        "campaign": np.random.randint(1, 10, n),
        "pdays": np.random.choice([999, 3, 5, 10], n),
        "previous": np.random.randint(0, 5, n),
        "poutcome": np.random.choice(["nonexistent", "failure", "success"], n),
        "emp.var.rate": np.random.uniform(-3, 3, n).round(1),
        "cons.price.idx": np.random.uniform(92, 96, n).round(1),
        "cons.conf.idx": np.random.uniform(-50, -30, n).round(1),
        "euribor3m": np.random.uniform(0.5, 5, n).round(2),
        "nr.employed": np.random.uniform(4900, 5300, n).round(0),
        "y": np.random.choice(["yes", "no"], n, p=[0.3, 0.7]),
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        pd.DataFrame(data).to_csv(f, index=False)
        return f.name


@pytest.fixture
def model_bundle(sample_data_path: str) -> dict:
    """训练并返回已加载的模型 bundle。"""
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
        model_path = f.name
    train_and_save(sample_data_path, model_path)
    return load_model(model_path)


# ── load_model ────────────────────────────────────────────


def test_load_model_returns_bundle(model_bundle: dict) -> None:
    assert "pipeline" in model_bundle
    assert "encoders" in model_bundle
    assert "scaler" in model_bundle
    assert "feature_columns" in model_bundle


def test_load_model_nonexistent_raises() -> None:
    with pytest.raises(FileNotFoundError, match="模型文件未找到"):
        load_model("/nonexistent/model.joblib")


# ── predict ───────────────────────────────────────────────


class TestPredict:
    def test_returns_prediction_and_probability(self, model_bundle: dict) -> None:
        result = predict(
            {
                "age": 35,
                "job": "management",
                "marital": "married",
                "education": "university.degree",
                "housing": "yes",
                "loan": "no",
                "campaign": 2,
                "pdays": 999,
                "previous": 0,
                "poutcome": "nonexistent",
                "emp.var.rate": -1.8,
                "cons.price.idx": 93.2,
                "cons.conf.idx": -42.7,
                "euribor3m": 1.2,
                "nr.employed": 5000,
            },
            model_bundle,
        )
        assert result["prediction"] in ("会认购", "不会认购")
        assert 0 <= result["probability"] <= 1
        assert "%" in result["confidence"]

    def test_missing_feature_raises(self, model_bundle: dict) -> None:
        with pytest.raises(PredictionError, match="缺少必填特征"):
            predict({"age": 35}, model_bundle)

    def test_deterministic_prediction(self, model_bundle: dict) -> None:
        """同一输入多次预测结果一致。"""
        inputs = {
            "age": 40,
            "job": "technician",
            "marital": "single",
            "education": "high.school",
            "housing": "no",
            "loan": "no",
            "campaign": 1,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.1,
            "cons.price.idx": 94.1,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.5,
            "nr.employed": 5100,
        }
        result1 = predict(inputs, model_bundle)
        result2 = predict(inputs, model_bundle)
        assert result1["prediction"] == result2["prediction"]
        assert result1["probability"] == result2["probability"]
