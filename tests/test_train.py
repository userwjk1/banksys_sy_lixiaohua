"""Tests for src.train — 模型离线训练."""

import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.train import build_pipeline, evaluate_model, train_and_save


@pytest.fixture
def sample_data_path() -> str:
    """创建足够大的样本数据以支持 train/test split."""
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
def model_path() -> str:
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
        return f.name


# ── train_and_save ────────────────────────────────────────


class TestTrainAndSave:
    def test_returns_metrics_and_features(
        self, sample_data_path: str, model_path: str
    ) -> None:
        result = train_and_save(sample_data_path, model_path)
        assert "best_model_name" in result
        assert "metrics" in result
        assert "feature_columns" in result
        assert result["metrics"]["auc"] > 0.5  # 基本可区分
        assert result["metrics"]["accuracy"] > 0.6

    def test_model_file_created(self, sample_data_path: str, model_path: str) -> None:
        train_and_save(sample_data_path, model_path)
        assert Path(model_path).exists()
        assert Path(model_path).stat().st_size > 0

    def test_saved_bundle_contains_pipeline(
        self, sample_data_path: str, model_path: str
    ) -> None:
        train_and_save(sample_data_path, model_path)
        bundle = joblib.load(model_path)
        assert "pipeline" in bundle
        assert "encoders" in bundle
        assert "scaler" in bundle
        assert "feature_columns" in bundle
        assert "category_options" in bundle

    def test_model_can_predict_after_loading(
        self, sample_data_path: str, model_path: str
    ) -> None:
        train_and_save(sample_data_path, model_path)
        bundle = joblib.load(model_path)
        # 构建样本输入
        sample = pd.DataFrame(
            [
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
                }
            ]
        )
        from src.data_loader import (
            encode_categorical,
            handle_missing_values,
            scale_numeric,
        )

        df = handle_missing_values(sample)
        df, _ = encode_categorical(df, encoders=bundle["encoders"])
        df, _ = scale_numeric(df, scaler=bundle["scaler"])

        pred = bundle["pipeline"].predict(df)
        assert pred[0] in (0, 1)
        proba = bundle["pipeline"].predict_proba(df)[:, 1]
        assert 0 <= proba[0] <= 1


# ── build_pipeline ────────────────────────────────────────


def test_build_pipeline_returns_pipeline() -> None:
    from sklearn.linear_model import LogisticRegression

    pipe = build_pipeline(LogisticRegression())
    assert hasattr(pipe, "predict")
    assert hasattr(pipe, "predict_proba")


# ── evaluate_model ────────────────────────────────────────


def test_evaluate_model_returns_all_metrics() -> None:
    from sklearn.linear_model import LogisticRegression

    np.random.seed(42)
    X = pd.DataFrame({"f1": np.random.randn(100), "f2": np.random.randn(100)})
    y = pd.Series((X["f1"] + X["f2"] > 0).astype(int))

    model = LogisticRegression().fit(X, y)
    metrics = evaluate_model(model, X, y)
    for key in ["auc", "accuracy", "precision", "recall", "f1"]:
        assert key in metrics
        assert 0 <= metrics[key] <= 1
