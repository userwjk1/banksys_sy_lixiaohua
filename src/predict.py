"""在线预测模块.

加载已训练的模型（含 preprocessing pipeline），对新输入的客户特征进行预测。
"""

from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import (
    encode_categorical,
    handle_missing_values,
    scale_numeric,
)


class PredictionError(Exception):
    """预测过程中的错误。"""


class ModelNotLoadedError(PredictionError):
    """模型未加载时调用预测。"""


def load_model(model_path: str | Path) -> dict:
    """加载已保存的模型 bundle.

    Args:
        model_path: joblib 文件路径。

    Returns:
        dict: 包含 pipeline, encoders, scaler, feature_columns, category_options。

    Raises:
        FileNotFoundError: 模型文件不存在。
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"模型文件未找到: {path.absolute()}。请先运行 python -m src.train"
        )
    return joblib.load(path)


def predict(
    input_data: dict,
    model_bundle: dict,
) -> dict[str, str | float]:
    """对新输入特征进行预测.

    Args:
        input_data: 特征字典,例如 {"age": 35, "job": "management", ...}。
        model_bundle: load_model() 返回的 bundle。

    Returns:
        dict:
          - prediction: "会认购" | "不会认购"
          - probability: 认购概率 (0~1 float)
          - confidence: 预测置信度 (max(prob, 1-prob) 百分比字符串)。

    Raises:
        PredictionError: 输入校验失败。
    """
    pipeline = model_bundle["pipeline"]
    encoders = model_bundle["encoders"]
    scaler = model_bundle["scaler"]
    feature_columns = model_bundle["feature_columns"]

    # 构建单行 DataFrame
    df = pd.DataFrame([input_data])

    # 校验必填字段
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise PredictionError(f"缺少必填特征: {missing}")

    # 只保留训练时的特征列
    df = df[feature_columns].copy()

    # 处理缺失值
    df = handle_missing_values(df)

    # 编码分类特征（复用训练时的 encoder）
    df, _ = encode_categorical(df, encoders=encoders)

    # 标准化（复用训练时的 scaler）
    df, _ = scale_numeric(df, scaler=scaler)

    # 预测
    proba = pipeline.predict_proba(df)[:, 1][0]
    pred_label = pipeline.predict(df)[0]

    return {
        "prediction": "会认购" if pred_label == 1 else "不会认购",
        "probability": round(float(proba), 4),
        "confidence": f"{max(proba, 1 - proba) * 100:.1f}%",
    }
