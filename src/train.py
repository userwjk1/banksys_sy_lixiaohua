"""模型离线训练模块.

基于预处理后的数据训练二分类模型（LogisticRegression / RandomForestClassifier），
选择 AUC 更优的模型保存为 joblib 文件。

用法:
    python -m src.train --data-path data/bank_marketing.csv --model-path models/model.joblib
"""

import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import (
    LEAKAGE_COLUMNS,
    encode_categorical,
    handle_missing_values,
    load_data,
    scale_numeric,
)

logger = logging.getLogger(__name__)


def build_pipeline(model) -> Pipeline:
    """构建 sklearn Pipeline: 预处理已在外部完成,此 pipeline 仅封装模型.

    Args:
        model: sklearn 分类器实例（已支持 predict_proba）。

    Returns:
        sklearn Pipeline。
    """
    return Pipeline([("model", model)])


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """评估模型性能.

    Args:
        model: 已训练的 sklearn 模型。
        X_test: 测试集特征。
        y_test: 测试集标签。

    Returns:
        dict: 包含 auc, accuracy, precision, recall, f1。
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "auc": round(roc_auc_score(y_test, y_proba), 4),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
    }


def train_and_save(
    data_path: str | Path,
    model_path: str | Path,
    random_state: int = 42,
) -> dict:
    """离线训练入口:加载数据 → 预处理 → 训练多模型 → 选最优 → 保存。

    Args:
        data_path: CSV 数据路径。
        model_path: 模型保存路径。
        random_state: 随机种子。

    Returns:
        dict: 包含 best_model_name, metrics, feature_columns。
    """
    logger.info("loading data from %s", data_path)
    df = load_data(data_path)

    # 预处理
    df = handle_missing_values(df)

    # 保存原始分类列（需求:供预测页面提取选项）
    raw_df = df.copy()

    # 提取目标列
    y = df["y"].map({"yes": 1, "no": 0})
    df = df.drop(columns=["y"])

    # 移除泄漏列
    for leak_col in LEAKAGE_COLUMNS:
        if leak_col in df.columns:
            df = df.drop(columns=[leak_col])

    # 记录特征列
    feature_columns = df.columns.tolist()

    # 编码 + 标准化
    df, encoders = encode_categorical(df)
    df, scaler = scale_numeric(df)

    X = df

    # 划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # 候选模型
    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, random_state=random_state
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, max_depth=15, random_state=random_state, n_jobs=-1
        ),
    }

    best_model = None
    best_auc = -1
    best_name = ""
    all_metrics = {}

    for name, clf in candidates.items():
        logger.info("training %s ...", name)
        clf.fit(X_train, y_train)
        metrics = evaluate_model(clf, X_test, y_test)
        all_metrics[name] = metrics
        logger.info("%s metrics: %s", name, metrics)

        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            best_model = clf
            best_name = name

    # 保存最佳模型（连同 encoder/scaler/元数据）
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": best_model,
        "encoders": encoders,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "metrics": all_metrics[best_name],
        "model_name": best_name,
        # 保存分类列的原始类别列表供预测页面使用
        "category_options": _extract_category_options(raw_df),
    }
    joblib.dump(bundle, path)
    logger.info("saved best model (%s) to %s", best_name, path)

    return {
        "best_model_name": best_name,
        "metrics": all_metrics[best_name],
        "all_metrics": all_metrics,
        "feature_columns": feature_columns,
    }


def _extract_category_options(df: pd.DataFrame) -> dict[str, list[str]]:
    """从原始 DataFrame 中提取分类列的唯一切取值列表（供预测表单使用）。

    Args:
        df: 原始 DataFrame（编码前）。

    Returns:
        dict: {列名: [选项列表]}。
    """
    options = {}
    # 排除的列
    skip = {"y", "duration"}
    for col in df.columns:
        if col in skip:
            continue
        if df[col].dtype == object:
            options[col] = sorted(df[col].dropna().unique().tolist())
    return options


# ── CLI ───────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="银行营销模型离线训练")
    parser.add_argument(
        "--data-path",
        default="data/bank_marketing.csv",
        help="CSV 数据路径",
    )
    parser.add_argument(
        "--model-path",
        default="models/model.joblib",
        help="模型保存路径",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    result = train_and_save(args.data_path, args.model_path)

    print(f"\n✅ 最佳模型: {result['best_model_name']}")
    print(f"   AUC:      {result['metrics']['auc']}")
    print(f"   Accuracy: {result['metrics']['accuracy']}")
    print(f"   Precision:{result['metrics']['precision']}")
    print(f"   Recall:   {result['metrics']['recall']}")
    print(f"   F1:       {result['metrics']['f1']}")
    print(f"   模型已保存至: {args.model_path}")


if __name__ == "__main__":
    main()
