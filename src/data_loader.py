"""数据加载与预处理模块.

加载银行营销 CSV 数据,处理缺失值、编码分类特征,输出干净的特征矩阵与目标变量。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 训练时不可使用的特征（事后信息,会导致数据泄漏）
LEAKAGE_COLUMNS = ["duration"]


def load_data(data_path: str | Path) -> pd.DataFrame:
    """从 CSV 文件加载原始数据.

    Args:
        data_path: CSV 文件路径。

    Returns:
        加载的 DataFrame。

    Raises:
        FileNotFoundError: 文件不存在时抛出。
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path.absolute()}")
    return pd.read_csv(path)


def get_numeric_columns(df: pd.DataFrame) -> list[str]:
    """返回 DataFrame 中的数值列名列表。"""
    return df.select_dtypes(include=["int64", "float64"]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> list[str]:
    """返回 DataFrame 中的分类列名列表（object/category 类型）。"""
    return df.select_dtypes(include=["object", "category", "string"]).columns.tolist()


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """处理缺失值.

    - 数值列用中位数填充。
    - 分类列用众数填充。
    - 记录每列填充的数量到日志。

    Args:
        df: 含缺失值的 DataFrame。

    Returns:
        无缺失值的 DataFrame（副本）。
    """
    df = df.copy()
    total_filled = 0

    for col in df.columns:
        if df[col].isna().sum() == 0:
            continue
        count = df[col].isna().sum()
        if col in get_numeric_columns(df):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(
                df[col].mode()[0] if not df[col].mode().empty else "unknown"
            )
        total_filled += count

    if total_filled > 0:
        import logging

        logging.getLogger(__name__).info(
            "filled %d missing values across columns", total_filled
        )

    return df


def _encode_target(y: pd.Series) -> pd.Series:
    """将目标列 yes/no 编码为 1/0."""
    return y.map({"yes": 1, "no": 0})


def get_feature_columns(
    df: pd.DataFrame, exclude: list[str] | None = None
) -> list[str]:
    """返回可用作训练特征的列名列表.

    Args:
        df: 数据 DataFrame。
        exclude: 需排除的列名列表。默认排除 LEAKAGE_COLUMNS 和目标列 'y'。

    Returns:
        特征列名列表。
    """
    if exclude is None:
        exclude = list(LEAKAGE_COLUMNS)

    # 排除目标列
    if "y" in df.columns:
        exclude = list(exclude) + ["y"]

    return [c for c in df.columns if c not in exclude]


def encode_categorical(
    df: pd.DataFrame, encoders: dict[str, LabelEncoder] | None = None
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """对分类列做 Label Encoding.

    Args:
        df: 输入 DataFrame。
        encoders: 已有的 encoder 字典（预测时复用训练时的 encoder）。
                  传 None 则创建新的 encoder。

    Returns:
        (编码后的 DataFrame, encoder 字典)。
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    cat_cols = get_categorical_columns(df)
    for col in cat_cols:
        if col == "y":
            continue  # 目标列单独处理
        if col in LEAKAGE_COLUMNS:
            continue
        if col in encoders:
            le = encoders[col]
            # 处理预测时可能出现的未见过的类别
            known = set(le.classes_)
            series = df[col].apply(
                lambda x, known=known: x if x in known else "unknown"
            )
            if "unknown" not in known:
                le.classes_ = np.array(list(le.classes_) + ["unknown"])
            df[col] = le.transform(series.astype(str))
        else:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    return df, encoders


def scale_numeric(
    df: pd.DataFrame, scaler: StandardScaler | None = None
) -> tuple[pd.DataFrame, StandardScaler]:
    """对数值列做标准化.

    Args:
        df: 输入 DataFrame（仅数值列会被处理）。
        scaler: 已有的 scaler（预测时复用）。传 None 则创建新的。

    Returns:
        (缩放后的 DataFrame 副本, scaler)。
    """
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()

    num_cols = [
        c for c in get_numeric_columns(df) if c not in LEAKAGE_COLUMNS and c != "y"
    ]
    if not num_cols:
        return df, scaler

    if hasattr(scaler, "mean_"):
        # 已拟合的 scaler（预测时复用）
        arr = scaler.transform(df[num_cols])
    else:
        # 新 scaler（训练时）
        arr = scaler.fit_transform(df[num_cols])
    df[num_cols] = arr
    return df, scaler


def preprocess(
    data_path: str | Path,
    exclude: list[str] | None = None,
    encoders: dict[str, LabelEncoder] | None = None,
    scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict[str, LabelEncoder], StandardScaler]:
    """完整的数据预处理流水线.

    1. 加载 CSV
    2. 处理缺失值
    3. 编码目标列
    4. 编码分类特征
    5. 标准化数值特征

    Args:
        data_path: CSV 文件路径。
        exclude: 需排除的特征列。
        encoders: 预测时传入已有的 encoder。
        scaler: 预测时传入已有的 scaler。

    Returns:
        (特征矩阵 X, 目标列 y, encoder 字典, scaler)。
    """
    df = load_data(data_path)
    df = handle_missing_values(df)

    # 编码目标列
    y = None
    if "y" in df.columns:
        y = _encode_target(df["y"])
        df = df.drop(columns=["y"])

    # 移除泄漏列
    for leak_col in LEAKAGE_COLUMNS:
        if leak_col in df.columns:
            df = df.drop(columns=[leak_col])

    # 编码分类特征
    df, encoders = encode_categorical(df, encoders)

    # 标准化数值列
    df, scaler = scale_numeric(df, scaler)

    return df, y, encoders, scaler
