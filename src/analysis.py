"""数据分析逻辑模块.

提供银行营销数据的统计摘要、订阅转化率分析、相关性矩阵等纯函数。
"""

import pandas as pd


def get_summary(df: pd.DataFrame, target_col: str = "y") -> dict:
    """返回数据总览.

    Args:
        df: 原始 DataFrame（含目标列）。
        target_col: 目标列名。

    Returns:
        dict: 包含 rows, columns, subscription_rate, dtypes。
    """
    rows, cols = df.shape
    sub_rate = 0.0
    if target_col in df.columns:
        target = df[target_col]
        if target.dtype == object or not pd.api.types.is_numeric_dtype(target):
            sub_rate = (target == "yes").mean()
        else:
            sub_rate = target.mean()

    dtypes = df.dtypes.apply(lambda x: str(x)).to_dict()

    return {
        "rows": rows,
        "columns": cols,
        "subscription_rate": round(sub_rate * 100, 2),
        "dtypes": dtypes,
    }


def get_numeric_stats(df: pd.DataFrame, column: str) -> dict:
    """返回某数值列的描述性统计.

    Args:
        df: DataFrame。
        column: 列名。

    Returns:
        dict: mean, median, std, q25, q75, min, max。
    """
    series = df[column].dropna()
    return {
        "mean": round(series.mean(), 2),
        "median": round(series.median(), 2),
        "std": round(series.std(), 2),
        "q25": round(series.quantile(0.25), 2),
        "q75": round(series.quantile(0.75), 2),
        "min": round(series.min(), 2),
        "max": round(series.max(), 2),
    }


def get_category_stats(
    df: pd.DataFrame, column: str, target_col: str = "y"
) -> pd.DataFrame:
    """返回某分类列的各分类计数及订阅转化率.

    Args:
        df: DataFrame。
        column: 分类列名。
        target_col: 目标列名。

    Returns:
        DataFrame: columns = [category, count, subscription_rate]。
    """
    if target_col not in df.columns:
        return pd.DataFrame()

    target = df[target_col]
    if target.dtype == object or not pd.api.types.is_numeric_dtype(target):
        target_binary = target.map({"yes": 1, "no": 0})
    else:
        target_binary = target

    grouped = (
        df.groupby(column)
        .agg(
            count=(column, "count"),
            subscription_rate=(
                target_col,
                lambda x, t=target_binary: t.loc[x.index].mean() * 100,
            ),
        )
        .reset_index()
    )
    grouped["subscription_rate"] = grouped["subscription_rate"].round(2)
    return grouped.sort_values("count", ascending=False)


def get_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """返回数值列的相关性矩阵.

    Args:
        df: DataFrame。

    Returns:
        相关性矩阵 DataFrame。
    """
    num_df = df.select_dtypes(include=["int64", "float64"])
    return num_df.corr()


def filter_by_conditions(
    df: pd.DataFrame,
    age_range: tuple[int, int] | None = None,
    job: str | None = None,
    marital: str | None = None,
    education: str | None = None,
) -> pd.DataFrame:
    """按条件筛选数据.

    Args:
        df: 原始 DataFrame。
        age_range: (min_age, max_age) 或 None。
        job: 职业筛选值或 None。
        marital: 婚姻状态筛选值或 None。
        education: 教育程度筛选值或 None。

    Returns:
        筛选后的 DataFrame。
    """
    result = df.copy()
    if age_range is not None:
        min_age, max_age = age_range
        if "age" in result.columns:
            result = result[(result["age"] >= min_age) & (result["age"] <= max_age)]
    if job and "job" in result.columns:
        result = result[result["job"] == job]
    if marital and "marital" in result.columns:
        result = result[result["marital"] == marital]
    if education and "education" in result.columns:
        result = result[result["education"] == education]
    return result
