"""数据分析交互页面 — 银行营销数据探索.

功能:
- 数据总览
- 数值列分布（直方图 + 箱线图 + 描述性统计）
- 分类列分布（柱状图 + 订阅转化率）
- 相关性热力图
- 条件筛选
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import (
    filter_by_conditions,
    get_category_stats,
    get_correlation_matrix,
    get_numeric_stats,
    get_summary,
)
from src.data_loader import (
    get_categorical_columns,
    get_numeric_columns,
    load_data,
)

# ── 缓存数据加载 ──────────────────────────────────────────


@st.cache_data
def cached_load_data(data_path: str) -> pd.DataFrame:
    return load_data(data_path)


# ── 页面入口 ──────────────────────────────────────────────

st.title("📊 数据分析")
st.markdown("交互式探索银行营销数据，查看客户特征分布与认购转化情况。")

# 数据加载
DATA_PATH = "data/bank_marketing.csv"

try:
    df = cached_load_data(DATA_PATH)
except FileNotFoundError:
    st.error(
        f"⚠️ 数据文件未找到: `{DATA_PATH}`。请将银行营销 CSV 文件放入 `data/` 目录。"
    )
    st.stop()

# ── 侧边栏筛选 ───────────────────────────────────────────

st.sidebar.header("🔍 筛选条件")

age_min = int(df["age"].min())
age_max = int(df["age"].max())
age_range = st.sidebar.slider(
    "年龄范围",
    min_value=age_min,
    max_value=age_max,
    value=(age_min, age_max),
)

job_options = ["全部"] + sorted(df["job"].dropna().unique().tolist())
job_filter = st.sidebar.selectbox("职业", job_options)

marital_options = ["全部"] + sorted(df["marital"].dropna().unique().tolist())
marital_filter = st.sidebar.selectbox("婚姻状态", marital_options)

education_options = ["全部"] + sorted(df["education"].dropna().unique().tolist())
education_filter = st.sidebar.selectbox("教育程度", education_options)

# 应用筛选
filtered_df = filter_by_conditions(
    df,
    age_range=age_range,
    job=job_filter if job_filter != "全部" else None,
    marital=marital_filter if marital_filter != "全部" else None,
    education=education_filter if education_filter != "全部" else None,
)

if st.sidebar.button("🔄 重置筛选"):
    st.rerun()

# ── Tab 1: 数据总览 ───────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 数据总览", "📈 数值分布", "📊 分类分析", "🔗 相关性"]
)

with tab1:
    st.subheader("数据概览")

    summary = get_summary(filtered_df)
    col1, col2, col3 = st.columns(3)
    col1.metric("总行数", summary["rows"])
    col2.metric("总列数", summary["columns"])
    col3.metric("认购率", f"{summary['subscription_rate']}%")

    st.subheader("原始数据预览")
    st.dataframe(filtered_df.head(100), use_container_width=True)

    st.subheader("列信息")
    dtype_df = pd.DataFrame(
        {
            "列名": list(summary["dtypes"].keys()),
            "数据类型": list(summary["dtypes"].values()),
        }
    )
    st.dataframe(dtype_df, use_container_width=True)

# ── Tab 2: 数值分布 ───────────────────────────────────────

with tab2:
    st.subheader("数值列分布分析")

    # 排除泄漏列
    num_cols = [c for c in get_numeric_columns(filtered_df) if c != "duration"]
    if not num_cols:
        st.warning("无可用数值列。")
    else:
        selected_num = st.selectbox("选择数值列", num_cols, key="num_select")

        col_left, col_right = st.columns(2)

        with col_left:
            # 直方图
            fig_hist = px.histogram(
                filtered_df,
                x=selected_num,
                nbins=30,
                title=f"{selected_num} — 分布直方图",
            )
            fig_hist.update_layout(bargap=0.1)
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_right:
            # 箱线图
            fig_box = px.box(
                filtered_df, y=selected_num, title=f"{selected_num} — 箱线图"
            )
            st.plotly_chart(fig_box, use_container_width=True)

        # 描述性统计
        st.subheader(f"{selected_num} — 描述性统计")
        stats = get_numeric_stats(filtered_df, selected_num)
        stats_cols = st.columns(7)
        for i, (label, value) in enumerate(stats.items()):
            stats_cols[i].metric(label, value)

# ── Tab 3: 分类分析 ───────────────────────────────────────

with tab3:
    st.subheader("分类列分析（含订阅转化率）")

    cat_cols = [c for c in get_categorical_columns(filtered_df) if c != "y"]
    if not cat_cols:
        st.warning("无可用分类列。")
    else:
        selected_cat = st.selectbox("选择分类列", cat_cols, key="cat_select")

        cat_stats = get_category_stats(filtered_df, selected_cat)

        col_left, col_right = st.columns(2)

        with col_left:
            # 柱状图 — 计数
            fig_bar = px.bar(
                cat_stats,
                x=selected_cat,
                y="count",
                title=f"{selected_cat} — 各类别样本数",
                color=selected_cat,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_right:
            # 柱状图 — 认购率
            fig_rate = px.bar(
                cat_stats,
                x=selected_cat,
                y="subscription_rate",
                title=f"{selected_cat} — 各类别认购率 (%)",
                color=selected_cat,
            )
            fig_rate.update_traces(marker_line_width=0)
            st.plotly_chart(fig_rate, use_container_width=True)

        st.dataframe(cat_stats, use_container_width=True)

# ── Tab 4: 相关性 ─────────────────────────────────────────

with tab4:
    st.subheader("数值特征相关性热力图")

    corr_df = get_correlation_matrix(filtered_df)
    # 排除 duration 和 y（若有）
    drop_cols = [c for c in ["duration", "y"] if c in corr_df.columns]
    corr_plot = corr_df.drop(columns=drop_cols, errors="ignore").drop(
        index=drop_cols, errors="ignore"
    )

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=corr_plot.values,
            x=corr_plot.columns.tolist(),
            y=corr_plot.index.tolist(),
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            texttemplate="%{z:.2f}",
            textfont={"size": 10},
        )
    )
    fig_heat.update_layout(height=600)
    st.plotly_chart(fig_heat, use_container_width=True)
