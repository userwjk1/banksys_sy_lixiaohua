"""banksys_sy_lixiaohua — 银行营销数据交互分析与在线预测系统.

Streamlit 多页面入口。
"""

import streamlit as st

st.set_page_config(
    page_title="银行营销分析系统",
    page_icon=":bank:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Streamlit 主入口 — 首页导航。"""
    st.title("🏦 银行营销数据分析与预测系统")

    st.markdown("""
    ### 功能导航

    | 页面 | 说明 |
    |------|------|
    | 📊 **数据分析** | 交互式探索银行营销数据,查看客户特征分布与认购转化 |
    | 🔮 **在线预测** | 基于机器学习模型,输入客户特征,预测是否会认购定期存款 |

    **使用方法**: 点击左侧边栏导航,选择对应功能页面。
    """)

    st.info("👈 请从左侧边栏选择功能页面开始使用。", icon="ℹ️")


if __name__ == "__main__":
    main()
