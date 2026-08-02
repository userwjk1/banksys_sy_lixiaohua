"""在线预测页面 — 银行客户认购预测.

通过点选表单输入客户特征，加载离线训练的模型，实时返回预测结果与置信度。
"""

import streamlit as st

from src.predict import PredictionError, load_model, predict

# ── 模型缓存 ──────────────────────────────────────────────


@st.cache_resource
def cached_load_model(model_path: str) -> dict:
    """缓存加载模型（Streamlit 资源缓存，不随 rerun 重新加载）。"""
    return load_model(model_path)


# ── 页面入口 ──────────────────────────────────────────────

st.title("🔮 在线预测")
st.markdown("填写客户特征信息，预测是否会认购银行定期存款。")

MODEL_PATH = "models/model.joblib"

# 加载模型
try:
    model_bundle = cached_load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"⚠️ 模型文件未找到: `{MODEL_PATH}`。请先运行 `python -m src.train` 训练模型。"
    )
    st.stop()

category_options: dict[str, list[str]] = model_bundle.get("category_options", {})

# ── 特征输入表单 ──────────────────────────────────────────

st.subheader("📝 客户特征")

# 使用 form 批量输入
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    input_data: dict = {}

    # 动态从 category_options 生成表单字段
    # 已知典型字段:
    with col1:
        st.markdown("**个人信息**")
        age_val = st.number_input(
            "年龄 (age)",
            min_value=17,
            max_value=100,
            value=35,
            step=1,
            help="客户年龄，17-100",
        )
        input_data["age"] = age_val

        if "job" in category_options:
            input_data["job"] = st.selectbox("职业 (job)", category_options["job"])

        if "marital" in category_options:
            input_data["marital"] = st.selectbox(
                "婚姻状态 (marital)", category_options["marital"]
            )

        if "education" in category_options:
            input_data["education"] = st.selectbox(
                "教育程度 (education)", category_options["education"]
            )

        if "default" in category_options:
            input_data["default"] = st.selectbox(
                "是否有违约 (default)", category_options["default"]
            )

    with col2:
        st.markdown("**资产信息**")
        if "housing" in category_options:
            input_data["housing"] = st.selectbox(
                "是否有房贷 (housing)", category_options["housing"]
            )

        if "loan" in category_options:
            input_data["loan"] = st.selectbox(
                "是否有个人贷款 (loan)", category_options["loan"]
            )

        if "contact" in category_options:
            input_data["contact"] = st.selectbox(
                "联系方式 (contact)", category_options["contact"]
            )

        if "month" in category_options:
            input_data["month"] = st.selectbox(
                "联系月份 (month)", category_options["month"]
            )

        if "day_of_week" in category_options:
            input_data["day_of_week"] = st.selectbox(
                "联系星期 (day_of_week)", category_options["day_of_week"]
            )

    st.markdown("**营销活动信息**")
    col3, col4, col5 = st.columns(3)

    with col3:
        campaign_val = st.number_input(
            "营销联系次数 (campaign)",
            min_value=1,
            max_value=50,
            value=2,
            step=1,
        )
        input_data["campaign"] = campaign_val

        prev_val = st.number_input(
            "之前联系次数 (previous)",
            min_value=0,
            max_value=50,
            value=0,
            step=1,
        )
        input_data["previous"] = prev_val

    with col4:
        pdays_val = st.number_input(
            "距上次联系天数 (pdays)",
            min_value=0,
            max_value=999,
            value=999,
            step=1,
            help="999 表示从未联系过",
        )
        input_data["pdays"] = pdays_val

        if "poutcome" in category_options:
            input_data["poutcome"] = st.selectbox(
                "上次营销结果 (poutcome)", category_options["poutcome"]
            )

    with col5:
        st.markdown("**社会经济指标**（可选调整）")
        emp_var_val = st.slider(
            "就业变化率 (emp.var.rate)",
            min_value=-5.0,
            max_value=5.0,
            value=-0.2,
            step=0.1,
        )
        input_data["emp.var.rate"] = emp_var_val

        cpi_val = st.slider(
            "消费者物价指数 (cons.price.idx)",
            min_value=90.0,
            max_value=96.0,
            value=93.6,
            step=0.1,
        )
        input_data["cons.price.idx"] = cpi_val

        conf_val = st.slider(
            "消费者信心指数 (cons.conf.idx)",
            min_value=-55.0,
            max_value=-25.0,
            value=-40.0,
            step=0.1,
        )
        input_data["cons.conf.idx"] = conf_val

        euribor_val = st.slider(
            "欧元银行同业拆借利率 (euribor3m)",
            min_value=0.5,
            max_value=5.5,
            value=3.0,
            step=0.1,
        )
        input_data["euribor3m"] = euribor_val

        nr_emp_val = st.slider(
            "雇员数量 (nr.employed)",
            min_value=4900.0,
            max_value=5300.0,
            value=5100.0,
            step=10.0,
        )
        input_data["nr.employed"] = nr_emp_val

    submitted = st.form_submit_button(
        "🚀 开始预测", type="primary", use_container_width=True
    )

# ── 预测结果 ──────────────────────────────────────────────

if submitted:
    try:
        result = predict(input_data, model_bundle)
        proba = result["probability"]

        st.divider()
        st.subheader("📋 预测结果")

        if result["prediction"] == "会认购":
            st.success(f"✅ **{result['prediction']}**")
        else:
            st.warning(f"❌ **{result['prediction']}**")

        col_a, col_b = st.columns(2)
        col_a.metric("认购概率", f"{proba * 100:.1f}%")
        col_b.metric("置信度", result["confidence"])

        # 概率进度条
        st.progress(proba, text=f"认购概率: {proba * 100:.1f}%")

    except PredictionError as e:
        st.error(f"预测失败: {e}")
