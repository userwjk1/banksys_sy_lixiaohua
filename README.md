# banksys_sy_lixiaohua

银行营销数据交互分析与在线预测系统。

## 功能

1. **数据分析交互页面** — 上传银行营销数据，交互式图表探索客户特征与认购转化
2. **在线预测系统** — 基于离线训练的 ML 模型，以点选表单输入特征，实时预测客户是否会认购

## 技术栈

Python 3.11 · Streamlit · scikit-learn · plotly · pandas · pytest · ruff · Docker

## 快速启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 训练模型
python -m src.train --data-path data/bank_marketing.csv --model-path models/model.joblib

# 3. 启动应用
streamlit run app.py --server.port 8501
```

访问 `http://localhost:8501`

## Docker

```bash
docker build -t banksys_sy_lixiaohua:latest .
docker run -d -p 8888:8501 --name banksys_sy_lixiaohua banksys_sy_lixiaohua:latest
```

访问 `http://localhost:8888`
