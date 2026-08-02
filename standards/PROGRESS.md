# PROGRESS · banksys_sy_lixiaohua 〔本项目活记忆 · 状态机〕

> **作用**:这是项目的"存档点"。任意 AI、任意重启会话,读它即可知道当前做到哪、下一步做什么、踩过什么坑。
> **更新时机**:每完成一个有意义步骤、每次会话结束前。
> **格式要求**:时间倒序,最新在上;短、准、可接力。

---

## 当前状态 (最后更新: 2026-08-02 · by AI)

- **阶段**: `开发中 — US-1 项目骨架`
- **对应六步流程**: 第②步 → 第③步 — 已开 feature 分支,进入模块化开发
- **上一步完成**: 建仓 + 初始化提交已推送 main;用户确认需求;CD 押后
- **下一步 (TODO 第一条)**: 开 feature 分支,创建项目骨架文件
- **阻塞项**: 
  - ⚠️ **数据文件路径不可达**: `E:\develop\vibe_coding\banksys_sy_lixiaohua\data` 在当前环境中无法访问(E:盘不存在)。需用户确认数据实际位置,或将数据复制到项目 `data/` 目录。

---

## 待办清单 (TODO,按优先级)

- [x] **用户确认** `00-project-context.md` 内容(技术栈、目录结构、端口、质量门槛)
- [x] **用户确认** `01-requirements.md` 内容(6 个用户故事 + 验收标准)
- [ ] **解决数据访问问题**:确认数据文件实际路径,复制到项目 `data/` 目录或提供可访问路径
- [x] 六步流程第①步:创建 GitHub 仓库 `banksys_sy_lixiaohua`(开源),初始化基础结构
- [x] ~~六步流程第①步:提示用户配置 GitHub Secrets~~ → **CD 押后,跳过**
- [ ] 六步流程第②步:从 main 开 feature 分支 `feature/1-init-project`
- [ ] 实现 US-1:创建项目骨架(`app.py`、`pages/`、`src/`、`tests/`、`requirements.txt`、`requirements-dev.txt`、`Dockerfile`)
- [ ] 实现 US-2:数据加载与预处理模块(`src/data_loader.py`) + 测试
- [ ] 实现 US-3:数据分析交互页面(`pages/01_data_analysis.py`) + 测试
- [ ] 实现 US-4:模型离线训练脚本(`src/train.py`) + 测试 + 生成模型文件
- [ ] 实现 US-5:在线预测页面(`pages/02_prediction.py`) + 测试
- [ ] 实现 US-6:容器化部署验证(Dockerfile + docker build 成功)
- [ ] 本地 CI 自检:ruff + pytest + 覆盖率 >= 80% + 模型 AUC >= 0.75
- [ ] 创建 CI workflow (`.github/workflows/ci.yml`)
- [x] ~~创建 CD workflow~~ → **CD 押后,后续补**
- [x] ~~推送 + 创建 PR,CI 全绿后人工合并,CD 自动部署~~ → **CD 押后**
- [x] ~~验证部署~~ → **CD 押后**

---

## 关键决策记录 (ADR)

| 日期 | 决策 | 理由 |
|---|---|---|
| 2026-08-02 | 选择 Streamlit 而非 Flask+前端框架 | 银行数据分析+预测场景需要快速构建交互式图表和表单,Streamlit 内置组件丰富,适合数据应用原型 |
| 2026-08-02 | 采用 sklearn Pipeline 封装预处理+模型 | 确保预测时预处理逻辑与训练时一致,避免训练/预测数据预处理代码重复 |
| 2026-08-02 | 训练排除 `duration` 特征 | `duration`(通话时长)在预测时未知,属数据泄漏;学术界和工业界共识:该特征不可用于真实预测 |
| 2026-08-02 | 容器内端口 8501 映射主机 8888 | Streamlit 默认 8501;用户要求外部端口 8888 |
| 2026-08-02 | 仓库开源 | 用户明确要求开源仓库 |
| 2026-08-02 | CD 押后,先聚焦代码+CI | 用户暂无部署服务器;后续补 CD workflow |

---

## 已知坑 (GOTCHAS)

- **E:盘数据路径不可达**:本环境仅 C:/D: 盘。需用户将数据文件从 `E:\develop\vibe_coding\banksys_sy_lixiaohua\data` 复制到项目 `data/` 目录,或提供正确路径。
- **Streamlit 健康检查端点**:Streamlit 内置健康检查路径为 `/_stcore/health`(非 `/health`),CD 部署脚本需使用正确路径。
- **模型文件需预训练**:镜像构建时模型文件必须已存在(离线训练后 COPY 进镜像),不可在容器启动时训练。

---

## 里程碑 (TODO)

- [ ] US-1 初始化项目工程化与 CI/CD
- [ ] US-2 数据加载与预处理模块
- [ ] US-3 数据分析交互页面
- [ ] US-4 模型离线训练
- [ ] US-5 在线预测页面
- [ ] US-6 容器化部署
