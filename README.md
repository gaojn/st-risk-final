# A 股 ST / *ST 概率打分与排雷模型（Final 收敛版 `st_risk_final_v1`）

本项目是面向 **多因子 / 微盘 / 量化选股组合尾部排雷过滤** 的独立收敛生产版本：从早期 19 表 / 99 特征 / 4 模型架构收敛为 **12 张核心业务表 + 35 个核心特征 + 2 模型概率融合 + 硬规则并联兜底 + 零 ML 漂移温度计**，同时修复了内层校准 Embargo、行情缓存去重键、以及非停牌日过滤口径等问题。

---

## 一、从原项目到 Final 版的收敛对比

| 维度 | 原探索版（`v4`） | 收敛终版（`st_risk_final_v1`） | 实测结论 |
|---|---|---|---|
| **入模数据表** | 19 张业务表 | **12 张核心业务表**（快报/分红/回购仅作规则层可选兜底，移除 `holder_num`/`suspension`） | 维护面大幅缩小 |
| **入模特征数** | 99 特征 | **35 特征**（移除短期波动率/换手/日历 `sin/cos`/冗余二值标） | `Fold1+2` `Rec@5%` 仅差 `-0.54pp (p=0.5900)` |
| **模型结构** | 4 模型（Unified + Fin + Comp + LogReg） | **2 模型（`0.75×CalibratedLGBM + 0.25×LogReg_L2`）** | 消除双轨重叠独立性错误假设与早期样本稀疏校准失真 |
| **工程结构** | 脚本间重复代码多、依赖本机 skill 路径、`PYTHONPATH=.` | 标准 `src/` 包结构、`pyproject.toml`、独立 `db.py`、**7 项 pytest 测试** | 零本机隐式依赖，CLI 直接运行 |
| **生产模型权重** | `20261129_st_risk_v4.joblib` | `outputs/models/20261201_st_risk_final_v1.joblib` | 训练集 `272,793` 行（2020-12 ~ 2025-11，阳性 `5,405`） |

---

## 二、目录结构

```text
st_risk_final/
├── README.md                                  # 项目总入口（本文档）
├── pyproject.toml                             # 包配置与依赖声明（src 布局，含 pytest 配置）
├── .gitignore
├── docs/
│   ├── 01_method_and_features.md              # 35 特征全字段溯源、12 表 PIT 口径、2 模型与 R1-R6 硬规则
│   ├── 02_validation_and_audit.md             # 严格 OOS(Bootstrap CI)、868008 真实回测、对照实验与 Barra 归因
│   ├── 03_operations_guide.md                 # 环境配置、日度跑批、漂移监控、年度重训与应急改法
│   └── 04_executive_summary.md                # 领导汇报精简材料（项目框架、数据底座与核心实证）
├── src/st_risk/
│   ├── config.py                              # 路径、366天 Embargo、2024新规板块红线、35 特征清单、MODEL_VERSION
│   ├── db.py                                  # 独立 ClickHouse 连接封装（读 ~/.env，支持重试）
│   ├── data_loader.py                         # 核心 12 表 + 可选规则表 + Barra CNE6 因子收益缓存与增量同步
│   ├── label_builder.py                       # ASHAREST 清洗、S/Y/T 事件归一化与 PIT 股票池（trade_status != '停牌'）
│   ├── feature_builder.py                     # 训练/日度推理同源 35 特征引擎 + R1-R6 规则引擎
│   ├── model.py                               # Embargo 校验 + TabularLogReg + 内层 Embargo CalibratedLGBM + 归因
│   ├── simple_score.py                        # 零 ML 5 指标综合打分（日度漂移温度计 & 兜底）
│   └── evaluator.py                           # Recall@K%、十分位校准、向量化 T+1 VWAP 回测、Barra HAC 与 Bootstrap
├── scripts/
│   ├── train_and_eval.py                      # 全流程：同源性核查 + 严格滚动 OOS + Bootstrap + 训练生产模型
│   ├── daily_score.py                         # 秒级日度打分 CLI + 变动 Diff + 与精简版重合度监控
│   ├── backtest_868008.py                     # 万得微盘 868008.WI T+1 VWAP 真实回测 + 对照检验 + Barra 归因
│   ├── backtest_base200.py                    # 极微盘 Base_200（市值最小200，剔ST/<120天/北交/<500万）回测与对照
│   ├── backtest_base200_biweekly.py           # 每10交易日双周换仓 Base_200 严格 PIT 回测（含滞回缓冲区）
│   ├── exp_short_horizon_and_2020_base200.py  # 2020~2026 Base_200 复现与 3M/6M 临爆短窗对照实验
│   ├── build_ops_manual_html.py               # 生成离线零外链 HTML 操作与实证手册
│   └── build_exec_briefing_html.py            # 生成面向领导汇报的高管简报 HTML（可打印 PDF）
├── reports/
│   ├── st_risk_final_v1_operations_manual.html   # 自包含单文件 HTML 操作手册（4张SVG + 全市场明细检索）
│   └── st_risk_final_v1_executive_briefing.html  # 自包含高管汇报简报 HTML（3张SVG + 一页核心结论）
├── tests/
│   └── test_st_risk_final.py                  # 12 项核心单元测试（去重/Embargo/股票池/PIT/多窗口开关/diff表头）
└── outputs/
    ├── models/
    │   ├── 20261201_st_risk_final_v1.joblib
    │   ├── 20261202_st_risk_final_6m_v1.joblib
    │   └── 20261202_st_risk_final_3m_v1.joblib
    └── metrics/
        ├── final_v1_oos_eval.json             # 12m OOS + Bootstrap + 校准（另有 final_6m_v1 / final_3m_v1）
        ├── final_v1_868008_backtest.json      # 868008.WI 真实回测 + RandomPersist + Barra 归因
        ├── final_v1_base200_backtest.json     # Base_200 月频真实回测 + RandomPersist + Barra 归因
        ├── final_v1_base200_biweekly_backtest.json # Base_200 每10日双周换仓 + 滞回缓冲区回测
        └── exp_short_horizon_base200.json     # 2020~2026 Base_200 与 3M/6M 短窗对照结果
```

---

## 三、核心实测指标（全部基于本地复核产物）

### 1. 严格零泄漏滚动 OOS（366 天 Embargo）
- **训练/推理同源性**：`2026-11-27` 全市场 `5,229` 只正常股 × `41` 个特征与规则标志，批处理与单日推理最大绝对偏差 **`0.0`**。
- **Fold1+2（2024–2025 完整 12M OOS，`122,029` 行 / `5,367` 只股票 / `2,967` 阳性）**：
  - `Recall@5%`（月均截面）：**`58.16%`**（95% 股票整簇 Bootstrap CI `[53.52%, 62.56%]`）
  - `Recall@10%`（月均截面）：**`76.47%`**
  - `PR-AUC`：**`0.3479`** · `ROC-AUC`：**`0.9332`** · `Brier`：**`0.0193`**
  - 十分位校准：第 10 组预测均值 `11.99%`、实际戴帽率 `18.57%`，第 1 组实际 `0.066%`（单调性良好）。
- **Fold3（2026 H1 前瞻 YTD，`36,178` 行 / `524` 阳性）**：`Recall@5% = 59.31%`、`Recall@10% = 70.34%`、`PR-AUC = 0.2930`、`ROC-AUC = 0.9297`。

### 2. 万得微盘 `868008.WI`（400 只月度换仓，2024-01-02 ~ 2026-07-16，T+1 VWAP，买 0.1% / 卖 0.2%）
- `Base_400`：年化 `15.00%`，夏普 `0.385`，回撤 `-46.75%`，12M 踩雷 `124` 笔，跌停顺延 `287` 天，退市 `1` 次
- `Final_Drop_Top5_Refill400`：年化 **`16.87%`（+1.86%）**，夏普 `0.444`，12M 踩雷 **`44` 笔（↓64.5%）**，跌停顺延 `183` 天，退市 `0` 次（相对持久随机对照 `p = 0.0010`）
- `Final_Drop_Blacklist_NoRefill`（`Top-5% OR R1/R2/R4`，月均 `318.4` 只）：年化 **`17.23%`（+2.22%）**，夏普 **`0.456`**，12M 踩雷 **`17` 笔（↓86.3%）**，跌停顺延 **`114` 天（↓60.3%）**，退市 `0` 次
- **Barra CNE6 归因**：风格调整后 `StyleAlpha` 在 `-0.70% ~ -0.05%`（`|t| < 0.45`），超额主要来自剔除高特质波动（`ResidualVolatility` 贡献 `+2.39%`）与极微盘尾部（`Size` 贡献 `+0.57%`）。**核心定位为风控减损过滤层，而非独立高 Alpha 选股因子。**

### 3. 极微盘 `Base_200`（剔除 ST / 上市<120天 / 北交所 / 成交额<500万 / 停牌，取最小 200 只等权）
- `Base_200`：年化 `16.26%`，夏普 `0.398`，回撤 `-48.05%`，12M 踩雷 `101` 笔，跌停顺延 `170` 天，退市 `1` 次
- `Final_Drop_Blacklist_Refill200`（补足 200 只）：年化 **`18.96%`（+2.70%）**，夏普 `0.481`，12M 踩雷 **`14` 笔（↓86.1%）**，跌停顺延 `96` 天，退市 `0` 次（`RandomPersist p = 0.0050`）
- `Final_Drop_Blacklist_NoRefill`（不补足，月均 `149.5` 只）：年化 **`19.25%`（+3.00%）**，夏普 **`0.486`**，1M 踩雷 **`0` 笔**、12M 踩雷 **`9` 笔（↓91.1%）**，跌停顺延 **`65` 天（↓61.8%）**，退市 `0` 次（`RandomPersist p = 0.0010`）
- **双周换仓（每 10 交易日，61 期，含滞回缓冲区）**：`Base_200_Biweekly` 基准年化 `19.18%`（换手 `752.8%`）；`12m_Pool200_Drop50_Hyst_Hold150` 年化 **`23.07%`（+3.90%）**、夏普 **`0.583`**、即期踩雷 **`0` 笔**、换手较无滞回降 `56.1%`；`12m_BL_Hyst5_3_NoRefill` 年化 `21.95%`（`+2.77%`、0 退市、12M 雷 `9` 笔）；`6m_BL_Hyst5_7_Refill200` 满仓 200 只年化 `21.72%`（`+2.54%`、换手 `777.4%`）

---

## 四、快速运行

```bash
cd st_risk_final  # 进入项目根目录

# 1. 运行全套单元测试（12 passed，含 12m/6m/3m 多窗口与 diff 表头校验）
python3 -m pytest tests -v

# 2. 日度全市场打分（支持 --horizon {12m|6m|3m} 独立开关）
python3 scripts/daily_score.py --date 2026-12-01 --horizon 12m
python3 scripts/daily_score.py --date 2026-12-01 --horizon 6m
python3 scripts/daily_score.py --date 2026-12-01 --horizon 3m

# 3. 增量同步 ClickHouse 并打最新交易日
python3 scripts/daily_score.py --incremental-ck --horizon 6m

# 4. 重跑严格 OOS 验证 + 重训生产模型（可按窗口分别训练）
python3 scripts/train_and_eval.py --horizon 12m
python3 scripts/train_and_eval.py --horizon 6m
python3 scripts/train_and_eval.py --horizon 3m

# 5. 运行 868008.WI 真实回测与对照实验
python3 scripts/backtest_868008.py

# 5b. 运行极微盘 Base_200 月频与双周（每10日）回测
python3 scripts/backtest_base200.py
python3 scripts/backtest_base200_biweekly.py

# 6. 生成离线单文件 HTML 操作与实证手册
python3 scripts/build_ops_manual_html.py

# 7. 生成面向领导汇报的离线高管简报 HTML
python3 scripts/build_exec_briefing_html.py
```

更多细节请查阅：
- 领导汇报精简稿（Markdown）：[docs/04_executive_summary.md](docs/04_executive_summary.md)
- 领导汇报简报（HTML，可打印 PDF）：[reports/st_risk_final_v1_executive_briefing.html](reports/st_risk_final_v1_executive_briefing.html)
- 离线交互式操作手册（HTML）：[reports/st_risk_final_v1_operations_manual.html](reports/st_risk_final_v1_operations_manual.html)
- 方法论与 35 特征溯源：[docs/01_method_and_features.md](docs/01_method_and_features.md)
- OOS 实证、对照实验与 Barra 归因：[docs/02_validation_and_audit.md](docs/02_validation_and_audit.md)
- 生产运维、重训与应急指南：[docs/03_operations_guide.md](docs/03_operations_guide.md)
