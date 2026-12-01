# 01 · 方法论、12 张核心数据表与 35 特征全字段溯源

---

## 一、预测目标与股票池口径

- **预测目标（`y_any`）**：未来 **365 个自然日**内 `(asof_date, asof_date + 365d]`，正常交易股票首次触发 `S`（其他风险警示 ST）、`Y`（退市风险警示 \*ST）或非自愿直接 `T` 退市的概率。
- **事件日防前视**：`EVENT_DT = min(ANN_DT, ENTRY_DT)`（当 `ANN_DT > 1990-01-01` 时生效），避免公告发布日与实施日之间的 1–2 个交易日窗口泄漏。
- **正常股池筛选**：
  1. 剔除已处于活跃 `S`/`Y` 区间内的股票；
  2. 剔除上市不满 `365` 天（`MIN_LISTED_DAYS = 365`）的次新股；
  3. 剔除已退市（`S_INFO_DELISTDATE <= asof_date`）；
  4. **保留停牌与除权除息日**：严禁使用 `trade_status == "交易"` 过滤样本（`XD`/`XR`/`N` 均可交易），仅标注 `is_suspended = (S_DQ_TRADESTATUS == "停牌")` 供回测/交易端处理。
- **严格 Embargo**：外层训练与测试之间、以及 `CalibratedLGBM` 内层 3-block Platt OOF 之间均强制要求 `label_end_date < test_start` 且 `gap >= 366` 天。

---

## 二、收敛后数据表清单（12 核心表 + 3 基础设施表 + 3 可选规则表）

| 类别 | `wind_db` 表名 | 本地缓存文件名 | 关键 PIT 可见字段 | 用途与说明 |
|---|---|---|---|---|
| **基础设施(3)** | `ASHAREST` | `ashare_st.parquet` | `min(ANN_DT, ENTRY_DT)` | 标签生成、活跃 ST 剔除、历史摘帽特征 |
| | `ASHAREDESCRIPTION` | `ashare_desc.parquet` | 静态主数据（已知近似） | 上市板块、上市日、退市日 |
| | `VIEW_CITICS_INDUSTRY` | `citics_ind.parquet` | `START_DATE <= asof <= END_DATE` | 日度报告一级行业标注（不入模） |
| **财务四表(4)** | `ASHAREINCOME` | `income.parquet` | `max(ANN_DT, ACTUAL_ANN_DT)` | 营收（`OPER_REV` 兜底 `TOT_OPER_REV`）、利润总额、归母净利润、研发费用（仅 R6 豁免） |
| | `ASHAREBALANCESHEET` | `balance.parquet` | `max(ANN_DT, ACTUAL_ANN_DT)` | 总资产、总负债、归母净资产、货币资金、应收/其他应收、有息负债、未分配利润 |
| | `ASHARECASHFLOW` | `cashflow.parquet` | `max(ANN_DT, ACTUAL_ANN_DT)` | 经营性现金流净额 |
| | `ASHAREFINANCIALINDICATOR` | `fin_indicator.parquet` | `ANN_DT` | 扣非净利润、资产负债率、ROE、营收同比 |
| **预告预约(2)** | `ASHAREPROFITNOTICE` | `profit_notice.parquet` | `S_PROFITNOTICE_DATE` | 180 天内业绩预告归母/扣非净利润下限（万元 × 1e4 转元） |
| | `ASHAREISSUINGDATEPREDICT` | `issuing_predict.parquet` | `ANN_DT.fillna(ACTUAL_ISSUINGDATE)` | 年报预约在 4 月第几天及预约推迟次数 |
| **监管违规(1)** | `ASHAREILLEGALITY` | `illegality.parquet` | `ANN_DT` | 公司主体违规天数、立案调查在途判定、重处分与信披/审计文本正则 |
| **治理预期(3)** | `ASHAREPLEDGEPROPORTION` | `pledge.parquet` | `S_ENDDATE`（缺公告日，已知近似） | 股权质押比例（缺失保留 `NaN`） |
| | `ASHAREINSIDEHOLDER` | `inside_holder.parquet` | `max(ANN_DT)` | 第一大股东持股比例 |
| | `ASHARECONSENSUSDATA` | `consensus_monthly.parquet` | `LAST_EST_DT` | 90 天内卖方覆盖机构家数（缺失保留 `NaN`） |
| **行情衍生(2)** | `ASHAREEODPRICES` | `eod_prices.parquet` | `TRADE_DT` | 交易状态、收盘价（1 元红线）、复权价算 120 日动量 |
| | `ASHAREEODDERIVATIVEINDICATOR` | `eod_deriv_month_end.parquet` | `TRADE_DT` | 总市值 `S_VAL_MV`（万元），去重键 `(S_INFO_WINDCODE, TRADE_DT)` |
| **可选规则(3)** | `ASHAREPROFITEXPRESS` | `profit_express.parquet` | `max(ANN_DT, ACTUAL_ANN_DT)` | 不进 ML，仅辅助 `R1/R2` 规则提前触发 |
| | `ASHAREDIVIDEND` / `ASHARESTOCKREPO` | `dividend.parquet` / `stock_repo.parquet` | `ANN_DT` | 不进 ML，仅用于 `R6_DIVIDEND_RISK` 独立分红警示 |

---

## 三、35 个入模特征完整清单（`FINAL_FEATURES`）

### 1. 财务红线与偿债能力（10 个）
| 特征名 | 公式与口径 | 生产模型 Gain% |
|---|---|---|
| `min_3profit_ttm_to_assets` | `min(利润总额_TTM, 归母净利_TTM, 扣非净利_TTM) / max(总资产, 1e6)`，截尾 `[-2, 2]` | **13.29%** |
| `rev_ttm_to_thresh_cur` | `log1p(max(营收_TTM, 0) / 当期板块红线)`（2024-04-30 起主板 3e8、双创 1e8、北证 0.5e8） | **8.90%** |
| `equity_yoy` | `(归母净资产 - 1年前净资产) / max(|1年前净资产|, 1e6)`，截尾 `[-2, 3]` | **6.93%** |
| `equity_burn_runway` | 亏损时 `净资产 / max(-min_3p_ttm, 1e4)`，盈利时 `10.0`，截尾 `[-2, 10]` | **6.92%** |
| `roe_ttm` | `S_FA_ROE / 100`，截尾 `[-3, 2]` | **4.26%** |
| `rev_ttm_to_thresh_new` | `log1p(max(营收_TTM, 0) / 最新新规红线)`（跨周期统一尺标） | **2.74%** |
| `min_3profit_y0_to_assets` | 最近正式年报三利润孰低 / 总资产，截尾 `[-2, 2]` | **1.76%** |
| `net_assets_to_assets` | `归母净资产 / max(总资产, 1e6)`，截尾 `[-2, 1.5]` | — |
| `debt_to_assets` | `S_FA_DEBTTOASSETS / 100`（缺失用 `TOT_LIAB / TOT_ASSETS` 兜底），截尾 `[0, 3]` | — |
| `consec_loss_years_ded` | 正式年报连续三利润孰低 `< 0` 年数（上限 4） | — |

### 2. 盈利质量与现金流（7 个）
| 特征名 | 公式与口径 | 生产模型 Gain% |
|---|---|---|
| `rev_yoy` | `S_FA_YOY_OR / 100`，截尾 `[-1, 5]` | **2.87%** |
| `cash_to_short_debt` | `货币资金 / max(短借 + 一年内到期非流动负债, 1e4)`，截尾 `[0, 20]` | **1.98%** |
| `undistributed_profit_to_assets` | `未分配利润 / max(总资产, 1e6)`，截尾 `[-2, 1]` | **1.90%** |
| `ocf_ttm_to_assets` | `经营现金流_TTM / max(总资产, 1e6)`，截尾 `[-1, 1]` | — |
| `cash_debt_both_high` | `min(货币资金/总资产, 全部有息负债/总资产)`（存贷双高代理） | — |
| `oth_rcv_to_assets` | `其他应收款 / max(总资产, 1e6)`，截尾 `[0, 1]` | — |
| `acct_rcv_to_rev` | `应收账款 / max(|营收_TTM|, 1e6)`，截尾 `[0, 5]` | — |

### 3. 业绩预告与年报预约时点（4 个）
| 特征名 | 公式与口径 | 生产模型 Gain% |
|---|---|---|
| `annual_pred_apr_day` | 正式年报预约在 4 月几号（>4月记 31，≤3月记 0） | **3.31%** |
| `notice_min_np_to_equity` | 180 天内业绩预告最低净利润 / `max(|净资产|, 1e6)`，截尾 `[-3, 3]`（无预告保留 NaN） | **1.57%** |
| `annual_pred_postpone_cnt` | 年报预约变更/推迟次数 `S_STM_CORRECT_NUM` | — |
| `notice_hit_combo` | 预告亏损且 `rev_ttm < rev_th_cur` 的指示位 `{0, 1}` | — |

### 4. 监管违规与立案调查（6 个）
| 特征名 | 公式与口径 | 生产模型 Gain% |
|---|---|---|
| `days_since_lian_diaocha` | 距最近一次立案调查天数（近 3 年无记录取 `1095`） | **3.37%** |
| `illeg_company_days_2y` | 近 2 年 `SUBJECT_TYPE == '113002000'`（上市公司主体）去重违规公告天数 | **2.88%** |
| `illeg_cnt_2y` | 近 2 年全部违规记录次数 | **2.47%** |
| `illeg_audit_beh_2y` | 近 2 年 `BEHAVIOR` 涉“审计/保留/无法表示/年报问询”去重天数 | — |
| `illeg_fraud_2y` | 近 2 年涉“虚假/财务会计报告/重大遗漏”次数 | — |
| `severe_disposal_cnt_2y` | 近 2 年“公开谴责/通报批评/罚款/市场禁入/立案/责令改正”次数 | — |

### 5. 治理、市场尾部、历史 ST 与汇总（8 个）
| 特征名 | 公式与口径 | 生产模型 Gain% |
|---|---|---|
| `pledge_ratio` | 最新股权质押比例（缺失保留 `NaN`，不填 0） | **4.19%** |
| `analyst_cov_num` | 近 90 天卖方盈利预测机构数（缺失保留 `NaN`，不填 0） | **3.82%** |
| `top1_holder_pct` | 第一大股东持股比例（缺失保留 `NaN`） | **1.58%** |
| `dist_to_mv_thresh` | `log(max(S_VAL_MV, 100) / 当期板块市值退市红线)`（主板 5e4 万元，双创北 3e4 万元） | **1.39%** |
| `dist_to_1yuan` | `收盘价 / 1.0 - 1.0`，截尾 `[-0.5, 20]` | — |
| `rel_ret_120d` | 个股 120 交易日复权收益 − 当日全市场截面中位数 | — |
| `ever_st_before` | `asof_date` 之前是否曾有过已摘帽的 `S`/`Y` 记录 `{0, 1}` | — |
| `rule_hit_count` | `R1 + R2 + R3 + R4 + R5` 命中数（`0~5`） | **11.33%** |

> **剔除掉的 ~64 个原特征及理由**：① 短期价格波动率/换手/涨跌幅（`vol_60d`, `downside_vol_60d`, `turnover_20d`, `ret_20d/60d/252d`）在原版本中既低增益又放大 `ResidualVolatility` 风格暴露，且 `turnover_20d` 原实现误取了当日换手；② `month_sin/cos` 在 6 年样本易过拟合季节性；③ 19 个在原三棵树均 `<0.05%` 增益的细碎二值特征由连续距离 + `rule_hit_count` 替代。

---

## 四、2 模型融合与 R1–R6 硬规则

1. **融合公式**：
   $$P_{\text{final}} = 0.75 \times P_{\text{LGBM\_Unified}}^{\text{Platt}} + 0.25 \times P_{\text{LogReg\_L2}}$$
   - **`CalibratedLGBM`**：`max_depth=4, num_leaves=15, min_child_samples=100, reg_lambda=15, reg_alpha=2, lr=0.03, n_estimators=350`，原生处理 `NaN`，内层 3-block OOF 严格强制 `label_end_date < val_start` 后做 Platt 校准。
   - **`TabularLogReg`**：仅在训练集拟合中位数填补 + 1%–99% 截尾 + Z-score 标准化 + `corr_threshold=0.90` 贪心去共线，`C=0.15`。
2. **决策硬规则（R1–R6）**：
   - `R1_FIN_COMBO`：TTM 亏损+低营收、或预告/快报直触组合红线
   - `R2_NEG_EQUITY`：最新财报或快报归母净资产为负
   - `R3_CONSEC_3Y_LOSS`：连续 3 年以上三利润孰低为负
   - `R4_LIAN_DIAOCHA`：近 2 年被证监会立案调查且在 `asof_date` 时尚未结案满 60 天
   - `R5_PRICE_MV_REDLINE`：`dist_to_1yuan < 0.25`（股价 `<1.25` 元）或 `dist_to_mv_thresh < 0.25`
   - `R6_DIVIDEND_RISK`：分红不达标代理红线（单独输出 `is_div_warning`，不并入硬拉黑）
   - **主黑名单**：`is_blacklist = (risk_rank_pct >= 0.95) | R4 | R1 | R2`。
