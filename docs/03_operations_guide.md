# 03 · 生产运维、漂移监控与年度重训指南

---

## 一、环境与数据目录配置

1. **Python 依赖**：见 [pyproject.toml](../pyproject.toml)（Python ≥ 3.11，核心依赖 `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `lightgbm`, `statsmodels`, `joblib`, `python-dotenv`, `clickhouse-connect`, `pytest`）。
2. **ClickHouse 凭证（`~/.env`，参考仓库根目录 `.env.example`）**：
   `src/st_risk/db.py` 自动加载 `~/.env`（严禁在代码库内硬编码任何主机 IP、账号或密码）：
   - `CLICKHOUSE_WIND_HOST`（**必填**，如内网 ClickHouse 地址）
   - `CLICKHOUSE_WIND_PORT`（默认 `8123`，按实配填写）
   - `CLICKHOUSE_WIND_DATABASE`（默认 `wind_db`）
   - `CLICKHOUSE_WIND_USERNAME`（**必填**）
   - `CLICKHOUSE_WIND_PASSWORD`（**必填**）
3. **原始数据目录（`ST_RISK_DATA_DIR`）**：
   - 默认优先读取项目内 `data/raw/`（若存在 `.parquet`），否则自动回退到同级探索目录 `../股票风险建模/data/raw`（若存在）。
   - 若要将原始表独立存放在本项目内部：设置 `export ST_RISK_DATA_DIR=./data/raw`（或绝对路径）后再运行全量或增量同步。
4. **日线复权行情缓存（`ASHARE_CACHE_DIR`）**：默认 `~/quant_data/ashare_cache`（仅 `scripts/backtest_868008.py` 回测使用）。

---

## 二、日度生产跑批规范（T 日盘后执行，T+1 生效）

系统现提供 `--horizon {12m|6m|3m}` 三个独立开关版本，模型权重、OOS 指标与日度输出文件互不覆盖：

| 窗口 | 模型权重 | 特征与触发机制 | Embargo | 适用策略建议 |
|---|---|---|---|---|
| `12m`（默认） | `20261201_st_risk_final_v1` | 35 特征，`Top-5% \| R1 \| R2 \| R4` | 366 天 | 保守低雷容忍、长持低换手底仓护栏 |
| **`6m`（微盘主推）** | `20261202_st_risk_final_6m_v1` | `35 + days_to_apr30`，`prob >= 5% \| R1 \| R2 \| R4` | 181 天 | **月频微盘/中小盘主力**，旺季收紧/淡季放行，Base200 超额 `+4.0%~+5.0%` |
| `3m`（高弹性备选） | `20261202_st_risk_final_3m_v1` | `35 + days_to_apr30`，`prob >= 3% \| R1 \| R2 \| R4` | 91 天 | 周频/高换手满仓增强，仅剔临爆期高危股（淡季极低误杀） |

```bash
cd st_risk_final  # 进入项目根目录

# 仅使用本地已同步缓存重跑指定日期（按需选 12m / 6m / 3m）
python3 scripts/daily_score.py --date 2026-12-01 --horizon 12m
python3 scripts/daily_score.py --date 2026-12-01 --horizon 6m
python3 scripts/daily_score.py --date 2026-12-01 --horizon 3m

# 从 ClickHouse 增量更新核心表并打最新交易日
python3 scripts/daily_score.py --incremental-ck --horizon 6m
```

### 日度产物
- `outputs/daily/YYYYMMDD_st_risk_{tag}.{parquet,csv}`（`tag` 依次为 `final_v1` / `final_6m_v1` / `final_3m_v1`）：全市场正常 A 股打分表，含 `horizon`, `prob_st_12m`, `prob_lgb`, `prob_logreg`, `risk_rank_pct`, `is_top5`, `is_ml_trigger`, `is_blacklist`, `is_div_warning`, `rule_flags`, `top_risk_reasons`, `simple_risk_score`。
- `outputs/daily/YYYYMMDD_diff_{tag}.csv`：相对同版本前一归档日的风险变动预警（`NEW_BLACKLIST` / `EXIT_BLACKLIST` / `PROB_JUMP >= 5pp` / `NEW_LIAN`）。
- `outputs/predictions/{model_version}.{parquet,csv}`：各版本最新交易日指针文件。

### 组合接入建议
1. **默认主过滤条件**：统一接入 `is_blacklist == 1`（`12m` 下等于 `is_top5 | R1 | R2 | R4`；`6m/3m` 下等于 `is_ml_trigger(绝对概率阈值) | R1 | R2 | R4`）。
2. **开关口径红线**：`12m` 固定看截面分位 `risk_rank_pct >= 0.95`；`6m/3m` 依靠 `days_to_apr30` 学习季节出险密度，通过 `is_ml_trigger`（`prob >= 5%` 或 `>= 3%`）实现淡季少剔、年报旺季重兵防御。
3. **滞回减换手（Hysteresis，双周换仓实证有效）**：
   - `12m` 主黑名单：新开仓禁 `Top-5% | R1/R2/R4`，已持仓入 `Top-3%` 或 `R1/R2/R4` 才清退（双周 `Base_200` 年换手降 `45.9%` 至 `789.8%`，0 退市）；
   - `12m` 池内固定踢 50 只（`Pool200_Drop50_Hyst_Hold150`）：先硬剔 `R1/R2/R4`、老仓给 `0.03` 风险粘性后踢满 50 只，双周 `Base_200` 年化 **`23.07%`（+3.90%）**、换手降 `56.1%`、即期踩雷 **`0` 笔**；
   - `6m` 满仓补足（`6m_BL_Hyst5_7_Refill200`）：新买 `prob < 5%`，老持仓（含 Refill 池内持仓）`prob < 7%` 且无 `R1/R2/R4` 保留，年换手仅 `777.4%`（只比基准高 `24.5%`）。
4. **不补仓优先于跨市值补仓**：对于小微盘等策略，踢除高危股后若用池外更大市值股票补满持仓会引入负 `MidCap` 风格漂移；可选择不补仓，或仅从同风格候选池补仓。
5. **分红警示单列**：`is_div_warning == 1`（`R6`）单独记录警示，不直接并入硬拉黑。

---

## 三、漂移监控（温度计机制）

`scripts/daily_score.py` 每次运行都会同步计算零 ML 的 `simple_risk_score`，并输出：
`Drift Thermometer(vs simple Top5% overlap)`：
- **`2026-11-27` 实测基准**：`158 / 262 (60.3%)`。
- **告警线**：若全市场重合率跌破 **`45%`**、或 `NaN` 数 `> 0`、或 `is_blacklist` 数量单日突增超过 `50` 只，立即暂停自动下游消费并排查上游 ClickHouse 表同步/字段缺失或重述异常。

---

## 四、年度滚动重训与代码验收清单

1. **重训节奏**：每年 **5 月年报季结束后**重训一次（纳入刚完成的上一年度完整 12M 标签样本）。若需升级版本号，统一修改 [src/st_risk/config.py](../src/st_risk/config.py) 中的 `MODEL_VERSION`。
2. **重训执行**：
   ```bash
   python3 scripts/train_and_eval.py --rebuild-panel
   python3 -m pytest tests -v
   python3 scripts/daily_score.py
   ```
3. **规则调整应急**：若交易所调整板块营收红线或市值退市门槛，只需修改 [src/st_risk/config.py](../src/st_risk/config.py) 中的 `get_rev_threshold` / `get_mv_threshold_wan` / `NEW_RULES_DATE`，日度推理与硬规则层即刻生效。
4. **验收红线（每次改代码或重训必查）**：
   - `pytest tests -v` **全部通过**（含去重键、内外层 Embargo、`XD/XR/N` 保留、PIT 无泄漏、T+1 VWAP  mechanics）；
   - `train_and_eval.py` 同源性自检 `max_abs_diff < 1e-9`；
   - `daily_score.py` `NaN == 0`。
