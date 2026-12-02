"""Generate standalone, zero-CDN offline HTML operations manual & empirical report for st_risk_final_v1."""
from __future__ import annotations

import html
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from st_risk.config import DAILY_DIR, FINAL_FEATURES, METRIC_DIR, MODEL_VERSION  # noqa: E402

REPORT_DIR = ROOT / "reports"
REPORT_PATH = REPORT_DIR / "st_risk_final_v1_operations_manual.html"

# Complete 35-feature metadata synchronized with docs/01_method_and_features.md & src/st_risk/feature_builder.py
FEATURE_META: dict[str, dict[str, str]] = {
    # 1. Financial redline & solvency (10)
    "min_3profit_ttm_to_assets": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "min(利润总额_TTM, 归母净利_TTM, 扣非净利_TTM) / max(总资产, 1e6)，截尾 [-2, 2]",
        "source": "ASHAREINCOME / ASHAREBALANCESHEET / ASHAREFINANCIALINDICATOR · max(ANN_DT, ACTUAL_ANN_DT)",
    },
    "min_3profit_y0_to_assets": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "最近正式年报三利润孰低 / 总资产，截尾 [-2, 2]",
        "source": "同上 · 仅取 REPORT_PERIOD=1231 正式年报",
    },
    "rev_ttm_to_thresh_cur": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "log1p(max(营收_TTM, 0) / 当期板块红线)；2024-04-30起主板3亿/双创1亿/北0.5亿",
        "source": "ASHAREINCOME + ASHAREDESCRIPTION · 严格按 asof_date 切换当期新旧红线",
    },
    "rev_ttm_to_thresh_new": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "log1p(max(营收_TTM, 0) / 最新新规红线)，全历史统一尺标",
        "source": "ASHAREINCOME + ASHAREDESCRIPTION · 新规尺标对齐",
    },
    "equity_burn_runway": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "亏损时 净资产 / max(-min_3p_ttm, 1e4)，盈利时 10.0，截尾 [-2, 10]",
        "source": "ASHAREBALANCESHEET + 三利润 TTM · 衡量净资产烧穿年数",
    },
    "equity_yoy": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "(归母净资产 - 1年前净资产) / max(|1年前净资产|, 1e6)，截尾 [-2, 3]",
        "source": "ASHAREBALANCESHEET · max(ANN_DT, ACTUAL_ANN_DT)",
    },
    "net_assets_to_assets": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "归母净资产 / max(总资产, 1e6)，截尾 [-2, 1.5]",
        "source": "ASHAREBALANCESHEET · PIT 合并报表最新截面",
    },
    "roe_ttm": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "S_FA_ROE / 100，截尾 [-3, 2]",
        "source": "ASHAREFINANCIALINDICATOR · ANN_DT",
    },
    "debt_to_assets": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "S_FA_DEBTTOASSETS / 100（缺失用 TOT_LIAB / TOT_ASSETS 兜底），截尾 [0, 3]",
        "source": "ASHAREFINANCIALINDICATOR / ASHAREBALANCESHEET · PIT 公告日对齐",
    },
    "consec_loss_years_ded": {
        "group": "财务红线与偿债",
        "group_key": "fin",
        "formula": "正式年报连续三利润孰低 < 0 的连续年数（上限 4 年）",
        "source": "财务四表年报序列 · 反映持续亏损深度",
    },
    # 2. Earnings quality & cash (7)
    "rev_yoy": {
        "group": "盈利质量与现金",
        "group_key": "cash",
        "formula": "S_FA_YOY_OR / 100，截尾 [-1, 5]",
        "source": "ASHAREFINANCIALINDICATOR · ANN_DT",
    },
    "ocf_ttm_to_assets": {
        "group": "盈利质量与现金",
        "group_key": "cash",
        "formula": "经营活动现金流净额_TTM / max(总资产, 1e6)，截尾 [-1, 1]",
        "source": "ASHARECASHFLOW + ASHAREBALANCESHEET · max(ANN_DT, ACTUAL_ANN_DT)",
    },
    "cash_to_short_debt": {
        "group": "盈利质量与现金",
        "group_key": "cash",
        "formula": "货币资金 / max(短期借款 + 一年内到期非流动负债, 1e4)，截尾 [0, 20]",
        "source": "ASHAREBALANCESHEET · 短期偿债覆盖倍数的核心代理",
    },
    "undistributed_profit_to_assets": {
        "group": "盈利质量与现金",
        "group_key": "cash",
        "formula": "未分配利润 / max(总资产, 1e6)，截尾 [-2, 1]",
        "source": "ASHAREBALANCESHEET · 识别累计历史亏损与分红基础恶化",
    },
    "cash_debt_both_high": {
        "group": "盈利质量与现金",
        "group_key": "cash",
        "formula": "min(货币资金 / 总资产, 全部有息负债 / 总资产)，截尾 [0, 1]",
        "source": "ASHAREBALANCESHEET · “存贷双高”资金受限或挪用预警代理",
    },
    "oth_rcv_to_assets": {
        "group": "盈利质量与现金",
        "group_key": "cash",
        "formula": "其他应收款 / max(总资产, 1e6)，截尾 [0, 1]",
        "source": "ASHAREBALANCESHEET · 关联方非经营性资金占用常见通道",
    },
    "acct_rcv_to_rev": {
        "group": "盈利质量与现金",
        "group_key": "cash",
        "formula": "应收账款 / max(|营收_TTM|, 1e6)，截尾 [0, 5]",
        "source": "ASHAREBALANCESHEET + ASHAREINCOME · 虚增收入与回款恶化代理",
    },
    # 3. Profit notice & annual report timing (4)
    "annual_pred_apr_day": {
        "group": "预告与预约时点",
        "group_key": "notice",
        "formula": "正式年报预约披露在4月第几天（>4月记 31，<=3月记 0，缺失保留 NaN）",
        "source": "ASHAREISSUINGDATEPREDICT · ANN_DT.fillna(ACTUAL_ISSUINGDATE)",
    },
    "annual_pred_postpone_cnt": {
        "group": "预告与预约时点",
        "group_key": "notice",
        "formula": "年报预约披露变更/推迟次数 S_STM_CORRECT_NUM",
        "source": "ASHAREISSUINGDATEPREDICT · 多次延期常见“难产”风险信号",
    },
    "notice_min_np_to_equity": {
        "group": "预告与预约时点",
        "group_key": "notice",
        "formula": "近180天业绩预告归母/扣非净利下限 / max(|净资产|, 1e6)，截尾 [-3, 3]（无预告保留 NaN）",
        "source": "ASHAREPROFITNOTICE · S_PROFITNOTICE_DATE（万元×1e4转元）",
    },
    "notice_hit_combo": {
        "group": "预告与预约时点",
        "group_key": "notice",
        "formula": "业绩预告亏损且营收TTM低于当期板块红线的组合指示位 {0, 1}",
        "source": "ASHAREPROFITNOTICE + 营收TTM · 财务退市组合条件前瞻",
    },
    # 4. Regulatory illegality & CSRC investigation (6)
    "illeg_company_days_2y": {
        "group": "监管违规与立案",
        "group_key": "reg",
        "formula": "近2年 SUBJECT_TYPE=='113002000'（上市公司主体）去重违规公告天数",
        "source": "ASHAREILLEGALITY · ANN_DT <= asof_date",
    },
    "days_since_lian_diaocha": {
        "group": "监管违规与立案",
        "group_key": "reg",
        "formula": "距最近一次立案调查天数（近3年无记录取 1095；在途且未结案优先识别）",
        "source": "ASHAREILLEGALITY · 正则匹配立案调查/结案/行政处罚文本",
    },
    "illeg_cnt_2y": {
        "group": "监管违规与立案",
        "group_key": "reg",
        "formula": "近2年全部违规记录总次数",
        "source": "ASHAREILLEGALITY · ANN_DT <= asof_date",
    },
    "illeg_audit_beh_2y": {
        "group": "监管违规与立案",
        "group_key": "reg",
        "formula": "近2年 BEHAVIOR 涉“审计/保留/无法表示/年报问询”去重公告天数",
        "source": "ASHAREILLEGALITY · 审计意见与年报问询风险信号",
    },
    "illeg_fraud_2y": {
        "group": "监管违规与立案",
        "group_key": "reg",
        "formula": "近2年涉“虚假/财务会计报告/重大遗漏”违规次数",
        "source": "ASHAREILLEGALITY · 重大违法与财务造假风险代理",
    },
    "severe_disposal_cnt_2y": {
        "group": "监管违规与立案",
        "group_key": "reg",
        "formula": "近2年涉“公开谴责/通报批评/罚款/市场禁入/立案/责令改正”重处分次数",
        "source": "ASHAREILLEGALITY · DISPOSAL_TYPE / PUNISH_OBJECT 过滤",
    },
    # 5. Governance, market tail, ST history & rule summary (8)
    "pledge_ratio": {
        "group": "治理尾部与规则汇总",
        "group_key": "gov",
        "formula": "最新累计股权质押比例（缺失保留 NaN，不填 0）",
        "source": "ASHAREPLEDGEPROPORTION · S_ENDDATE <= asof_date（已知缺公告日近似）",
    },
    "top1_holder_pct": {
        "group": "治理尾部与规则汇总",
        "group_key": "gov",
        "formula": "第一大股东持股比例（缺失保留 NaN）",
        "source": "ASHAREINSIDEHOLDER · max(ANN_DT)",
    },
    "analyst_cov_num": {
        "group": "治理尾部与规则汇总",
        "group_key": "gov",
        "formula": "近90天卖方盈利预测覆盖机构数（缺失保留 NaN，不填 0）",
        "source": "ASHARECONSENSUSDATA · LAST_EST_DT",
    },
    "dist_to_mv_thresh": {
        "group": "治理尾部与规则汇总",
        "group_key": "gov",
        "formula": "log(max(S_VAL_MV, 100) / 当期板块市值红线)；主板5亿、双创北3亿",
        "source": "ASHAREEODDERIVATIVEINDICATOR · TRADE_DT <= asof_date（万元）",
    },
    "dist_to_1yuan": {
        "group": "治理尾部与规则汇总",
        "group_key": "gov",
        "formula": "收盘价 / 1.0 - 1.0，截尾 [-0.5, 20]",
        "source": "ASHAREEODPRICES · S_DQ_CLOSE（面值退市红线距离）",
    },
    "rel_ret_120d": {
        "group": "治理尾部与规则汇总",
        "group_key": "gov",
        "formula": "个股120交易日复权收益 − 当日全市场截面中位数",
        "source": "ASHAREEODPRICES · S_DQ_ADJCLOSE（唯一保留的低频市场动量特征）",
    },
    "ever_st_before": {
        "group": "治理尾部与规则汇总",
        "group_key": "gov",
        "formula": "asof_date 之前是否曾有过已摘帽的 S/Y 记录 {0, 1}",
        "source": "ASHAREST · min(ANN_DT, ENTRY_DT) < asof_date",
    },
    "rule_hit_count": {
        "group": "治理尾部与规则汇总",
        "group_key": "gov",
        "formula": "R1 + R2 + R3 + R4 + R5 硬规则命中总数（0 ~ 5）",
        "source": "规则引擎聚合 · 替代19个零散低增益二值哑变量",
    },
}


def esc(v: Any) -> str:
    """Safely convert values to escaped HTML text with zero NaN/None leakage."""
    if v is None:
        return "—"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return "—"
    s = str(v).strip()
    if s in ("", "nan", "NaN", "None", "null", "undefined"):
        return "—"
    return html.escape(s, quote=True)


def fmt_num(v: Any, digits: int = 2, suffix: str = "", signed: bool = False) -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(fv) or math.isinf(fv):
        return "—"
    spec = f"+.{digits}f" if signed else f".{digits}f"
    return f"{fv:{spec}}{suffix}"


def _build_svg_feat_gain(gain_items: list[dict[str, Any]]) -> str:
    top15 = gain_items[:15]
    w, h = 860, 410
    pad_l, pad_r, pad_t, pad_b = 220, 66, 42, 36
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    max_g = max(float(x["gain_pct"]) for x in top15) * 1.12
    n = len(top15)
    row_h = ch / n
    bar_h = min(17.0, row_h * 0.66)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="生产模型 Top-15 特征 Gain 占比柱状图">',
        f'<text x="{pad_l}" y="22" font-size="13" font-weight="700" fill="#0f172a">图 1 · 生产模型 Top-15 特征 Gain 贡献占比（%）</text>',
        f'<text x="{w - pad_r}" y="22" text-anchor="end" font-size="11" fill="#64748b">35 特征合计 Gain = 100%（前15贡献 {sum(float(x["gain_pct"]) for x in top15):.1f}%）</text>',
    ]
    # Grid lines
    for tick in (0, 3, 6, 9, 12, 15):
        if tick > max_g + 0.5:
            continue
        gx = pad_l + (tick / max_g) * cw
        stroke = "#64748b" if tick == 0 else "#e2e8f0"
        sw = "1.4" if tick == 0 else "1"
        dash = "" if tick == 0 else ' stroke-dasharray="3,3"'
        parts.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{h - pad_b}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{gx:.1f}" y="{h - pad_b + 16}" text-anchor="middle" font-size="11" fill="#64748b">{tick}%</text>')

    for idx, item in enumerate(top15):
        fname = str(item["feature"])
        gval = float(item["gain_pct"])
        meta = FEATURE_META.get(fname, {"group": "未知", "group_key": "fin"})
        color = "#2563eb" if meta["group_key"] in ("fin", "cash", "notice") else "#059669"
        cy = pad_t + idx * row_h + (row_h - bar_h) / 2
        bw = max(2.0, (gval / max_g) * cw)
        tip = esc(f"{fname} | 分组: {meta['group']} | Gain: {gval:.2f}%")
        parts.append(
            f'<g class="svg-item" data-tip="{tip}">'
            f'<title>{tip}</title>'
            f'<text x="{pad_l - 10}" y="{cy + bar_h * 0.76:.1f}" text-anchor="end" font-size="11" font-family="SFMono-Regular,Menlo,monospace" fill="#1e293b">{esc(fname)}</text>'
            f'<rect x="{pad_l}" y="{cy:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="3" fill="{color}" opacity="0.9"/>'
            f'<text x="{pad_l + bw + 6:.1f}" y="{cy + bar_h * 0.76:.1f}" font-size="11" font-weight="600" fill="#0f172a">{gval:.2f}%</text>'
            f'</g>'
        )

    # Legend (2 colors)
    parts.append(
        f'<rect x="{pad_l}" y="{h - 14}" width="10" height="10" rx="2" fill="#2563eb"/>'
        f'<text x="{pad_l + 15}" y="{h - 5}" font-size="11" fill="#475569">财务/现金流/预告特征</text>'
        f'<rect x="{pad_l + 165}" y="{h - 14}" width="10" height="10" rx="2" fill="#059669"/>'
        f'<text x="{pad_l + 180}" y="{h - 5}" font-size="11" fill="#475569">规则/监管/治理与尾部风险</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_svg_decile_cal(deciles: list[dict[str, Any]]) -> str:
    w, h = 860, 295
    pad_l, pad_r, pad_t, pad_b = 58, 36, 44, 48
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    max_y = max(max(float(d["actual_rate_pct"]), float(d["mean_pred_pct"])) for d in deciles) * 1.18
    step_x = cw / len(deciles)
    bar_w = step_x * 0.48

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Fold1+2 分位校准图">',
        '<defs><linearGradient id="predAreaGrad" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#d97706" stop-opacity="0.28"/>'
        '<stop offset="100%" stop-color="#d97706" stop-opacity="0.02"/>'
        '</linearGradient></defs>',
        f'<text x="{pad_l}" y="22" font-size="13" font-weight="700" fill="#0f172a">图 2 · Fold1+2 (2024–2025, N=122,029) 十分位校准：预测均值 vs 实际违约率 (%)</text>',
    ]
    for tick in (0, 5, 10, 15, 20):
        if tick > max_y + 1:
            continue
        gy = pad_t + ch - (tick / max_y) * ch
        stroke = "#64748b" if tick == 0 else "#e2e8f0"
        sw = "1.4" if tick == 0 else "1"
        dash = "" if tick == 0 else ' stroke-dasharray="3,3"'
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{tick}%</text>')

    line_pts: list[tuple[float, float]] = []
    for idx, d in enumerate(deciles):
        dec = int(d["decile"])
        act = float(d["actual_rate_pct"])
        pred = float(d["mean_pred_pct"])
        cx = pad_l + idx * step_x + step_x / 2
        by = pad_t + ch - (act / max_y) * ch
        bh = max(1.5, (act / max_y) * ch)
        py = pad_t + ch - (pred / max_y) * ch
        line_pts.append((cx, py))
        tip = esc(
            f"Decile {dec} | 样本={int(d['n']):,} | ST阳性={int(d['pos'])} | "
            f"预测均值={pred:.3f}% | 实际发生率={act:.3f}%"
        )
        parts.append(
            f'<g class="svg-item" data-tip="{tip}">'
            f'<title>{tip}</title>'
            f'<rect x="{cx - bar_w / 2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="#2563eb" opacity="0.86"/>'
            f'<text x="{cx:.1f}" y="{h - pad_b + 17}" text-anchor="middle" font-size="11" fill="#334155">D{dec}</text>'
        )
        if dec >= 8:
            parts.append(
                f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">{act:.2f}%</text>'
            )
        parts.append("</g>")

    poly_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in line_pts)
    area_str = f"{line_pts[0][0]:.1f},{pad_t + ch:.1f} " + poly_str + f" {line_pts[-1][0]:.1f},{pad_t + ch:.1f}"
    parts.append(f'<polygon points="{area_str}" fill="url(#predAreaGrad)"/>')
    parts.append(f'<polyline points="{poly_str}" fill="none" stroke="#d97706" stroke-width="2.4" stroke-linejoin="round"/>')
    for idx, (cx, py) in enumerate(line_pts):
        d = deciles[idx]
        tip = esc(f"Decile {int(d['decile'])} 预测均值: {float(d['mean_pred_pct']):.3f}%")
        parts.append(
            f'<circle class="svg-item" data-tip="{tip}" cx="{cx:.1f}" cy="{py:.1f}" r="4" fill="#d97706" stroke="#ffffff" stroke-width="1.6">'
            f'<title>{tip}</title></circle>'
        )

    parts.append(
        f'<rect x="{pad_l}" y="29" width="10" height="10" rx="2" fill="#2563eb"/>'
        f'<text x="{pad_l + 15}" y="38" font-size="11" fill="#475569">实际 12M ST 发生率（D10=18.57%，D1-D5 均 &lt;0.13%）</text>'
        f'<line x1="{pad_l + 325}" y1="34" x2="{pad_l + 345}" y2="34" stroke="#d97706" stroke-width="2.4"/>'
        f'<text x="{pad_l + 350}" y="38" font-size="11" fill="#475569">模型预测概率均值</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_svg_backtest(strategies: list[dict[str, Any]]) -> str:
    # Exclude Base_400 (0.00) or show non-base 6 strategies cleanly
    items = [s for s in strategies if s["strategy"] != "Base_400"]
    label_map = {
        "Final_Drop_Top5_Refill400": "Final Top5% 补足400",
        "Final_Drop_Top5_NoRefill": "Final Top5% 不补足",
        "Final_Drop_Blacklist_NoRefill": "Final 主黑名单 不补足",
        "Simple_Drop_Top5_Refill400": "Simple 5指标 补足400",
        "SizeDrop_MatchedN_Refill400": "等市值剔除 补足400",
        "SizeDrop_MatchedN_NoRefill": "等市值剔除 不补足",
    }
    color_map = {
        "Final_Drop_Top5_Refill400": "#059669",
        "Final_Drop_Top5_NoRefill": "#059669",
        "Final_Drop_Blacklist_NoRefill": "#059669",
        "Simple_Drop_Top5_Refill400": "#2563eb",
        "SizeDrop_MatchedN_Refill400": "#64748b",
        "SizeDrop_MatchedN_NoRefill": "#64748b",
    }
    w, h = 860, 290
    pad_l, pad_r, pad_t, pad_b = 58, 30, 44, 54
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    vals = [float(x["excess_ann_pct"]) for x in items]
    max_y = max(max(vals) * 1.22, 2.2)
    min_y = min(min(vals) - 0.3, 0.0)
    span_y = max_y - min_y
    y0 = pad_t + (max_y / span_y) * ch

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="868008.WI 策略年化超额收益对比">',
        f'<text x="{pad_l}" y="22" font-size="13" font-weight="700" fill="#0f172a">图 3 · 868008.WI 微盘股 2024-01~2026-07 年化超额收益 vs Base_400（%）</text>',
    ]
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0):
        if tick > max_y or tick < min_y:
            continue
        gy = pad_t + ((max_y - tick) / span_y) * ch
        stroke = "#64748b" if tick == 0 else "#e2e8f0"
        sw = "1.4" if tick == 0 else "1"
        dash = "" if tick == 0 else ' stroke-dasharray="3,3"'
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{tick:+.1f}%</text>')

    step_x = cw / len(items)
    bar_w = min(56.0, step_x * 0.54)
    for idx, s in enumerate(items):
        name = s["strategy"]
        ex = float(s["excess_ann_pct"])
        st12 = int(s["hit_12m_st_trades"])
        st1 = int(s["hit_1m_st_trades"])
        turn = float(s["ann_turnover_pct"])
        cx = pad_l + idx * step_x + step_x / 2
        if ex >= 0:
            by = pad_t + ((max_y - ex) / span_y) * ch
            bh = max(2.0, y0 - by)
            val_y = by - 7
        else:
            by = y0
            bh = max(2.0, ((0 - ex) / span_y) * ch)
            val_y = by + bh + 13
        col = color_map.get(name, "#2563eb")
        lbl = label_map.get(name, name)
        tip = esc(
            f"{lbl} | 年化超额={ex:+.2f}% | 年换手={turn:.1f}% | 12M ST命中={st12}笔 (1M={st1}笔)"
        )
        parts.append(
            f'<g class="svg-item" data-tip="{tip}">'
            f'<title>{tip}</title>'
            f'<rect x="{cx - bar_w / 2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.9"/>'
            f'<text x="{cx:.1f}" y="{val_y:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">{ex:+.2f}%</text>'
            f'<text x="{cx:.1f}" y="{h - pad_b + 17}" text-anchor="middle" font-size="10.5" fill="#334155">{esc(lbl)}</text>'
            f'<text x="{cx:.1f}" y="{h - pad_b + 32}" text-anchor="middle" font-size="10" fill="#64748b">ST12m={st12}笔</text>'
            f'</g>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_svg_barra(barra_data: dict[str, Any]) -> str:
    blk_style = barra_data["Final_Drop_Blacklist_NoRefill"]["style_model"]
    factors = sorted(blk_style["factors"], key=lambda x: abs(float(x["contrib_ann_pct"])), reverse=True)[:10]
    w, h = 860, 325
    pad_l, pad_r, pad_t, pad_b = 185, 72, 46, 36
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    max_abs = max(max(abs(float(f["contrib_ann_pct"])) for f in factors) * 1.18, 2.5)
    min_x, max_x = -max_abs * 0.45, max_abs
    span_x = max_x - min_x
    x0 = pad_l + ((0.0 - min_x) / span_x) * cw

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Barra CNE6 风格归因发散图">',
        f'<text x="{pad_l}" y="22" font-size="13" font-weight="700" fill="#0f172a">图 4 · Final_Drop_Blacklist_NoRefill 的 Barra CNE6 Top-10 风格年化归因（%）</text>',
        f'<text x="{w - pad_r}" y="22" text-anchor="end" font-size="11" fill="#64748b">Style Alpha = {float(blk_style["alpha_ann_pct"]):+.2f}% (NW-t={float(blk_style["alpha_nw_t"]):.2f}, R²={float(blk_style["r2"]):.3f})</text>',
    ]
    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        if tick < min_x - 0.05 or tick > max_x + 0.05:
            continue
        gx = pad_l + ((tick - min_x) / span_x) * cw
        stroke = "#64748b" if tick == 0 else "#e2e8f0"
        sw = "1.4" if tick == 0 else "1"
        dash = "" if tick == 0 else ' stroke-dasharray="3,3"'
        parts.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{h - pad_b}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{gx:.1f}" y="{h - pad_b + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">{tick:+.1f}%</text>')

    row_h = ch / len(factors)
    bar_h = min(16.0, row_h * 0.64)
    for idx, f in enumerate(factors):
        name = str(f["name"])
        contrib = float(f["contrib_ann_pct"])
        beta = float(f["beta"])
        nwt = float(f["nw_t"])
        cy = pad_t + idx * row_h + (row_h - bar_h) / 2
        gx = pad_l + ((contrib - min_x) / span_x) * cw
        if contrib >= 0:
            bx = x0
            bw = max(2.0, gx - x0)
            col = "#059669"
            lbl_x = bx + bw + 6
            anchor = "start"
        else:
            bx = gx
            bw = max(2.0, x0 - gx)
            col = "#dc2626"
            lbl_x = bx - 6
            anchor = "end"
        tip = esc(f"{name} | 年化贡献={contrib:+.4f}% | Beta={beta:+.4f} | NW-t={nwt:+.2f}")
        parts.append(
            f'<g class="svg-item" data-tip="{tip}">'
            f'<title>{tip}</title>'
            f'<text x="{pad_l - 10}" y="{cy + bar_h * 0.76:.1f}" text-anchor="end" font-size="11" font-family="SFMono-Regular,Menlo,monospace" fill="#1e293b">{esc(name)}</text>'
            f'<rect x="{bx:.1f}" y="{cy:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="3" fill="{col}" opacity="0.88"/>'
            f'<text x="{lbl_x:.1f}" y="{cy + bar_h * 0.76:.1f}" text-anchor="{anchor}" font-size="10.5" font-weight="600" fill="#0f172a">{contrib:+.2f}%</text>'
            f'</g>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def build_html() -> Path:
    oos_path = METRIC_DIR / "final_v1_oos_eval.json"
    bt_path = METRIC_DIR / "final_v1_868008_backtest.json"
    daily_files = sorted(
        p for p in DAILY_DIR.glob("*_st_risk_final_v1.csv")
        if p.name[:8].isdigit()
    )
    if not oos_path.exists() or not bt_path.exists() or not daily_files:
        raise FileNotFoundError("Missing outputs/metrics or outputs/daily artifacts required to build HTML manual.")

    oos = json.loads(oos_path.read_text(encoding="utf-8"))
    bt = json.loads(bt_path.read_text(encoding="utf-8"))
    latest_daily = daily_files[-1]
    daily_df = pd.read_csv(latest_daily, dtype={"S_INFO_WINDCODE": str}, keep_default_na=False)

    asof_date = str(daily_df["asof_date"].iloc[0]) if not daily_df.empty else latest_daily.name[:8]
    n_stocks = len(daily_df)
    n_top5 = int((daily_df["is_top5"].astype(int) == 1).sum())
    bl_df = daily_df[daily_df["is_blacklist"].astype(int) == 1].sort_values("prob_st_12m", ascending=False).copy()
    div_df = daily_df[daily_df["is_div_warning"].astype(int) == 1].sort_values("prob_st_12m", ascending=False).copy()
    drift_cnt = int(((daily_df["is_top5"].astype(int) == 1) & (daily_df["simple_rank_pct"].astype(float) >= 0.95)).sum())
    drift_pct = drift_cnt / max(n_top5, 1) * 100.0

    gain_map = {x["feature"]: float(x["gain_pct"]) for x in oos["feature_importance_gain_pct"]}

    # Key OOS metrics lookup
    fold_lookup = {(r["fold"], r["model"]): r for r in oos["fold_metrics"]}
    f12_final = fold_lookup[("Fold1_plus_2", "final_v1")]
    f12_simple = fold_lookup[("Fold1_plus_2", "simple_5dim")]
    bt_lookup = {s["strategy"]: s for s in bt["strategies"]}
    bt_base = bt_lookup["Base_400"]
    bt_blk = bt_lookup["Final_Drop_Blacklist_NoRefill"]
    bt_top5_nr = bt_lookup["Final_Drop_Top5_NoRefill"]
    blk_barra = bt["barra_attribution"]["Final_Drop_Blacklist_NoRefill"]
    drop_12m_pct = (1.0 - int(bt_blk["hit_12m_st_trades"]) / max(int(bt_base["hit_12m_st_trades"]), 1)) * 100.0
    drop_1m_pct = (1.0 - int(bt_blk["hit_1m_st_trades"]) / max(int(bt_base["hit_1m_st_trades"]), 1)) * 100.0

    # Load Base_200 & switchable 6m/3m summary metrics for Section 3 & Section 5
    b200_path = METRIC_DIR / "final_v1_base200_backtest.json"
    b200 = json.loads(b200_path.read_text(encoding="utf-8")) if b200_path.exists() else {}
    bw_path = METRIC_DIR / "final_v1_base200_biweekly_backtest.json"
    bw200 = json.loads(bw_path.read_text(encoding="utf-8")) if bw_path.exists() else {}
    exp_sh_path = METRIC_DIR / "exp_short_horizon_base200.json"
    exp_sh = json.loads(exp_sh_path.read_text(encoding="utf-8")) if exp_sh_path.exists() else {}

    horizon_rows_html: list[str] = []
    for h_lbl, tag_name, req_emb, feat_desc, trig_desc, usage_desc in (
        ("12m (默认)", "final_v1", "366 天", "35 特征", "Top-5% | R1 | R2 | R4", "长持低换手/零容忍远期戴帽底仓"),
        ("6m (主力首选)", "final_6m_v1", "181 天", "35 + days_to_apr30", "prob >= 5% | R1 | R2 | R4", "常规微盘/中小盘月频风控主推"),
        ("3m (高频备选)", "final_3m_v1", "91 天", "35 + days_to_apr30", "prob >= 3% | R1 | R2 | R4", "周频/高换手/满仓补足激进增强"),
    ):
        ev_p = METRIC_DIR / f"{tag_name}_oos_eval.json"
        d_p = DAILY_DIR / f"{latest_daily.name[:8]}_st_risk_{tag_name}.csv"
        if not ev_p.exists():
            continue
        ev_d = json.loads(ev_p.read_text(encoding="utf-8"))
        f12_r = next(r for r in ev_d["fold_metrics"] if r["fold"] == "Fold1_plus_2" and r["model"] == tag_name)
        bl_cnt_str = "—"
        if d_p.exists():
            d_sub = pd.read_csv(d_p, keep_default_na=False)
            bl_cnt_str = f"{int(d_sub['is_blacklist'].astype(int).sum())} 只"
        cls_h = ' class="row-hi"' if tag_name == "final_6m_v1" else ""
        horizon_rows_html.append(
            f"<tr{cls_h}>"
            f"<td><strong>{esc(h_lbl)}</strong></td>"
            f"<td><code>{esc(ev_d['model_version'])}</code></td>"
            f"<td>{esc(feat_desc)}</td>"
            f"<td><code>{esc(trig_desc)}</code></td>"
            f'<td class="num strong">{float(f12_r["recall_5pct_cs_mean"]) * 100.0:.2f}%</td>'
            f'<td class="num">{float(f12_r["roc_auc"]):.4f}</td>'
            f'<td class="num">{esc(bl_cnt_str)}</td>'
            f"<td>{esc(usage_desc)}</td>"
            f"</tr>"
        )

    b200_rows_html: list[str] = []
    if b200:
        for s in b200["strategies"]:
            is_hi = s["strategy"] in ("Final_Drop_Blacklist_NoRefill", "Final_Drop_Blacklist_Refill200", "Final_Drop_Top5_NoRefill")
            cls_b = ' class="row-hi"' if is_hi else (' class="summary-row"' if s["strategy"] == "Base_200" else "")
            b200_rows_html.append(
                f"<tr{cls_b}>"
                f'<td><code>{esc(s["strategy"])}</code></td>'
                f'<td class="num">{fmt_num(s["avg_holdings"], 1)}</td>'
                f'<td class="num">{fmt_num(s["ann_ret_pct"], 2, "%")}</td>'
                f'<td class="num strong">{fmt_num(s["excess_ann_pct"], 2, "%", signed=True)}</td>'
                f'<td class="num">{fmt_num(s["sharpe"], 3)}</td>'
                f'<td class="num">{int(s["hit_1m_st_trades"])} / {int(s["hit_12m_st_trades"])}</td>'
                f'<td class="num">{int(s["sell_defer_days"])} 天</td>'
                f'<td class="num">{int(s["delist_writeoffs"])} 次</td>'
                f"</tr>"
            )
    if exp_sh:
        for row in exp_sh.get("part2_base200_backtest", []):
            if row["strategy"] in ("6MCal_Prob5pct_NoRefill", "6MCal_Prob5pct_R124_Refill", "3MCal_Prob3pct_NoRefill", "3MCal_Prob3pct_R124_Refill"):
                b200_rows_html.append(
                    f'<tr class="row-hi">'
                    f'<td><code>{esc(row["strategy"])}</code></td>'
                    f'<td class="num">{fmt_num(row["avg_holdings"], 1)}</td>'
                    f'<td class="num">{fmt_num(row["ann_ret_pct"], 2, "%")}</td>'
                    f'<td class="num strong">{fmt_num(row["excess_ann_pct"], 2, "%", signed=True)}</td>'
                    f'<td class="num">{fmt_num(row["sharpe"], 3)}</td>'
                    f'<td class="num">{int(row["hit_1m_st_trades"])} / {int(row["hit_12m_st_trades"])}</td>'
                    f'<td class="num">{int(row["sell_defer_days"])} 天</td>'
                    f'<td class="num">{int(row["delist_writeoffs"])} 次</td>'
                    f"</tr>"
                )
    if bw200:
        for row in bw200.get("strategies", []):
            if row["strategy"] in (
                "Base_200_Biweekly",
                "6m_BL_Hyst5_7_Refill200",
                "12m_BL_Hyst5_3_NoRefill",
                "12m_Pool200_Drop50_Hyst_Hold150",
            ):
                cls_bw = ' class="summary-row"' if row["strategy"] == "Base_200_Biweekly" else ' class="row-hi"'
                b200_rows_html.append(
                    f"<tr{cls_bw}>"
                    f'<td><code>{esc(row["strategy"])}</code> (双周)</td>'
                    f'<td class="num">{fmt_num(row["avg_holdings"], 1)}</td>'
                    f'<td class="num">{fmt_num(row["ann_ret_pct"], 2, "%")}</td>'
                    f'<td class="num strong">{fmt_num(row["excess_ann_pct"], 2, "%", signed=True)}</td>'
                    f'<td class="num">{fmt_num(row["sharpe"], 3)}</td>'
                    f'<td class="num">{int(row["hit_1p_biweekly_st"])} / {int(row["hit_12m_st_trades"])}</td>'
                    f'<td class="num">{int(row["sell_defer_days"])} 天</td>'
                    f'<td class="num">{int(row["delist_writeoffs"])} 次</td>'
                    f"</tr>"
                )

    # Build 4 inline SVGs
    svg1 = _build_svg_feat_gain(oos["feature_importance_gain_pct"])
    svg2 = _build_svg_decile_cal(oos["decile_calibration_f12"])
    svg3 = _build_svg_backtest(bt["strategies"])
    svg4 = _build_svg_barra(bt["barra_attribution"])

    # Section 1: 35 Feature rows
    feat_rows_html: list[str] = []
    for idx, fname in enumerate(FINAL_FEATURES, 1):
        meta = FEATURE_META[fname]
        gval = gain_map.get(fname, 0.0)
        g_str = f"{gval:.2f}%" if gval >= 0.01 else "<0.01%"
        feat_rows_html.append(
            f'<tr data-group="{esc(meta["group_key"])}" data-search="{esc((fname + " " + meta["group"] + " " + meta["formula"] + " " + meta["source"]).lower())}">'
            f'<td class="num muted">{idx}</td>'
            f'<td><code>{esc(fname)}</code></td>'
            f'<td><span class="tag tag-{esc(meta["group_key"])}">{esc(meta["group"])}</span></td>'
            f'<td class="num strong">{esc(g_str)}</td>'
            f'<td>{esc(meta["formula"])}</td>'
            f'<td class="muted">{esc(meta["source"])}</td>'
            f'</tr>'
        )

    # Section 2: Fold rows, Bootstrap rows, Track rows, Decile rows
    fold_rows_html: list[str] = []
    for r in oos["fold_metrics"]:
        is_best = r["model"] == "final_v1"
        cls = ' class="row-hi"' if is_best else ""
        fold_rows_html.append(
            f"<tr{cls}>"
            f'<td>{esc(r["fold"])}</td>'
            f'<td><code>{esc(r["model"])}</code></td>'
            f'<td class="num">{int(r["n"]):,}</td>'
            f'<td class="num">{int(r["pos"]):,}</td>'
            f'<td class="num">{fmt_num(r["base_rate_pct"], 2, "%")}</td>'
            f'<td class="num strong">{fmt_num(r["recall_5pct_cs_mean"], 2, "%")}</td>'
            f'<td class="num">{fmt_num(r["recall_10pct_cs_mean"], 2, "%")}</td>'
            f'<td class="num strong">{fmt_num(r["pr_auc"], 4)}</td>'
            f'<td class="num">{fmt_num(r["roc_auc"], 4)}</td>'
            f'<td class="num">{fmt_num(r["brier"], 4)}</td>'
            f"</tr>"
        )

    boot_rows_html: list[str] = []
    for fkey in ("Fold1_2024_OOS", "Fold2_2025_OOS", "Fold1_plus_2", "Fold3_2026_H1_YTD"):
        bdata = oos["oos_cluster_bootstrap"][fkey]
        m_fin = bdata["models"]["prob_st_12m"]
        p_leg = bdata["paired_diffs"]["prob_st_12m__minus__prob_legacy_v4"]["recall_5pct"]
        p_sim = bdata["paired_diffs"]["prob_st_12m__minus__simple_risk_score"]["recall_5pct"]
        r5 = m_fin["recall_5pct"]
        pr = m_fin["pr_auc"]
        boot_rows_html.append(
            f"<tr>"
            f"<td><strong>{esc(fkey)}</strong></td>"
            f'<td class="num">{fmt_num(r5["point"] * 100.0, 2, "%")} [{fmt_num(r5["ci_low"] * 100.0, 2, "%")}, {fmt_num(r5["ci_high"] * 100.0, 2, "%")}]</td>'
            f'<td class="num">{fmt_num(pr["point"], 4)} [{fmt_num(pr["ci_low"], 4)}, {fmt_num(pr["ci_high"], 4)}]</td>'
            f'<td class="num">{fmt_num(p_leg["point"] * 100.0, 2, "pp", signed=True)} (p={fmt_num(p_leg["p_val"], 3)})</td>'
            f'<td class="num">{fmt_num(p_sim["point"] * 100.0, 2, "pp", signed=True)} (p={fmt_num(p_sim["p_val"], 3)})</td>'
            f"</tr>"
        )

    track_rows_html: list[str] = []
    for r in oos["track_diagnostics_f12"]:
        cls = ' class="summary-row"' if r["slice_name"] == "全部阳性样本" else ""
        track_rows_html.append(
            f"<tr{cls}>"
            f'<td>{esc(r["slice_name"])}</td>'
            f'<td class="num">{int(r["pos_samples"]):,}</td>'
            f'<td class="num">{int(r["uniq_stocks"]):,}</td>'
            f'<td class="num strong">{fmt_num(r["recall_top5_pct"], 2, "%")}</td>'
            f'<td class="num">{fmt_num(r["recall_top10_pct"], 2, "%")}</td>'
            f"</tr>"
        )

    # Section 3: Backtest, RandomPersist, Block Bootstrap & Barra tables
    bt_rows_html: list[str] = []
    for s in bt["strategies"]:
        is_hi = s["strategy"] in ("Final_Drop_Blacklist_NoRefill", "Final_Drop_Top5_NoRefill", "Final_Drop_Top5_Refill400")
        cls = ' class="row-hi"' if is_hi else (' class="summary-row"' if s["strategy"] == "Base_400" else "")
        bt_rows_html.append(
            f"<tr{cls}>"
            f'<td><code>{esc(s["strategy"])}</code></td>'
            f'<td class="num">{fmt_num(s["avg_holdings"], 1)}</td>'
            f'<td class="num">{fmt_num(s["ann_ret_pct"], 2, "%")}</td>'
            f'<td class="num strong">{fmt_num(s["excess_ann_pct"], 2, "%", signed=True)}</td>'
            f'<td class="num">{fmt_num(s["sharpe"], 2)}</td>'
            f'<td class="num">{fmt_num(s["max_dd_pct"], 2, "%")}</td>'
            f'<td class="num">{fmt_num(s["ann_turnover_pct"], 1, "%")}</td>'
            f'<td class="num">{int(s["hit_1m_st_trades"])}</td>'
            f'<td class="num">{int(s["hit_12m_st_trades"])}</td>'
            f'<td class="num">{int(s["delist_writeoffs"])}</td>'
            f'<td class="num">{fmt_num(s["median_mv_yi"], 1, "亿")}</td>'
            f"</tr>"
        )

    rp_rows_html: list[str] = []
    for k, v in bt["random_persist_controls"].items():
        ci_lo, ci_hi = v["rand_p05_p95"]
        rp_rows_html.append(
            f"<tr>"
            f"<td><code>{esc(k)}</code></td>"
            f'<td class="num strong">{fmt_num(v["obs_excess_ann_pct"], 2, "%", signed=True)}</td>'
            f'<td class="num">{fmt_num(v["rand_mean_excess_ann_pct"], 2, "%", signed=True)} [{fmt_num(ci_lo, 2, "%")}, {fmt_num(ci_hi, 2, "%")}]</td>'
            f'<td class="num">{fmt_num(v["excess_p_one_sided"], 4)}</td>'
            f'<td class="num">{int(v["obs_st12"])} vs {fmt_num(v["rand_mean_st12"], 1)} (p={fmt_num(v["st12_p_one_sided"], 4)})</td>'
            f"</tr>"
        )

    bb_rows_html: list[str] = []
    for k, v in bt["block_bootstrap"].items():
        ea = v["excess_a_ann_pct"]
        sa = v["style_alpha_ann_pct"]
        diff = v.get("diff_a_minus_b_ann_pct")
        diff_str = f'{fmt_num(diff["point"], 2, "%", signed=True)} [{fmt_num(diff["ci_low"], 2, "%")}, {fmt_num(diff["ci_high"], 2, "%")}] (p={fmt_num(diff["p_val"], 3)})' if diff else "—"
        bb_rows_html.append(
            f"<tr>"
            f"<td><code>{esc(k)}</code></td>"
            f'<td class="num">{fmt_num(ea["point"], 2, "%", signed=True)} [{fmt_num(ea["ci_low"], 2, "%")}, {fmt_num(ea["ci_high"], 2, "%")}]</td>'
            f'<td class="num">{esc(diff_str)}</td>'
            f'<td class="num">{fmt_num(sa["point"], 2, "%", signed=True)} [{fmt_num(sa["ci_low"], 2, "%")}, {fmt_num(sa["ci_high"], 2, "%")}] (p={fmt_num(sa["p_val"], 3)})</td>'
            f"</tr>"
        )

    # Section 4: Daily interactive tables (335 Blacklist + 23 DivWarn)
    def _render_daily_rows(df_sub: pd.DataFrame) -> list[str]:
        rows: list[str] = []
        for idx, (_, r) in enumerate(df_sub.iterrows(), 1):
            code = str(r["S_INFO_WINDCODE"])
            name = str(r["S_INFO_NAME"])
            board = str(r["S_INFO_LISTBOARDNAME"]) or "—"
            ind = str(r["industry_l1"]) or "—"
            prob = float(r["prob_st_12m"]) * 100.0
            rank_pct = float(r["risk_rank_pct"]) * 100.0
            is_top5 = int(r["is_top5"])
            is_susp = int(r["is_suspended"])
            rhit = int(r["rule_hit_count"])
            rflags = str(r["rule_flags"]).strip() or "—"
            reasons = str(r["top_risk_reasons"]).strip() or "—"
            tier = str(r["risk_tier"])
            is_growth = "1" if any(k in board for k in ("创业", "科创", "北")) else "0"
            search_blob = f"{code} {name} {board} {ind} {rflags} {reasons} {tier}".lower()
            tier_cls = "tag-red" if is_top5 == 1 else "tag-amber"
            susp_badge = ' <span class="badge-susp">停牌</span>' if is_susp == 1 else ""
            rows.append(
                f'<tr data-top5="{is_top5}" data-rule="{1 if rhit > 0 else 0}" data-growth="{is_growth}" data-susp="{is_susp}" data-search="{esc(search_blob)}">'
                f'<td class="num muted">{idx}</td>'
                f'<td><code>{esc(code)}</code></td>'
                f'<td><strong>{esc(name)}</strong>{susp_badge}</td>'
                f'<td>{esc(board)}</td>'
                f'<td>{esc(ind)}</td>'
                f'<td class="num strong">{prob:.2f}%</td>'
                f'<td class="num">{rank_pct:.2f}%</td>'
                f'<td><span class="tag {tier_cls}">{esc(tier)}</span></td>'
                f'<td><code>{esc(rflags)}</code></td>'
                f'<td class="reason-col">{esc(reasons)}</td>'
                f'</tr>'
            )
        return rows

    bl_rows_html = _render_daily_rows(bl_df)
    div_rows_html = _render_daily_rows(div_df)

    # Verification: exact row counts before writing
    assert len(feat_rows_html) == 35, f"Expected 35 feature rows, got {len(feat_rows_html)}"
    assert len(bl_rows_html) == len(bl_df), "Blacklist row count mismatch"
    assert len(div_rows_html) == len(div_df), "DivWarn row count mismatch"

    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>{esc(MODEL_VERSION)} · A股 ST/*ST 前瞻风险模型操作手册与实证报告</title>
<style>
:root {{
  --bg: #f8fafc;
  --card: #ffffff;
  --ink: #0f172a;
  --muted: #64748b;
  --line: #e2e8f0;
  --primary: #2563eb;
  --emerald: #059669;
  --amber: #d97706;
  --red: #dc2626;
  --purple: #7c3aed;
  --teal: #0d9488;
  --radius: 12px;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  font-size: 14px;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
}}
code, pre {{
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
}}
code {{
  background: #f1f5f9;
  color: #1e293b;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 12.5px;
}}
.topbar {{
  position: sticky;
  top: 0;
  z-index: 40;
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line);
}}
.topbar-inner {{
  max-width: 1320px;
  margin: 0 auto;
  padding: 10px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}}
.brand {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 700;
  color: var(--ink);
  font-size: 14px;
}}
.brand-dot {{
  width: 10px;
  height: 10px;
  border-radius: 999px;
  background: var(--primary);
}}
.nav-links {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}
.nav-links a {{
  text-decoration: none;
  color: #334155;
  font-size: 12.5px;
  font-weight: 500;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid transparent;
  transition: all 0.15s;
}}
.nav-links a:hover {{
  color: var(--primary);
  background: #eff6ff;
  border-color: #bfdbfe;
}}
.nav-status {{
  font-size: 12px;
  color: var(--muted);
  background: #f1f5f9;
  padding: 4px 10px;
  border-radius: 999px;
}}
.wrap {{
  max-width: 1320px;
  margin: 0 auto;
  padding: 24px 24px 56px;
}}
.hero {{
  background: var(--card);
  border: 1px solid var(--line);
  border-left: 5px solid var(--primary);
  border-radius: var(--radius);
  padding: 24px 28px;
  box-shadow: var(--shadow);
  margin-bottom: 20px;
}}
.kicker {{
  display: inline-block;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--primary);
  background: #eff6ff;
  padding: 3px 10px;
  border-radius: 999px;
  margin-bottom: 10px;
}}
.hero h1 {{
  margin: 0 0 8px;
  font-size: 24px;
  line-height: 1.3;
  letter-spacing: -0.01em;
}}
.hero p {{
  margin: 0 0 14px;
  color: #334155;
  max-width: 980px;
}}
.meta-chips {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}
.chip {{
  font-size: 12px;
  color: #334155;
  background: #f8fafc;
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 3px 11px;
}}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 14px;
  margin-bottom: 20px;
}}
.kpi-card {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow);
}}
.kpi-label {{
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 4px;
}}
.kpi-val {{
  font-size: 23px;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
  margin-bottom: 4px;
}}
.kpi-sub {{
  font-size: 12px;
  color: #475569;
}}
.c-blue {{ color: var(--primary); }}
.c-green {{ color: var(--emerald); }}
.c-amber {{ color: var(--amber); }}
.c-red {{ color: var(--red); }}
.callout {{
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-left: 4px solid var(--amber);
  border-radius: var(--radius);
  padding: 14px 18px;
  margin-bottom: 22px;
  font-size: 13.5px;
}}
.callout.info {{
  background: #eff6ff;
  border-color: #bfdbfe;
  border-left-color: var(--primary);
}}
.callout.ok {{
  background: #ecfdf5;
  border-color: #a7f3d0;
  border-left-color: var(--emerald);
}}
.card {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 22px 24px;
  box-shadow: var(--shadow);
  margin-bottom: 22px;
}}
.card h2 {{
  margin: 0 0 6px;
  font-size: 18px;
  display: flex;
  align-items: center;
  gap: 10px;
}}
.sec-num {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border-radius: 8px;
  background: #eff6ff;
  color: var(--primary);
  font-size: 13px;
  font-weight: 800;
}}
.sec-desc {{
  margin: 0 0 16px;
  color: var(--muted);
  font-size: 13.5px;
}}
.sub-title {{
  margin: 20px 0 10px;
  font-size: 14.5px;
  font-weight: 700;
  color: #1e293b;
}}
.grid-2 {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}}
@media (max-width: 960px) {{
  .grid-2 {{ grid-template-columns: 1fr; }}
}}
.mini-card {{
  background: #f8fafc;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 14px 16px;
}}
.mini-card h3 {{
  margin: 0 0 8px;
  font-size: 14px;
  color: var(--ink);
}}
.formula-box {{
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 10px;
  padding: 14px 18px;
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
  font-size: 12.5px;
  line-height: 1.7;
  overflow-x: auto;
  margin-bottom: 16px;
  position: relative;
}}
.copy-btn {{
  position: absolute;
  top: 10px;
  right: 10px;
  background: #334155;
  color: #f8fafc;
  border: 1px solid #475569;
  border-radius: 6px;
  padding: 3px 10px;
  font-size: 11.5px;
  cursor: pointer;
}}
.copy-btn:hover {{ background: #475569; }}
.svg-wrap {{
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px;
  margin-bottom: 18px;
  overflow-x: auto;
}}
.svg-item {{ cursor: pointer; }}
.svg-item:hover {{ opacity: 0.92; }}
.svg-tooltip {{
  position: fixed;
  z-index: 99;
  pointer-events: none;
  display: none;
  max-width: 360px;
  background: rgba(15, 23, 42, 0.94);
  color: #f8fafc;
  padding: 7px 11px;
  border-radius: 8px;
  font-size: 12px;
  line-height: 1.45;
  box-shadow: 0 8px 20px rgba(15, 23, 42, 0.25);
}}
.toolbar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
}}
.search-input {{
  flex: 1 1 240px;
  max-width: 360px;
  padding: 7px 12px;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  font-size: 13px;
  outline: none;
}}
.search-input:focus {{ border-color: var(--primary); box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12); }}
.pill-btn {{
  padding: 5px 11px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: #f8fafc;
  color: #334155;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
}}
.pill-btn.active {{
  background: var(--primary);
  border-color: var(--primary);
  color: #ffffff;
}}
.count-badge {{
  margin-left: auto;
  font-size: 12px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}}
.tabs {{
  display: flex;
  gap: 8px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 14px;
}}
.tab-btn {{
  padding: 8px 16px;
  border: none;
  background: transparent;
  color: var(--muted);
  font-size: 13.5px;
  font-weight: 600;
  cursor: pointer;
  border-bottom: 2px solid transparent;
}}
.tab-btn.active {{
  color: var(--primary);
  border-bottom-color: var(--primary);
}}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; }}
.table-wrap {{
  max-height: 460px;
  overflow: auto;
  border: 1px solid var(--line);
  border-radius: 10px;
}}
.table-wrap.short {{ max-height: 360px; }}
.table-wrap.auto-h {{ max-height: none; }}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}}
th, td {{
  padding: 8px 10px;
  border-bottom: 1px solid #f1f5f9;
  text-align: left;
  vertical-align: top;
}}
th {{
  position: sticky;
  top: 0;
  z-index: 5;
  background: #f8fafc;
  color: #334155;
  font-weight: 700;
  border-bottom: 1px solid var(--line);
  white-space: nowrap;
}}
td.num, th.num {{
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}}
td.strong {{ font-weight: 700; color: var(--ink); }}
td.muted {{ color: var(--muted); }}
td.reason-col {{ min-width: 240px; max-width: 420px; }}
tr:hover td {{ background: #f8fafc; }}
tr.row-hi td {{ background: #eff6ff; }}
tr.summary-row td {{ background: #f1f5f9; font-weight: 700; border-top: 1px solid #cbd5e1; }}
.tag {{
  display: inline-block;
  padding: 1px 8px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  white-space: nowrap;
}}
.tag-fin {{ background: #dbeafe; color: #1d4ed8; }}
.tag-cash {{ background: #e0f2fe; color: #0369a1; }}
.tag-notice {{ background: #fef3c7; color: #b45309; }}
.tag-reg {{ background: #fee2e2; color: #b91c1c; }}
.tag-gov {{ background: #d1fae5; color: #047857; }}
.tag-red {{ background: #fee2e2; color: #b91c1c; }}
.tag-amber {{ background: #fef3c7; color: #b45309; }}
.badge-susp {{
  display: inline-block;
  margin-left: 4px;
  padding: 0 5px;
  border-radius: 4px;
  background: #e2e8f0;
  color: #334155;
  font-size: 11px;
}}
.footer {{
  margin-top: 28px;
  padding-top: 16px;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 12px;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}}
@media print {{
  body {{ background: #ffffff; }}
  .topbar, .toolbar, .copy-btn, .tabs {{ display: none !important; }}
  .tab-panel {{ display: block !important; margin-bottom: 16px; }}
  .table-wrap {{ max-height: none !important; overflow: visible !important; }}
  .card, .hero, .kpi-card, .callout {{ break-inside: avoid; box-shadow: none; }}
  * {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
}}
</style>
</head>
<body>
<div id="svg-tooltip" class="svg-tooltip"></div>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand"><span class="brand-dot"></span><span>st_risk_final · v1 操作与实证手册</span></div>
    <nav class="nav-links">
      <a href="#s1">1. 方法与35特征</a>
      <a href="#s2">2. OOS与诊断</a>
      <a href="#s3">3. 868008与Barra</a>
      <a href="#s4">4. {esc(asof_date)}筛查({len(bl_df)}+{len(div_df)})</a>
      <a href="#s5">5. 生产SOP与组合规则</a>
      <a href="#s6">6. 漂移监控与重训QA</a>
    </nav>
    <div class="nav-status">{n_stocks:,} 正常股 · {len(bl_df)} 主黑名单 · {len(div_df)} R6警示</div>
  </div>
</header>

<main class="wrap">
  <section class="hero">
    <span class="kicker">A 股 ST / *ST / 直接退市 12 个月前瞻风控体系 · 离线单文件操作手册</span>
    <h1>收敛版风险预警系统 <code>{esc(MODEL_VERSION)}</code></h1>
    <p>本手册汇总收敛后独立工程 <code>st_risk_final</code> 的完整方法论、12 核心数据表、35 特征全口径溯源、严格 366 天 Embargo 样本外验证、微盘指数 <code>868008.WI</code> 与极微盘 <code>Base_200</code> 真实 T+1 VWAP 回测与 Barra CNE6 归因、{esc(asof_date)} 最新日全市场筛查明细，以及生产落地与日常运维 SOP。</p>
    <div class="meta-chips">
      <span class="chip">模型公式: <code>0.75×CalibratedLGBM + 0.25×TabLogReg(L2)</code></span>
      <span class="chip">生产训练集: {esc(oos["prod_train_start"])} ~ {esc(oos["prod_train_end"])} ({int(oos["prod_train_rows"]):,} 行 / {int(oos["prod_train_pos"]):,} 阳性)</span>
      <span class="chip">线上/离线一致校验: {int(oos["parity_check"]["checked_cols"])} 列 max|Δ| = {float(oos["parity_check"]["max_abs_diff"]):.1f}</span>
      <span class="chip">最新筛查日: {esc(asof_date)}</span>
      <span class="chip">零外链自包含 HTML</span>
    </div>
  </section>

  <section class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Fold1+2 OOS Top-5% 召回</div>
      <div class="kpi-val c-blue">{fmt_num(f12_final["recall_5pct_cs_mean"], 2, "%")}</div>
      <div class="kpi-sub">122,029 样本 · Top-10% {fmt_num(f12_final["recall_10pct_cs_mean"], 2, "%")}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Fold1+2 PR-AUC / ROC-AUC</div>
      <div class="kpi-val c-blue">{fmt_num(f12_final["pr_auc"], 4)}</div>
      <div class="kpi-sub">ROC-AUC {fmt_num(f12_final["roc_auc"], 4)}（5指标均值 {fmt_num(f12_simple["pr_auc"], 4)}）</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">868008.WI 黑名单年化超额</div>
      <div class="kpi-val c-green">{fmt_num(bt_blk["excess_ann_pct"], 2, "%", signed=True)}</div>
      <div class="kpi-sub">Sharpe {fmt_num(bt_blk["sharpe"], 2)}（基准 {fmt_num(bt_base["sharpe"], 2)}）· 换手 {fmt_num(bt_blk["ann_turnover_pct"], 1, "%")}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">868008 ST 买入命中（12M / 1M）</div>
      <div class="kpi-val c-green">{int(bt_blk["hit_12m_st_trades"])} / {int(bt_blk["hit_1m_st_trades"])} 笔</div>
      <div class="kpi-sub">Base_400 为 {int(bt_base["hit_12m_st_trades"])} / {int(bt_base["hit_1m_st_trades"])} 笔（12M ↓{drop_12m_pct:.1f}% · 1M ↓{drop_1m_pct:.1f}%）</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">日常单日打分 &amp; 漂移温度计</div>
      <div class="kpi-val c-green">{drift_pct:.1f}%</div>
      <div class="kpi-sub">Top5 与 5指标重合 {drift_cnt}/{n_top5}（绿灯 &ge;45%）· NaN=0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">{esc(asof_date)} 生产筛查分布</div>
      <div class="kpi-val c-amber">{len(bl_df)} / {len(div_df)}</div>
      <div class="kpi-sub">主黑名单 {len(bl_df)} 只 · R6 独立分红警示 {len(div_df)} 只</div>
    </div>
  </section>

  <div class="callout">
    <strong>核心定位与诚实边界提醒：</strong>
    <strong>1）收益来源边界：</strong>Barra CNE6 HAC 归因显示 <code>Final_Drop_Blacklist_NoRefill</code> 剔除风格暴露后的纯 Alpha 为 <code>{fmt_num(blk_barra["style_model"]["alpha_ann_pct"], 2, "%", signed=True)}/年 (NW-t={fmt_num(blk_barra["style_model"]["alpha_nw_t"], 2)}, p={fmt_num(blk_barra["style_model"]["alpha_pval"], 3)})</code>，超额主要来自避开高 <code>ResidualVolatility (+2.39%/年)</code> 等尾部雷区，定位为<strong>组合尾部风控护栏</strong>而非独立选股 Alpha 因子；
    <strong>2）规则分离红线：</strong><code>R6_DIVIDEND_RISK</code>（{len(div_df)} 只）仅写入独立 <code>is_div_warning</code>，严禁并入 <code>is_blacklist</code>；
    <strong>3）未进场新板块样本约束：</strong>2026 年 OOS 跨度仅覆盖 H1，跨周期外推需配合第 6 节漂移温度计与每年 5 月重训维持稳定性。
  </div>

  <!-- SECTION 1 -->
  <section id="s1" class="card">
    <h2><span class="sec-num">1</span>收敛方法论、12 核心表与 35 特征全口径溯源</h2>
    <p class="sec-desc">从原研究项目 ~99 个特征、3 模型融合与全量表收敛至 <strong>12 核心数据表 + 35 高纯度特征 + 2 模型融合</strong>，剔除短期高噪波动/换手/月度季节性与 19 个零增益哑变量，消除线上线下口径漂移（41 列一致率 max|Δ|=0.0）。</p>

    <div class="formula-box">
      <div># 融合预测概率与双重护栏（全样本严格保留 gap &ge; Embargo 天数，预测时点 T 仅用 &le; T 已公告数据，T+1 成交）</div>
      <div>prob_st_12m    = 0.75 * CalibratedLGBM.predict_proba(X) + 0.25 * TabularLogReg.predict_proba(X)</div>
      <div>is_blacklist   = is_ml_trigger(Top5% 或 6m&ge;5% / 3m&ge;3%) OR R1_FIN_COMBO OR R2_NEG_EQUITY OR R4_LIAN_DIAOCHA</div>
      <div>is_div_warning = R6_DIVIDEND_RISK  # 独立列，不入主黑名单</div>
    </div>

    <div class="grid-2" style="margin-bottom: 18px;">
      <div class="mini-card">
        <h3>样本、标签与除权停牌口径</h3>
        <ul style="margin: 0; padding-left: 18px; color: #334155;">
          <li><strong>预测目标 <code>y_any</code>：</strong>正常股在 <code>(asof_date, asof_date + 365d]</code> 首次触发 <code>S/Y</code> 或非自愿 <code>T</code> 退市。</li>
          <li><strong>事件日防泄漏：</strong><code>EVENT_DT = min(ANN_DT, ENTRY_DT)</code>（当 <code>ANN_DT &gt; 1990-01-01</code>），防止实施日前公告日泄漏。</li>
          <li><strong>正常池过滤：</strong>剔除已活跃 ST、上市 &lt; 365 天次新、已退市股；<strong>严禁使用 <code>trade_status == "交易"</code></strong>，保留停牌与 <code>XD/XR/N</code>，仅标 <code>is_suspended</code>。</li>
          <li><strong>双重 Embargo：</strong>外层折间及 <code>CalibratedLGBM</code> 内层 3-block Platt OOF 均强制 <code>label_end_date &lt; test_start</code>。</li>
        </ul>
      </div>
      <div class="mini-card">
        <h3>R1 ~ R6 监管规则引擎与入池边界</h3>
        <ul style="margin: 0; padding-left: 18px; color: #334155;">
          <li><strong>R1_FIN_COMBO：</strong>TTM 三利润孰低或近 180 天业绩预告/快报亏损且营收低于板块红线（主板3亿/双创1亿/北0.5亿）&rarr; <strong>进主黑名单</strong>。</li>
          <li><strong>R2_NEG_EQUITY：</strong>最新合并报表或近 180 天业绩快报归母净资产为负 &rarr; <strong>进主黑名单</strong>。</li>
          <li><strong>R3_CONSEC_3Y_LOSS / R5_PRICE_MV_REDLINE：</strong>连续 3 年+三利润孰低亏损（R3）、收盘 &lt; 1.25 元或总市值低于板块红线约 1.284 倍（R5，<code>dist &lt; 0.25</code>）&rarr; 仅计入 <code>rule_hit_count</code>（不直接一票拉黑）。</li>
          <li><strong>R4_LIAN_DIAOCHA：</strong>近 730 天被证监会立案调查在途（已出处罚/结案需满 60 天冷静期解除）&rarr; <strong>进主黑名单</strong>。</li>
          <li><strong>R6_DIVIDEND_RISK：</strong>仅用 <code>ASHAREDIVIDEND/REPO</code>（不进 ML、不计入 <code>rule_hit_count</code>）评估分红不达标且无研发豁免 &rarr; <strong>仅写 <code>is_div_warning</code></strong>。</li>
        </ul>
      </div>
    </div>

    <div class="svg-wrap">
      {svg1}
    </div>

    <h3 class="sub-title">35 个入模特征全口径溯源表（支持关键字搜索与分组筛选）</h3>
    <div class="toolbar">
      <input id="feat-search" class="search-input" type="search" placeholder="搜索特征名、公式口径或 Wind 数据表（如 cash / ILLEGALITY / 截尾）..."/>
      <button class="pill-btn active" data-feat-filter="all">全部 (35)</button>
      <button class="pill-btn" data-feat-filter="fin">财务红线 (10)</button>
      <button class="pill-btn" data-feat-filter="cash">盈利现金 (7)</button>
      <button class="pill-btn" data-feat-filter="notice">预告预约 (4)</button>
      <button class="pill-btn" data-feat-filter="reg">监管立案 (6)</button>
      <button class="pill-btn" data-feat-filter="gov">治理尾部汇总 (8)</button>
      <span id="feat-count" class="count-badge">显示 35 / 35 个特征</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="num">#</th>
            <th>特征名</th>
            <th>分组</th>
            <th class="num">生产 Gain%</th>
            <th>公式、截尾与缺失值口径</th>
            <th>Wind 数据表与 PIT 可见字段</th>
          </tr>
        </thead>
        <tbody id="tbody-features">
          {''.join(feat_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 2 -->
  <section id="s2" class="card">
    <h2><span class="sec-num">2</span>严格 Embargo 样本外验证、校准曲线与赛道诊断</h2>
    <p class="sec-desc">跨 Fold1 (2024)、Fold2 (2025)、Fold3 (2026 H1) 严守 &ge;366 天 Embargo。<code>final_v1</code> 在精简 64 个特征后与原版 <code>legacy_v4</code> 性能统计等价（Fold1+2 差 -0.54pp, p=0.590），且 Fold1+2 PR-AUC（{fmt_num(f12_final["pr_auc"], 4)}）显著优于纯线性与 5 指标简单打分（{fmt_num(f12_simple["pr_auc"], 4)}）。</p>

    <div class="svg-wrap">
      {svg2}
    </div>

    <div class="grid-2">
      <div>
        <h3 class="sub-title">全折叠 OOS 判别力与概率校准汇总</h3>
        <div class="table-wrap auto-h">
          <table>
            <thead>
              <tr>
                <th>测试折</th>
                <th>模型</th>
                <th class="num">样本数</th>
                <th class="num">阳性</th>
                <th class="num">基础率</th>
                <th class="num">Rec@5%</th>
                <th class="num">Rec@10%</th>
                <th class="num">PR-AUC</th>
                <th class="num">ROC-AUC</th>
                <th class="num">Brier</th>
              </tr>
            </thead>
            <tbody>{''.join(fold_rows_html)}</tbody>
          </table>
        </div>
      </div>

      <div>
        <h3 class="sub-title">赛道分层诊断（Fold1+2，按诱因切分）</h3>
        <div class="table-wrap auto-h">
          <table>
            <thead>
              <tr>
                <th>ST 触发赛道切片</th>
                <th class="num">阳性样本</th>
                <th class="num">涉及股票</th>
                <th class="num">Rec@5%</th>
                <th class="num">Rec@10%</th>
              </tr>
            </thead>
            <tbody>{''.join(track_rows_html)}</tbody>
          </table>
        </div>
      </div>
    </div>

    <h3 class="sub-title">股票聚类 Bootstrap（500 次按证券代码整簇抽样）95% CI 与配对差异检验</h3>
    <div class="table-wrap auto-h">
      <table>
        <thead>
          <tr>
            <th>OOS 评估窗口</th>
            <th class="num">final_v1 Rec@5% [95% CI]</th>
            <th class="num">final_v1 PR-AUC [95% CI]</th>
            <th class="num">vs legacy_v4 (~99特征)</th>
            <th class="num">vs simple_5dim (0-ML)</th>
          </tr>
        </thead>
        <tbody>{''.join(boot_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 3 -->
  <section id="s3" class="card">
    <h2><span class="sec-num">3</span>868008.WI 与 Base_200 真实交易回测、随机对照与 Barra CNE6 归因</h2>
    <p class="sec-desc">窗口 {esc(bt["window"])}（{int(bt["n_rebal_months"])} 次月频调仓、{int(bt["n_trade_days"])} 交易日），T+1 VWAP 成交，买 0.1% / 卖 0.2%、涨停不可买、停牌顺延至复牌日、ST 当日不买/次日卖出、退市按 50% 残值计提。</p>

    <div class="grid-2" style="margin-bottom: 16px;">
      <div class="svg-wrap" style="margin-bottom: 0;">{svg3}</div>
      <div class="svg-wrap" style="margin-bottom: 0;">{svg4}</div>
    </div>

    <h3 class="sub-title">868008.WI 7 组对比策略真实回测明细</h3>
    <div class="table-wrap auto-h">
      <table>
        <thead>
          <tr>
            <th>策略名称</th>
            <th class="num">平均持仓</th>
            <th class="num">年化收益</th>
            <th class="num">年化超额</th>
            <th class="num">Sharpe</th>
            <th class="num">最大回撤</th>
            <th class="num">年换手</th>
            <th class="num">1M ST</th>
            <th class="num">12M ST</th>
            <th class="num">退市计提</th>
            <th class="num">中位市值</th>
          </tr>
        </thead>
        <tbody>{''.join(bt_rows_html)}</tbody>
      </table>
    </div>

    <div class="grid-2">
      <div>
        <h3 class="sub-title">RandomPersist (N=1,000) 等换手持久随机剔除对照</h3>
        <div class="table-wrap auto-h">
          <table>
            <thead>
              <tr>
                <th>对比实验</th>
                <th class="num">观测超额</th>
                <th class="num">随机均值 [5%~95%]</th>
                <th class="num">超额 p 值</th>
                <th class="num">ST 拦截 (12M)</th>
              </tr>
            </thead>
            <tbody>{''.join(rp_rows_html)}</tbody>
          </table>
        </div>
      </div>

      <div>
        <h3 class="sub-title">21 日循环块 Bootstrap 检验（95% CI）</h3>
        <div class="table-wrap auto-h">
          <table>
            <thead>
              <tr>
                <th>检验组合</th>
                <th class="num">策略自身超额</th>
                <th class="num">差额 A - B</th>
                <th class="num">Barra Style Alpha</th>
              </tr>
            </thead>
            <tbody>{''.join(bb_rows_html)}</tbody>
          </table>
        </div>
      </div>
    </div>

    <h3 class="sub-title">极微盘 Base_200 实证补充（最小 200 只等权，含 12m 与 6m/3m 短窗临爆开关对比）</h3>
    <div class="table-wrap auto-h">
      <table>
        <thead>
          <tr>
            <th>策略方案</th>
            <th class="num">平均持仓</th>
            <th class="num">年化收益</th>
            <th class="num">相对 Base_200 超额</th>
            <th class="num">Sharpe</th>
            <th class="num">1M / 12M ST 命中</th>
            <th class="num">跌停顺延</th>
            <th class="num">退市计提</th>
          </tr>
        </thead>
        <tbody>{''.join(b200_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 4 -->
  <section id="s4" class="card">
    <h2><span class="sec-num">4</span>最新生产日全市场筛查明细（{esc(asof_date)}，共 {n_stocks:,} 只正常股）</h2>
    <p class="sec-desc">支持按代码/名称/行业/规则/归因关键字实时过滤。主黑名单共 <strong>{len(bl_df)} 只</strong>（Top5% {n_top5} 只与 R1/R2/R4 硬规则并集），独立 <code>R6_DIVIDEND_RISK</code> 分红警示共 <strong>{len(div_df)} 只</strong>。</p>

    <div class="tabs">
      <button class="tab-btn active" data-tab="tab-bl">主黑名单 · Top5% | R1 | R2 | R4（{len(bl_df)} 只）</button>
      <button class="tab-btn" data-tab="tab-div">R6 独立分红警示（{len(div_df)} 只，不入主黑名单）</button>
    </div>

    <div id="tab-bl" class="tab-panel active">
      <div class="toolbar">
        <input id="bl-search" class="search-input" type="search" placeholder="检索主黑名单（如 002 / 立案 / 银行 / R1_FIN_COMBO / 盈利能力）..."/>
        <button class="pill-btn active" data-bl-filter="all">全部 ({len(bl_df)})</button>
        <button class="pill-btn" data-bl-filter="top5">仅 Top5% ({int((bl_df["is_top5"].astype(int)==1).sum())})</button>
        <button class="pill-btn" data-bl-filter="rule">命中硬规则 ({int((bl_df["rule_hit_count"].astype(int)>0).sum())})</button>
        <button class="pill-btn" data-bl-filter="growth">创业/科创/北交</button>
        <button class="pill-btn" data-bl-filter="susp">停牌中 ({int((bl_df["is_suspended"].astype(int)==1).sum())})</button>
        <span id="bl-count" class="count-badge">显示 {len(bl_df)} / {len(bl_df)} 条</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="num">#</th>
              <th>证券代码</th>
              <th>证券简称</th>
              <th>板块</th>
              <th>中信一级行业</th>
              <th class="num">12M ST概率</th>
              <th class="num">全市场分位</th>
              <th>风险等级</th>
              <th>触发规则</th>
              <th>主要风险归因（Top-3）</th>
            </tr>
          </thead>
          <tbody id="tbody-blacklist">
            {''.join(bl_rows_html)}
          </tbody>
        </table>
      </div>
    </div>

    <div id="tab-div" class="tab-panel">
      <div class="toolbar">
        <input id="div-search" class="search-input" type="search" placeholder="检索 R6 独立分红警示股票..."/>
        <span id="div-count" class="count-badge">显示 {len(div_df)} / {len(div_df)} 条</span>
      </div>
      <div class="table-wrap short">
        <table>
          <thead>
            <tr>
              <th class="num">#</th>
              <th>证券代码</th>
              <th>证券简称</th>
              <th>板块</th>
              <th>中信一级行业</th>
              <th class="num">12M ST概率</th>
              <th class="num">全市场分位</th>
              <th>风险等级</th>
              <th>触发规则</th>
              <th>主要风险归因（Top-3）</th>
            </tr>
          </thead>
          <tbody id="tbody-divwarn">
            {''.join(div_rows_html)}
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- SECTION 5 -->
  <section id="s5" class="card">
    <h2><span class="sec-num">5</span>生产操作 SOP、环境配置与组合集成规范</h2>
    <p class="sec-desc">新接手同事按以下环境变量、CLI 命令与组合接入规则即可直接复现模型评估、每日打分、回测及本 HTML 手册构建。</p>

    <div class="grid-2" style="margin-bottom: 16px;">
      <div class="mini-card">
        <h3>1. 环境变量与目录约定</h3>
        <ul style="margin: 0; padding-left: 18px; color: #334155;">
          <li><code>~/.env</code>：配置 ClickHouse 凭证 <code>CLICKHOUSE_WIND_HOST/PORT/USERNAME/PASSWORD</code>（参考 <code>.env.example</code>，严禁硬编码到仓库）。</li>
          <li><code>ST_RISK_DATA_DIR</code>：本地 raw parquet 缓存目录；未设置时依次回退到 <code>./data/raw</code> 与同级目录 <code>../股票风险建模/data/raw</code>。</li>
          <li><code>ASHARE_CACHE_DIR</code>：<code>HistQuant</code> 日线复权与成分缓存目录（默认 <code>~/quant_data/ashare_cache</code>）。</li>
        </ul>
      </div>
      <div class="mini-card">
        <h3>2. 组合集成与实盘执行铁律</h3>
        <ul style="margin: 0; padding-left: 18px; color: #334155;">
          <li><strong>主风控黑名单：</strong>以 <code>is_blacklist == 1</code> 作为一票禁买清单；低换手组合可用滞回区（进入 Top5%、退出降至 Top8% 以下）。</li>
          <li><strong>不补足（NoRefill）vs 补足：</strong>微盘等权推荐 <code>NoRefill</code> 现金留存或等权加给其余持仓，避免用次高风险股强行补位增加换手。</li>
          <li><strong>R6 分红警示隔离：</strong><code>is_div_warning == 1</code> 仅作低估值/红利组合额外复核标志，绝不并入 ST 黑名单。</li>
          <li><strong>交易状态口诀：</strong>剔除不可成交仅写 <code>trade_status != "停牌"</code>，保留 <code>XD/XR/N</code> 正常交易状态。</li>
        </ul>
      </div>
    </div>

    <div class="formula-box">
      <button class="copy-btn" data-copy-target="cmd-block">复制命令</button>
      <div id="cmd-block">cd st_risk_final  # 进入项目根目录

# 1. 安装可编辑包（首次）
pip install -e . --no-build-isolation

# 2. 运行确定性单元测试（验证点查口径 / Embargo / R1-R6 隔离 / ST 口径）
python3 -m pytest tests -v

# 3. 每日盘前/盘后生产打分（支持 --horizon {{12m|6m|3m}} 独立开关）
python3 scripts/daily_score.py --date {esc(asof_date)} --horizon 12m
python3 scripts/daily_score.py --date {esc(asof_date)} --horizon 6m
python3 scripts/daily_score.py --date {esc(asof_date)} --horizon 3m
python3 scripts/daily_score.py --incremental-ck --allow-ck-deriv --horizon 6m

# 4. 全样本重训 + 3折 Embargo OOS + Bootstrap + 一致性校验
python3 scripts/train_and_eval.py --horizon 12m
python3 scripts/train_and_eval.py --horizon 6m

# 5. 重跑 868008.WI 与 Base_200（月频/双周）真实回测及对照检验
python3 scripts/backtest_868008.py
python3 scripts/backtest_base200.py
python3 scripts/backtest_base200_biweekly.py

# 6. 重新生成本离线 HTML 操作与实证手册
python3 scripts/build_ops_manual_html.py</div>
    </div>

    <h3 class="sub-title">--horizon {{12m|6m|3m}} 三窗口切换开关与 {esc(asof_date)} 筛查对比</h3>
    <div class="table-wrap auto-h">
      <table>
        <thead>
          <tr>
            <th>窗口开关</th>
            <th>生产模型包</th>
            <th>特征维度</th>
            <th>ML 触发与硬规则口径</th>
            <th class="num">Fold1+2 Rec@5%</th>
            <th class="num">ROC-AUC</th>
            <th class="num">{esc(asof_date)} 黑名单</th>
            <th>适用策略推荐</th>
          </tr>
        </thead>
        <tbody>{''.join(horizon_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 6 -->
  <section id="s6" class="card">
    <h2><span class="sec-num">6</span>漂移监控温度计、年度重训日程与异常排查 QA</h2>
    <p class="sec-desc">通过与“零 ML 5 指标简单分”每日 Top-5% 重合率及日差文件 <code>*_diff_final_v1.csv</code> 监控生产漂移，避免结构性失灵。</p>

    <div class="grid-2" style="margin-bottom: 16px;">
      <div class="callout ok" style="margin-bottom: 0;">
        <strong>日常漂移温度计阈值（当前：{drift_pct:.1f}% · 绿灯）：</strong>
        <ul style="margin: 6px 0 0; padding-left: 18px;">
          <li><strong>&ge; 45% 且 NaN=0：</strong>模型排序与基本面底座一致，正常运行。</li>
          <li><strong>&lt; 45%：</strong>检查是否财报季大量公司同时发布公告或某张原始表断更。</li>
          <li><strong>单日新增黑名单 &gt; +50 只：</strong>立即查 <code>outputs/daily/YYYYMMDD_diff_final_v1.csv</code>，确认是否规则阈值或集中问询导致。</li>
          <li><strong>NaN &gt; 0：</strong>触发硬熔断，禁止下游组合直接读取当日黑名单。</li>
        </ul>
      </div>
      <div class="callout info" style="margin-bottom: 0;">
        <strong>年度重训与规则紧急调整节奏：</strong>
        <ul style="margin: 6px 0 0; padding-left: 18px;">
          <li><strong>常规年度重训（每年 5 月上旬年报季后）：</strong>运行 <code>python3 scripts/train_and_eval.py</code>，生成带新日期后缀模型包（如 <code>YYYYMMDD_st_risk_final_v1</code>），不覆盖历史模型。</li>
          <li><strong>监管红线紧急修改：</strong>修改 <code>src/st_risk/config.py</code>（如 <code>get_rev_threshold</code> / <code>R4_SETTLE_WAIT_DAYS</code>），跑通 <code>pytest</code> 后重新生成预测并记录版本。</li>
        </ul>
      </div>
    </div>

    <div class="table-wrap auto-h">
      <table>
        <thead>
          <tr>
            <th>常见生产告警 / 异常现象</th>
            <th>根因定位</th>
            <th>标准处置步骤</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>eod_deriv_month_end</code> 缺最新单日市值</td>
            <td>Wind 估值表本地仅同步到月末快照</td>
            <td>加参数 <code>--allow-ck-deriv</code> 直接按单日补拉 ClickHouse <code>ASHAREEODDERIVATIVEINDICATOR</code>。</td>
          </tr>
          <tr>
            <td>推理时报 <code>Missing parquet files</code> 或列缺失</td>
            <td><code>ST_RISK_DATA_DIR</code> 未指向完整 12 核心表目录</td>
            <td>检查 <code>env | grep ST_RISK_DATA_DIR</code> 或同步 <code>data/raw/*.parquet</code>，确认 15 张必选表存在。</td>
          </tr>
          <tr>
            <td>某行业/小盘股黑名单突增且多为 <code>XD/XR</code> 日</td>
            <td>上游错误使用了 <code>trade_status == "交易"</code> 过滤股池</td>
            <td>检查上游调用方过滤条件，严格改为 <code>trade_status != "停牌"</code> 并重跑当日筛查。</td>
          </tr>
          <tr>
            <td>全量重训与日常单日打分出现细微不一致</td>
            <td><code>prepare_feature_context</code> 与截面数据时间截断不一致</td>
            <td>检查 <code>train_and_eval.py</code> 输出的 <code>parity_check.max_abs_diff</code>，确认必须为 <code>0.0</code> 才可上线模型包。</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <footer class="footer">
    <span>模型版本: <strong>{esc(MODEL_VERSION)}</strong> · 工程目录: <code>st_risk_final</code></span>
    <span>生成时间: {esc(gen_ts)} · 依据 <code>quant-html-report</code> 离线零外链标准生成</span>
  </footer>
</main>

<script>
(function() {{
  // 1. SVG hover tooltip
  const tip = document.getElementById("svg-tooltip");
  document.querySelectorAll(".svg-item").forEach(function(el) {{
    el.addEventListener("mousemove", function(ev) {{
      const txt = el.getAttribute("data-tip");
      if (!txt) return;
      tip.textContent = txt;
      tip.style.display = "block";
      const pad = 14;
      let x = ev.clientX + pad;
      let y = ev.clientY + pad;
      if (x + 360 > window.innerWidth) x = ev.clientX - 370;
      if (y + 80 > window.innerHeight) y = ev.clientY - 70;
      tip.style.left = Math.max(8, x) + "px";
      tip.style.top = Math.max(8, y) + "px";
    }});
    el.addEventListener("mouseleave", function() {{
      tip.style.display = "none";
    }});
  }});

  // 2. Copy CLI commands
  document.querySelectorAll(".copy-btn").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      const target = document.getElementById(btn.getAttribute("data-copy-target"));
      if (!target || !navigator.clipboard) return;
      navigator.clipboard.writeText(target.textContent).then(function() {{
        const old = btn.textContent;
        btn.textContent = "已复制";
        setTimeout(function() {{ btn.textContent = old; }}, 1500);
      }});
    }});
  }});

  // 3. 35 Features search & group filter
  const featInput = document.getElementById("feat-search");
  const featRows = Array.from(document.querySelectorAll("#tbody-features tr"));
  const featCount = document.getElementById("feat-count");
  let featGroup = "all";
  function filterFeatures() {{
    const q = (featInput.value || "").trim().toLowerCase();
    let shown = 0;
    featRows.forEach(function(tr) {{
      const gOk = featGroup === "all" || tr.getAttribute("data-group") === featGroup;
      const qOk = !q || tr.getAttribute("data-search").includes(q);
      const vis = gOk && qOk;
      tr.style.display = vis ? "" : "none";
      if (vis) shown++;
    }});
    featCount.textContent = "显示 " + shown + " / " + featRows.length + " 个特征";
  }}
  featInput.addEventListener("input", filterFeatures);
  document.querySelectorAll("[data-feat-filter]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll("[data-feat-filter]").forEach(function(b) {{ b.classList.remove("active"); }});
      btn.classList.add("active");
      featGroup = btn.getAttribute("data-feat-filter");
      filterFeatures();
    }});
  }});

  // 4. Tabs for Section 4 (Main Blacklist vs R6 DivWarn)
  document.querySelectorAll(".tab-btn").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll(".tab-btn").forEach(function(b) {{ b.classList.remove("active"); }});
      document.querySelectorAll(".tab-panel").forEach(function(p) {{ p.classList.remove("active"); }});
      btn.classList.add("active");
      document.getElementById(btn.getAttribute("data-tab")).classList.add("active");
    }});
  }});

  // 5. Blacklist search & filter
  const blInput = document.getElementById("bl-search");
  const blRows = Array.from(document.querySelectorAll("#tbody-blacklist tr"));
  const blCount = document.getElementById("bl-count");
  let blFilter = "all";
  function filterBlacklist() {{
    const q = (blInput.value || "").trim().toLowerCase();
    let shown = 0;
    blRows.forEach(function(tr) {{
      let fOk = true;
      if (blFilter === "top5") fOk = tr.getAttribute("data-top5") === "1";
      else if (blFilter === "rule") fOk = tr.getAttribute("data-rule") === "1";
      else if (blFilter === "growth") fOk = tr.getAttribute("data-growth") === "1";
      else if (blFilter === "susp") fOk = tr.getAttribute("data-susp") === "1";
      const qOk = !q || tr.getAttribute("data-search").includes(q);
      const vis = fOk && qOk;
      tr.style.display = vis ? "" : "none";
      if (vis) shown++;
    }});
    blCount.textContent = "显示 " + shown + " / " + blRows.length + " 条";
  }}
  blInput.addEventListener("input", filterBlacklist);
  document.querySelectorAll("[data-bl-filter]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll("[data-bl-filter]").forEach(function(b) {{ b.classList.remove("active"); }});
      btn.classList.add("active");
      blFilter = btn.getAttribute("data-bl-filter");
      filterBlacklist();
    }});
  }});

  // 6. R6 DivWarn search
  const divInput = document.getElementById("div-search");
  const divRows = Array.from(document.querySelectorAll("#tbody-divwarn tr"));
  const divCount = document.getElementById("div-count");
  divInput.addEventListener("input", function() {{
    const q = (divInput.value || "").trim().toLowerCase();
    let shown = 0;
    divRows.forEach(function(tr) {{
      const vis = !q || tr.getAttribute("data-search").includes(q);
      tr.style.display = vis ? "" : "none";
      if (vis) shown++;
    }});
    divCount.textContent = "显示 " + shown + " / " + divRows.length + " 条";
  }});
}})();
</script>
</body>
</html>
"""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(html_doc, encoding="utf-8")

    # Mandatory 4 self-checks from quant-html-report skill
    raw_text = REPORT_PATH.read_text(encoding="utf-8")
    size_bytes = REPORT_PATH.stat().st_size
    svg_open = raw_text.count("<svg")
    svg_close = raw_text.count("</svg>")
    bad_tokens = re.findall(r">\s*(?:NaN|None|undefined|nan|Infinity)\s*<", raw_text)
    has_ext_cdn = bool(re.search(r"https?://", raw_text))

    feat_tr = len(re.findall(r"<tr\b", re.search(r'<tbody id="tbody-features">(.*?)</tbody>', raw_text, re.S).group(1)))
    bl_tr = len(re.findall(r"<tr\b", re.search(r'<tbody id="tbody-blacklist">(.*?)</tbody>', raw_text, re.S).group(1)))
    div_tr = len(re.findall(r"<tr\b", re.search(r'<tbody id="tbody-divwarn">(.*?)</tbody>', raw_text, re.S).group(1)))

    assert size_bytes >= 30_000, f"HTML size too small: {size_bytes}"
    assert svg_open == svg_close == 4, f"SVG open/close mismatch: {svg_open} vs {svg_close}"
    assert not bad_tokens, f"Found forbidden literal tokens: {bad_tokens[:5]}"
    assert not has_ext_cdn, "Found external http/https URL in standalone offline HTML"
    assert feat_tr == 35, f"Feature table count mismatch: {feat_tr}"
    assert bl_tr == len(bl_df), f"Blacklist table count mismatch: {bl_tr} vs {len(bl_df)}"
    assert div_tr == len(div_df), f"DivWarn table count mismatch: {div_tr} vs {len(div_df)}"

    print(
        f"[OK] Generated {REPORT_PATH} ({size_bytes / 1024:.1f} KB) | "
        f"SVG={svg_open}/{svg_close} | BadTokens=0 | ExternalURL=0 | "
        f"Rows: features={feat_tr}, blacklist={bl_tr}, div_warning={div_tr}"
    )
    return REPORT_PATH


if __name__ == "__main__":
    build_html()
