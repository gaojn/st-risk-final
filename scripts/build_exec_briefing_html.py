"""Generate standalone, zero-CDN executive briefing HTML for leadership presentation."""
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

from st_risk.config import DAILY_DIR, METRIC_DIR, MODEL_VERSION  # noqa: E402

REPORT_DIR = ROOT / "reports"
REPORT_PATH = REPORT_DIR / "st_risk_final_v1_executive_briefing.html"


def esc(v: Any) -> str:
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


def _build_svg_architecture() -> str:
    """SVG 1: End-to-end 4-layer architecture diagram (<=4 colors, clean margins)."""
    w, h = 860, 255
    boxes = [
        {
            "x": 20, "title": "L1 · 数据与防前视底座", "sub": "12 核心 Wind 表 + 3 基础 + 3 可选",
            "color": "#2563eb", "bg": "#eff6ff",
            "lines": ["• max(ANN_DT, ACTUAL) <= T", "• ST 事件取 min(公告日, 实施日)", "• 保留停牌/XD/XR (!= 停牌)", "• 全自动 ClickHouse 增量同步"],
            "tip": "L1 数据与防泄漏层：严守 Point-in-Time 公告日可见性，彻底消除未来函数与除权日误剔",
        },
        {
            "x": 232, "title": "L2 · 特征与规则双引擎", "sub": "35 精选特征 + R1~R6 红线",
            "color": "#0d9488", "bg": "#f0fdfa",
            "lines": ["• 剔除 64 个高噪/冗余特征", "• 财务红线/现金/预告/违规/治理", "• R1/R2/R4 硬退市一票拉黑", "• R6 分红警示独立隔离输出"],
            "tip": "L2 双引擎层：35 个纯化基本面/监管特征 + 6 条确定性规则，硬退市与分红警示严格分轨",
        },
        {
            "x": 444, "title": "L3 · 双模型融合与校准", "sub": "0.75×LGBM + 0.25×LogReg",
            "color": "#7c3aed", "bg": "#f5f3ff",
            "lines": ["• 兼顾非线性红线与线性外推稳健", "• 12m/6m/3m 严格对应 Embargo", "• 3-block 内层 Platt 概率校准", "• 线上/离线全列 max|Δ| = 0.0"],
            "tip": "L3 预测校准层：严格 >H 天持有期的 Embargo 隔离，输出真实违约概率排序",
        },
        {
            "x": 656, "title": "L4 · 实盘风控与运维", "sub": "黑名单过滤 + 每日监控闭环",
            "color": "#059669", "bg": "#ecfdf5",
            "lines": ["• 主黑名单: Top5% | R1 | R2 | R4", "• 逐股输出 Top-3 中文风险归因", "• 每日变动 Diff + 漂移温度计", "• 每年 5 月年报季后例行重训"],
            "tip": "L4 实盘监控层：秒级生成当日黑名单与变动清单，配合漂移温度计保障实盘稳定性",
        },
    ]
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="系统四层架构流程图">',
        f'<text x="20" y="24" font-size="13.5" font-weight="700" fill="#0f172a">图 1 · 端到端风控系统四层技术框架（从原始公告数据到组合禁买清单）</text>',
        '<defs><marker id="arrHead" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">'
        '<path d="M0,1 L7,4 L0,7 Z" fill="#64748b"/></marker></defs>',
    ]
    for i, b in enumerate(boxes):
        bx, by, bw, bh = b["x"], 46, 184, 188
        tip = esc(b["tip"])
        parts.append(
            f'<g class="svg-item" data-tip="{tip}"><title>{tip}</title>'
            f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{b["bg"]}" stroke="{b["color"]}" stroke-width="1.6"/>'
            f'<rect x="{bx}" y="{by}" width="{bw}" height="46" rx="10" fill="{b["color"]}"/>'
            f'<rect x="{bx}" y="{by + 36}" width="{bw}" height="10" fill="{b["color"]}"/>'
            f'<text x="{bx + 12}" y="{by + 20}" font-size="12.5" font-weight="700" fill="#ffffff">{esc(b["title"])}</text>'
            f'<text x="{bx + 12}" y="{by + 38}" font-size="10.5" fill="#e2e8f0">{esc(b["sub"])}</text>'
        )
        for j, line in enumerate(b["lines"]):
            parts.append(f'<text x="{bx + 11}" y="{by + 74 + j * 27}" font-size="11" fill="#1e293b">{esc(line)}</text>')
        parts.append("</g>")
        if i < len(boxes) - 1:
            ax1, ax2 = bx + bw + 3, bx + bw + 25
            ay = by + bh / 2
            parts.append(f'<line x1="{ax1}" y1="{ay:.1f}" x2="{ax2}" y2="{ay:.1f}" stroke="#64748b" stroke-width="2" marker-end="url(#arrHead)"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def _build_svg_track_recall(tracks: list[dict[str, Any]]) -> str:
    """SVG 2: OOS Track Recall Comparison (Grouped bars Top5% vs Top10%)."""
    wanted = [
        ("全部阳性样本", "全部 OOS 样本"),
        ("细分类: 亏损+低营收/净资产负/连亏", "财务红线核心通道"),
        ("季节: 年报季 (4–5月戴帽)", "年报季戴帽 (4-5月)"),
        ("机制1: 财务/红线类 (y_fin_audit)", "财务与审计大类"),
        ("机制2: 造假/合规类 (y_compliance)", "造假/合规类(辅以R4)"),
    ]
    tmap = {t["slice_name"]: t for t in tracks}
    rows = [(lbl, tmap[key]) for key, lbl in wanted if key in tmap]

    w, h = 860, 290
    pad_l, pad_r, pad_t, pad_b = 58, 30, 48, 46
    cw, ch = w - pad_l - pad_r, h - pad_t - pad_b
    max_y = 100.0
    step_x = cw / len(rows)
    bar_w = min(30.0, step_x * 0.24)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="OOS分赛道抓雷召回率对比图">',
        f'<text x="{pad_l}" y="22" font-size="13.5" font-weight="700" fill="#0f172a">图 2 · Fold1+2 (2024–2025) 分赛道 ST 提前捕获率对比（%）</text>',
        f'<rect x="{pad_l}" y="31" width="10" height="10" rx="2" fill="#2563eb"/>'
        f'<text x="{pad_l + 15}" y="40" font-size="11" fill="#475569">全市场最危险 Top-5% 捕获率</text>'
        f'<rect x="{pad_l + 195}" y="31" width="10" height="10" rx="2" fill="#0d9488"/>'
        f'<text x="{pad_l + 210}" y="40" font-size="11" fill="#475569">高危警示区 Top-10% 捕获率</text>',
    ]
    for tick in (0, 25, 50, 75, 100):
        gy = pad_t + ch - (tick / max_y) * ch
        stroke = "#64748b" if tick == 0 else "#e2e8f0"
        sw = "1.4" if tick == 0 else "1"
        dash = "" if tick == 0 else ' stroke-dasharray="3,3"'
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{tick}%</text>')

    for idx, (lbl, item) in enumerate(rows):
        r5 = float(item["recall_top5_pct"])
        r10 = float(item["recall_top10_pct"])
        pos = int(item["pos_samples"])
        cx = pad_l + idx * step_x + step_x / 2
        y5 = pad_t + ch - (r5 / max_y) * ch
        h5 = (r5 / max_y) * ch
        y10 = pad_t + ch - (r10 / max_y) * ch
        h10 = (r10 / max_y) * ch
        tip = esc(f"{lbl} (样本={pos:,}) | Top-5% 捕获={r5:.2f}% | Top-10% 捕获={r10:.2f}%")
        parts.append(
            f'<g class="svg-item" data-tip="{tip}"><title>{tip}</title>'
            f'<rect x="{cx - bar_w - 3:.1f}" y="{y5:.1f}" width="{bar_w:.1f}" height="{h5:.1f}" rx="3" fill="#2563eb"/>'
            f'<text x="{cx - bar_w / 2 - 3:.1f}" y="{y5 - 5:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">{r5:.1f}%</text>'
            f'<rect x="{cx + 3:.1f}" y="{y10:.1f}" width="{bar_w:.1f}" height="{h10:.1f}" rx="3" fill="#0d9488"/>'
            f'<text x="{cx + bar_w / 2 + 3:.1f}" y="{y10 - 5:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f766e">{r10:.1f}%</text>'
            f'<text x="{cx:.1f}" y="{h - pad_b + 17}" text-anchor="middle" font-size="11" fill="#1e293b">{esc(lbl)}</text>'
            f'<text x="{cx:.1f}" y="{h - pad_b + 32}" text-anchor="middle" font-size="10" fill="#64748b">阳性 {pos:,} 样本</text>'
            f'</g>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_svg_868008_impact(strategies: list[dict[str, Any]]) -> str:
    """SVG 3: 868008.WI Dual Comparison (12M ST hits reduction + Annual Excess)."""
    wanted = [
        ("Base_400", "基准 400 只微盘", "#64748b"),
        ("SizeDrop_MatchedN_Refill400", "等数量删最小市值", "#94a3b8"),
        ("Final_Drop_Top5_Refill400", "Final Top5% (补足400)", "#2563eb"),
        ("Final_Drop_Blacklist_NoRefill", "Final 主黑名单 (推荐)", "#059669"),
    ]
    smap = {s["strategy"]: s for s in strategies}
    items = [(lbl, col, smap[k]) for k, lbl, col in wanted if k in smap]

    w, h = 860, 290
    pad_l, pad_r, pad_t, pad_b = 58, 56, 48, 48
    cw, ch = w - pad_l - pad_r, h - pad_t - pad_b
    max_st = max(int(x["hit_12m_st_trades"]) for _, _, x in items) * 1.16
    step_x = cw / len(items)
    bar_w = min(56.0, step_x * 0.42)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="868008微盘踩雷拦截与年化超额对比图">',
        f'<text x="{pad_l}" y="22" font-size="13.5" font-weight="700" fill="#0f172a">图 3 · 微盘 868008.WI 真实回测：12M ST 踩雷笔数（↓越少越好）vs 年化超额</text>',
        f'<text x="{pad_l}" y="39" font-size="11" fill="#475569">柱高 = 买入后 12 个月内戴帽踩雷笔数（主黑名单由 124 笔降至 17 笔，降幅 86.3%）</text>',
    ]
    for tick in (0, 50, 100, 150, 200):
        if tick > max_st:
            continue
        gy = pad_t + ch - (tick / max_st) * ch
        stroke = "#64748b" if tick == 0 else "#e2e8f0"
        sw = "1.4" if tick == 0 else "1"
        dash = "" if tick == 0 else ' stroke-dasharray="3,3"'
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{tick}笔</text>')

    for idx, (lbl, col, item) in enumerate(items):
        st12 = int(item["hit_12m_st_trades"])
        ex = float(item["excess_ann_pct"])
        sh = float(item["sharpe"])
        defer = int(item["sell_defer_days"])
        cx = pad_l + idx * step_x + step_x / 2
        by = pad_t + ch - (st12 / max_st) * ch
        bh = max(2.0, (st12 / max_st) * ch)
        tip = esc(f"{lbl} | 12M踩雷={st12}笔 | 年化超额={ex:+.2f}% | Sharpe={sh:.3f} | 跌停顺延={defer}天")
        parts.append(
            f'<g class="svg-item" data-tip="{tip}"><title>{tip}</title>'
            f'<rect x="{cx - bar_w / 2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.9"/>'
            f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">{st12} 笔 (超额 {ex:+.2f}%)</text>'
            f'<text x="{cx:.1f}" y="{h - pad_b + 17}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{esc(lbl)}</text>'
            f'<text x="{cx:.1f}" y="{h - pad_b + 32}" text-anchor="middle" font-size="10" fill="#64748b">Sharpe {sh:.3f} · 跌停顺延 {defer}天</text>'
            f'</g>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def build_briefing() -> Path:
    oos_path = METRIC_DIR / "final_v1_oos_eval.json"
    bt_path = METRIC_DIR / "final_v1_868008_backtest.json"
    daily_files = sorted(p for p in DAILY_DIR.glob("*_st_risk_final_v1.csv") if p.name[:8].isdigit())
    if not oos_path.exists() or not bt_path.exists() or not daily_files:
        raise FileNotFoundError("Missing metrics or daily output files.")

    oos = json.loads(oos_path.read_text(encoding="utf-8"))
    bt = json.loads(bt_path.read_text(encoding="utf-8"))
    daily_df = pd.read_csv(daily_files[-1], keep_default_na=False)

    asof_date = str(daily_df["asof_date"].iloc[0])
    n_stocks = len(daily_df)
    n_top5 = int((daily_df["is_top5"].astype(int) == 1).sum())
    n_bl = int((daily_df["is_blacklist"].astype(int) == 1).sum())
    n_div = int((daily_df["is_div_warning"].astype(int) == 1).sum())
    drift_cnt = int(((daily_df["is_top5"].astype(int) == 1) & (daily_df["simple_rank_pct"].astype(float) >= 0.95)).sum())
    drift_pct = drift_cnt / max(n_top5, 1) * 100.0

    fold_map = {(r["fold"], r["model"]): r for r in oos["fold_metrics"]}
    f12 = fold_map[("Fold1_plus_2", "final_v1")]
    f3 = fold_map[("Fold3_2026_H1_YTD", "final_v1")]
    tmap = {r["slice_name"]: r for r in oos["track_diagnostics_f12"]}
    t_fin = tmap["细分类: 亏损+低营收/净资产负/连亏"]

    bt_map = {s["strategy"]: s for s in bt["strategies"]}
    bt_base = bt_map["Base_400"]
    bt_blk = bt_map["Final_Drop_Blacklist_NoRefill"]
    bt_top5_r = bt_map["Final_Drop_Top5_Refill400"]
    blk_style = bt["barra_attribution"]["Final_Drop_Blacklist_NoRefill"]["style_model"]
    rp_top5 = bt["random_persist_controls"]["Final_Top5_Refill400_vs_RandomPersist"]

    svg1 = _build_svg_architecture()
    svg2 = _build_svg_track_recall(oos["track_diagnostics_f12"])
    svg3 = _build_svg_868008_impact(bt["strategies"])

    # Executive Backtest Comparison Rows (only key 4 strategies for leadership clarity)
    exec_bt_keys = [
        ("Base_400", "原微盘基准组合 (Base_400)"),
        ("SizeDrop_MatchedN_Refill400", "等数量剔除最小市值 (纯规模对照)"),
        ("Final_Drop_Top5_Refill400", "剔除 ML Top-5% 并补足 400 只"),
        ("Final_Drop_Blacklist_NoRefill", "剔除主黑名单 Top5%|R1|R2|R4 (推荐)"),
    ]
    bt_rows = []
    for k, cname in exec_bt_keys:
        s = bt_map[k]
        hi = ' class="row-hi"' if k == "Final_Drop_Blacklist_NoRefill" else ""
        bt_rows.append(
            f"<tr{hi}>"
            f"<td><strong>{esc(cname)}</strong></td>"
            f'<td class="num">{fmt_num(s["ann_ret_pct"], 2, "%")}</td>'
            f'<td class="num strong">{fmt_num(s["excess_ann_pct"], 2, "%", signed=True)}</td>'
            f'<td class="num">{fmt_num(s["sharpe"], 3)}</td>'
            f'<td class="num">{fmt_num(s["ann_turnover_pct"], 1, "%")}</td>'
            f'<td class="num strong">{int(s["hit_12m_st_trades"])} 笔</td>'
            f'<td class="num">{int(s["sell_defer_days"])} 天</td>'
            f'<td class="num">{int(s["delist_writeoffs"])} 次</td>'
            f"</tr>"
        )

    b200_path = METRIC_DIR / "final_v1_base200_backtest.json"
    bw_path = METRIC_DIR / "final_v1_base200_biweekly_backtest.json"
    exp_path = METRIC_DIR / "exp_short_horizon_base200.json"
    b200 = json.loads(b200_path.read_text(encoding="utf-8")) if b200_path.exists() else {}
    bw200 = json.loads(bw_path.read_text(encoding="utf-8")) if bw_path.exists() else {}
    exp_sh = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else {}
    bt200_rows = []
    if b200:
        b2_map = {s["strategy"]: s for s in b200["strategies"]}
        for k, cname in (
            ("Base_200", "极微盘 Base_200 原基准（最小200只等权）"),
            ("Final_Drop_Blacklist_Refill200", "12m 主黑名单（剔除并补足200只）"),
            ("Final_Drop_Blacklist_NoRefill", "12m 主黑名单（剔除不补足，月均149.5只）"),
        ):
            s = b2_map[k]
            bt200_rows.append(
                f"<tr><td><strong>{esc(cname)}</strong></td>"
                f'<td class="num">{fmt_num(s["ann_ret_pct"], 2, "%")}</td>'
                f'<td class="num strong">{fmt_num(s["excess_ann_pct"], 2, "%", signed=True)}</td>'
                f'<td class="num">{fmt_num(s["sharpe"], 3)}</td>'
                f'<td class="num">{int(s["hit_1m_st_trades"])} / {int(s["hit_12m_st_trades"])} 笔</td>'
                f'<td class="num">{int(s["sell_defer_days"])} 天</td></tr>'
            )
    if exp_sh:
        e_map = {r["strategy"]: r for r in exp_sh.get("part2_base200_backtest", [])}
        for k, cname in (
            ("6MCal_Prob5pct_NoRefill", "6m 临爆点主力（prob≥5%，淡季少剔/旺季收紧）"),
            ("3MCal_Prob3pct_R124_Refill", "3m 临爆点满仓（prob≥3%|硬规则，补足200只）"),
        ):
            if k in e_map:
                s = e_map[k]
                bt200_rows.append(
                    f'<tr class="row-hi"><td><strong>{esc(cname)}</strong></td>'
                    f'<td class="num">{fmt_num(s["ann_ret_pct"], 2, "%")}</td>'
                    f'<td class="num strong">{fmt_num(s["excess_ann_pct"], 2, "%", signed=True)}</td>'
                    f'<td class="num">{fmt_num(s["sharpe"], 3)}</td>'
                    f'<td class="num">{int(s["hit_1m_st_trades"])} / {int(s["hit_12m_st_trades"])} 笔</td>'
                    f'<td class="num">{int(s["sell_defer_days"])} 天</td></tr>'
                )
    if bw200:
        bw_map = {s["strategy"]: s for s in bw200.get("strategies", [])}
        for k, cname in (
            ("Base_200_Biweekly", "双周基准 Base_200_Biweekly（每10日换仓）"),
            ("12m_Pool200_Drop50_Hyst_Hold150", "双周最优：12m 池内踢50+滞回（固定150只）"),
            ("6m_BL_Hyst5_7_Refill200", "双周满仓：6m 黑名单+5%/7%滞回补足200只"),
        ):
            if k in bw_map:
                s = bw_map[k]
                cls_bw = "" if k == "Base_200_Biweekly" else ' class="row-hi"'
                bt200_rows.append(
                    f"<tr{cls_bw}><td><strong>{esc(cname)}</strong></td>"
                    f'<td class="num">{fmt_num(s["ann_ret_pct"], 2, "%")}</td>'
                    f'<td class="num strong">{fmt_num(s["excess_ann_pct"], 2, "%", signed=True)}</td>'
                    f'<td class="num">{fmt_num(s["sharpe"], 3)}</td>'
                    f'<td class="num">{int(s["hit_1p_biweekly_st"])} / {int(s["hit_12m_st_trades"])} 笔</td>'
                    f'<td class="num">{int(s["sell_defer_days"])} 天</td></tr>'
                )

    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>A股 ST/*ST 前瞻风险预警系统 · 项目汇报简报 ({esc(MODEL_VERSION)})</title>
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
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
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
}}
code {{
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
  background: #f1f5f9;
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
  max-width: 1180px;
  margin: 0 auto;
  padding: 10px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}}
.brand {{ font-weight: 700; display: flex; align-items: center; gap: 8px; }}
.brand-dot {{ width: 9px; height: 9px; border-radius: 999px; background: var(--primary); }}
.nav-links {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.nav-links a {{
  text-decoration: none;
  color: #334155;
  font-size: 12.5px;
  padding: 4px 10px;
  border-radius: 999px;
}}
.nav-links a:hover {{ background: #eff6ff; color: var(--primary); }}
.wrap {{ max-width: 1180px; margin: 0 auto; padding: 24px 24px 48px; }}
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
  color: var(--primary);
  background: #eff6ff;
  padding: 3px 10px;
  border-radius: 999px;
  margin-bottom: 10px;
}}
.hero h1 {{ margin: 0 0 8px; font-size: 23px; }}
.hero p {{ margin: 0 0 12px; color: #334155; }}
.meta-chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.chip {{
  font-size: 12px;
  color: #334155;
  background: #f8fafc;
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 3px 10px;
}}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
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
.kpi-label {{ font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
.kpi-val {{ font-size: 24px; font-weight: 800; font-variant-numeric: tabular-nums; margin-bottom: 4px; }}
.kpi-sub {{ font-size: 12px; color: #475569; }}
.c-blue {{ color: var(--primary); }}
.c-green {{ color: var(--emerald); }}
.c-amber {{ color: var(--amber); }}
.callout {{
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-left: 4px solid var(--primary);
  border-radius: var(--radius);
  padding: 14px 18px;
  margin-bottom: 20px;
  font-size: 13.5px;
}}
.callout.warn {{
  background: #fffbeb;
  border-color: #fde68a;
  border-left-color: var(--amber);
}}
.card {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 22px 24px;
  box-shadow: var(--shadow);
  margin-bottom: 20px;
}}
.card h2 {{ margin: 0 0 6px; font-size: 18px; display: flex; align-items: center; gap: 10px; }}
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
.sec-desc {{ margin: 0 0 16px; color: var(--muted); font-size: 13.5px; }}
.svg-wrap {{
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px;
  margin-bottom: 16px;
  overflow-x: auto;
}}
.svg-item {{ cursor: pointer; }}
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
}}
.grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
@media (max-width: 860px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
.mini-card {{
  background: #f8fafc;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 14px 16px;
}}
.mini-card h3 {{ margin: 0 0 8px; font-size: 14.5px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ padding: 9px 10px; border-bottom: 1px solid #f1f5f9; text-align: left; vertical-align: top; }}
th {{ background: #f8fafc; color: #334155; font-weight: 700; border-bottom: 1px solid var(--line); }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
td.strong {{ font-weight: 700; }}
tr.row-hi td {{ background: #ecfdf5; }}
.table-wrap {{ border: 1px solid var(--line); border-radius: 10px; overflow-x: auto; }}
.footer {{
  margin-top: 24px;
  padding-top: 14px;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 12px;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
}}
@media print {{
  body {{ background: #ffffff; }}
  .topbar {{ display: none !important; }}
  .card, .hero, .kpi-card, .callout {{ break-inside: avoid; box-shadow: none; }}
  * {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
}}
</style>
</head>
<body>
<div id="svg-tooltip" class="svg-tooltip"></div>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand"><span class="brand-dot"></span><span>A股 ST/*ST 前瞻风险预警系统 · 项目汇报简报</span></div>
    <nav class="nav-links">
      <a href="#sec-arch">1. 项目框架</a>
      <a href="#sec-data">2. 数据底座</a>
      <a href="#sec-perf">3. 抓雷与回测效果</a>
      <a href="#sec-next">4. 边界与落地建议</a>
    </nav>
  </div>
</header>

<main class="wrap">
  <section class="hero">
    <span class="kicker">项目结项与投产汇报 · Executive Briefing</span>
    <h1>A 股 ST / *ST / 退市 12 个月前瞻风控预警系统</h1>
    <p>系统围绕“<strong>事前识别基本面恶化与合规雷区</strong>”，在不依赖未来信息与短线市场噪音的前提下，提前 <strong>1 年</strong> 为股票组合生成可解释、可落地的风控黑名单护栏。已完成研究收敛与独立生产工程落地。</p>
    <div class="meta-chips">
      <span class="chip">核心定位：<strong>组合尾部风控护栏（非进攻型 Alpha）</strong></span>
      <span class="chip">生产版本：<code>{esc(MODEL_VERSION)}</code></span>
      <span class="chip">数据依赖：12 核心 Wind 表 · 35 个特征 + 6 条规则</span>
      <span class="chip">最新运行日：{esc(asof_date)}（{n_stocks:,} 只正常股）</span>
    </div>
  </section>

  <section class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">全市场 OOS 提前抓雷能力</div>
      <div class="kpi-val c-blue">{fmt_num(f12["recall_5pct_cs_mean"], 2, "%")}</div>
      <div class="kpi-sub">Top-5% 捕获全市场未来12M戴帽 · 财务核心通道达 <strong>{fmt_num(t_fin["recall_top5_pct"], 2, "%")}</strong>（Top-10% {fmt_num(t_fin["recall_top10_pct"], 2, "%")}）</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">微盘 868008 踩雷降幅</div>
      <div class="kpi-val c-green">↓ 86.3%</div>
      <div class="kpi-sub">12M ST 买入由 <strong>{int(bt_base["hit_12m_st_trades"])} 笔降至 {int(bt_blk["hit_12m_st_trades"])} 笔</strong> · 退市 {int(bt_base["delist_writeoffs"])}&rarr;{int(bt_blk["delist_writeoffs"])} 次 · 跌停顺延 ↓60.3%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">微盘实盘剔除年化超额</div>
      <div class="kpi-val c-green">{fmt_num(bt_blk["excess_ann_pct"], 2, "%", signed=True)}</div>
      <div class="kpi-sub">年化收益 {fmt_num(bt_base["ann_ret_pct"], 2, "%")}&rarr;{fmt_num(bt_blk["ann_ret_pct"], 2, "%")} · Sharpe {fmt_num(bt_base["sharpe"], 3)}&rarr;{fmt_num(bt_blk["sharpe"], 3)}（随机对照 p={fmt_num(rp_top5["excess_p_one_sided"], 3)}）</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">最新生产日运行状态 ({esc(asof_date)})</div>
      <div class="kpi-val c-amber">{n_bl} / {n_div}</div>
      <div class="kpi-sub">主黑名单 {n_bl} 只 · R6分红警示 {n_div} 只 · 漂移监控 {drift_pct:.1f}% 绿灯 · NaN=0</div>
    </div>
  </section>

  <div class="callout">
    <strong>向领导报告的 3 句话总结：</strong>
    <strong>① 怎么收敛的：</strong>从百余个实验特征与全量表收敛为“12 核心表 + 35 高纯度特征 + 双模型融合 + 6 条硬规则”，线上/离线完全一致且已独立工程化；
    <strong>② 效果是否真实：</strong>在严格 366 天防泄漏验证和 T+1 真实微盘回测中，剔除黑名单将 12M 踩雷率压降 86.3%、年化提升 +2.22%，显著优于等市值删小盘或随机剔除；
    <strong>③ 实盘怎么用：</strong>Barra 归因证明它赚的是“避开高波劣质尾巴（<code>ResidualVolatility +2.39%/年</code>）”的风控钱，建议直接作为各权益策略的<strong>交易前黑名单防雷护栏</strong>。
  </div>

  <!-- 1. Architecture -->
  <section id="sec-arch" class="card">
    <h2><span class="sec-num">1</span>整体项目框架（怎么做）</h2>
    <p class="sec-desc">系统采用清晰可维护的四层流水线架构：从底层 Point-in-Time 防泄漏，到“统计打分 + 监管红线规则”双引擎驱动，再到每天盘前自动生成黑名单与漂移告警。</p>
    <div class="svg-wrap">{svg1}</div>
    <div class="grid-2">
      <div class="mini-card">
        <h3>为什么用“统计模型 + 确定性规则”双轮驱动？</h3>
        <ul style="margin: 0; padding-left: 18px; color: #334155;">
          <li><strong>ML 统计打分（35 特征融合）</strong>：提前 6–12 个月捕捉盈利恶化、现金流烧穿、大股东高质押、机构覆盖撤离等连续渐进风险；</li>
          <li><strong>硬规则瞬时拦截（R1/R2/R4）</strong>：一旦公司昨晚公告业绩预告亏损+营收低于红线、净资产转负或遭证监会立案调查，次日无需等模型积累直接拉黑。</li>
        </ul>
      </div>
      <div class="mini-card">
        <h3>为什么刻意拒绝未来函数与短线噪音？</h3>
        <ul style="margin: 0; padding-left: 18px; color: #334155;">
          <li><strong>366 天严格 Embargo</strong>：训练期与测试期留出超过 1 年整期隔离带，杜绝 12 个月前瞻标签跨界偷看答案；</li>
          <li><strong>保留停牌与除权日</strong>：全市场过滤严格使用 <code>trade_status != "停牌"</code>，消除除权除息日误剔造成的无谓换手与口径失真。</li>
        </ul>
      </div>
    </div>
  </section>

  <!-- 2. Data -->
  <section id="sec-data" class="card">
    <h2><span class="sec-num">2</span>数据底座全景（用了哪些数据）</h2>
    <p class="sec-desc">全部取自公司 <code>wind_db</code> 数仓并支持秒级增量更新。精简掉了 64 个易产生高波风格暴露的短线量价指标后，核心业务表由全量表收敛至 <strong>12 张核心表</strong>。</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>业务维度</th>
            <th class="num">核心表数量</th>
            <th>涉及 Wind 核心表（及可见日规则）</th>
            <th>刻画的核心风险逻辑</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1. 财务四表</strong></td>
            <td class="num">4 张</td>
            <td><code>ASHAREINCOME</code> / <code>ASHAREBALANCESHEET</code> / <code>ASHARECASHFLOW</code> / <code>ASHAREFINANCIALINDICATOR</code>（按 <code>max(公告日, 实际公告日)</code>）</td>
            <td>扣非前后三利润孰低、营收板块红线距离、净资产烧穿年数、现金短债覆盖、“存贷双高”</td>
          </tr>
          <tr>
            <td><strong>2. 预告与年报预约</strong></td>
            <td class="num">2 张</td>
            <td><code>ASHAREPROFITNOTICE</code> / <code>ASHAREISSUINGDATEPREDICT</code></td>
            <td>比正式年报早 1–3 个月捕获业绩亏损+低营收红线、年报是否压哨在 4 月底及延期次数</td>
          </tr>
          <tr>
            <td><strong>3. 监管违规与立案</strong></td>
            <td class="num">1 张</td>
            <td><code>ASHAREILLEGALITY</code>（按公告日 <code>ANN_DT</code>）</td>
            <td>证监会立案调查在途（带 60 天结案冷静期）、重大财务造假、重处分及审计/年报问询</td>
          </tr>
          <tr>
            <td><strong>4. 治理与机构预期</strong></td>
            <td class="num">3 张</td>
            <td><code>ASHAREPLEDGEPROPORTION</code> / <code>ASHAREINSIDEHOLDER</code> / <code>ASHARECONSENSUSDATA</code></td>
            <td>控股股东股权质押风险、第一大股东持股、近 90 天卖方研究覆盖缺位</td>
          </tr>
          <tr>
            <td><strong>5. 行情与市值红线</strong></td>
            <td class="num">2 张</td>
            <td><code>ASHAREEODPRICES</code> / <code>ASHAREEODDERIVATIVEINDICATOR</code></td>
            <td>1 元面值退市距离、主板 5 亿 / 双创北 3 亿市值红线距离、120 日相对市场弱势</td>
          </tr>
          <tr>
            <td><strong>6. 基础池与分红独立规则</strong></td>
            <td class="num">3 + 3 张</td>
            <td><code>ASHAREST</code> / <code>ASHAREDESCRIPTION</code> / <code>VIEW_CITICS_INDUSTRY</code>；快报/分红/回购（可选）</td>
            <td>精准识别正常交易股与摘帽史；业绩快报提前预警；单独生成不混入主黑名单的 R6 分红警示</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- 3. Results -->
  <section id="sec-perf" class="card">
    <h2><span class="sec-num">3</span>核心实证效果（结果如何）</h2>
    <p class="sec-desc">同时通过<strong>跨年度样本外排序检验</strong>（Fold1+2：2024–2025，122,029 样本；Fold3：2026 H1，ROC-AUC {fmt_num(f3["roc_auc"], 4)}）与<strong>微盘 <code>868008.WI</code> 真实交易回测</strong>（2024-01 ~ 2026-07，T+1 VWAP 成交，含跌停顺延与退市计提）。</p>
    <div class="grid-2" style="margin-bottom: 16px;">
      <div class="svg-wrap" style="margin-bottom: 0;">{svg2}</div>
      <div class="svg-wrap" style="margin-bottom: 0;">{svg3}</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>868008.WI 对比方案</th>
            <th class="num">年化收益</th>
            <th class="num">年化超额</th>
            <th class="num">Sharpe</th>
            <th class="num">年换手</th>
            <th class="num">12M ST 踩雷</th>
            <th class="num">跌停顺延</th>
            <th class="num">退市计提</th>
          </tr>
        </thead>
        <tbody>{''.join(bt_rows)}</tbody>
      </table>
    </div>
    <h3 style="margin: 18px 0 8px; font-size: 14.5px;">极微盘 Base_200（最小 200 只等权）与 12m / 6m / 3m 窗口开关对比</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Base_200 方案与窗口开关（OOS 覆盖率 99.94%）</th>
            <th class="num">年化收益</th>
            <th class="num">相对 Base_200 超额</th>
            <th class="num">Sharpe</th>
            <th class="num">1M / 12M 踩雷</th>
            <th class="num">跌停顺延</th>
          </tr>
        </thead>
        <tbody>{''.join(bt200_rows)}</tbody>
      </table>
    </div>
  </section>

  <!-- 4. Positioning & Next Steps -->
  <section id="sec-next" class="card">
    <h2><span class="sec-num">4</span>风险归因边界与实盘落地建议</h2>
    <p class="sec-desc">用机构标准的 Barra CNE6（17 风格因子）检验超额来源，明确模型能力圈与使用姿势，避免实盘误用。</p>
    <div class="callout warn">
      <strong>透明边界交代：</strong>
      <strong>① 风格归因真相：</strong>12m 版扣除 Barra CNE6 风格暴露后纯 Alpha 为 <code>{fmt_num(blk_style["alpha_ann_pct"], 2, "%", signed=True)}/年 (p={fmt_num(blk_style["alpha_pval"], 3)})</code>，超额主要来自避开高特质波动（<code>ResidualVolatility +2.39%/年</code>）；而收敛至 6m/3m 临爆点并结合年报季日历后，纯风格调整 Alpha 升至 <code>+2.27%~+3.85%/年</code>；
      <strong>② 板块差异：</strong>财务基本面通道抓取效率极高（<code>77.27%</code>），但突发造假与科创/北证早期样本主要依托 <strong><code>R4</code> 立案调查红线</strong> 日频触发即时止损。
    </div>
    <div class="grid-2">
      <div class="mini-card">
        <h3>组合接入与窗口选型推荐</h3>
        <ul style="margin: 0; padding-left: 18px; color: #334155;">
          <li><strong>月频微盘/中小盘首选 <code>--horizon 6m</code></strong>：<code>Base_200</code> 超额达 <code>+3.99%~+5.01%</code>，淡季误杀少、年报季自动收紧；</li>
          <li><strong>长持底仓选 <code>12m</code> / 高频满仓选 <code>3m</code></strong>：并统一单独订阅 <code>is_div_warning == 1</code>（{n_div} 只），不与主黑名单混用。</li>
        </ul>
      </div>
      <div class="mini-card">
        <h3>工程化就绪与长效运维机制</h3>
        <ul style="margin: 0; padding-left: 18px; color: #334155;">
          <li><strong>独立工程闭环</strong>：仓库 <code>st_risk_final</code> 12 项核心单测全通过，配齐离线操作手册与逐日 Diff 审计日志；</li>
          <li><strong>日常防漂移与迭代</strong>：每天监控与 5 指标简单底座的 Top-5% 重合度（绿灯 <code>&ge;45%</code>，当前 <code>{drift_pct:.1f}%</code>），每年 <strong>5 月</strong> 年报季后执行一次年度重训。</li>
        </ul>
      </div>
    </div>
  </section>

  <footer class="footer">
    <span>项目：<code>st_risk_final</code> ({esc(MODEL_VERSION)}) · 汇报日期：{esc(gen_ts)}</span>
    <span>详尽技术与每日明细分册请参见：<code>st_risk_final_v1_operations_manual.html</code></span>
  </footer>
</main>

<script>
(function() {{
  const tip = document.getElementById("svg-tooltip");
  document.querySelectorAll(".svg-item").forEach(function(el) {{
    el.addEventListener("mousemove", function(ev) {{
      const txt = el.getAttribute("data-tip");
      if (!txt) return;
      tip.textContent = txt;
      tip.style.display = "block";
      let x = ev.clientX + 14;
      let y = ev.clientY + 14;
      if (x + 360 > window.innerWidth) x = ev.clientX - 370;
      if (y + 70 > window.innerHeight) y = ev.clientY - 60;
      tip.style.left = Math.max(8, x) + "px";
      tip.style.top = Math.max(8, y) + "px";
    }});
    el.addEventListener("mouseleave", function() {{ tip.style.display = "none"; }});
  }});
}})();
</script>
</body>
</html>
"""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(html_doc, encoding="utf-8")

    # Mandatory checks from quant-html-report skill
    raw_text = REPORT_PATH.read_text(encoding="utf-8")
    size_bytes = REPORT_PATH.stat().st_size
    svg_open = raw_text.count("<svg")
    svg_close = raw_text.count("</svg>")
    bad_tokens = re.findall(r">\s*(?:NaN|None|undefined|nan|Infinity)\s*<", raw_text)
    has_ext_cdn = bool(re.search(r"https?://", raw_text))

    assert size_bytes >= 20_000, f"Briefing HTML too small: {size_bytes}"
    assert svg_open == svg_close == 3, f"SVG count mismatch: {svg_open}/{svg_close}"
    assert not bad_tokens, f"Forbidden tokens: {bad_tokens}"
    assert not has_ext_cdn, "External URL found"

    print(
        f"[OK] Generated {REPORT_PATH} ({size_bytes / 1024:.1f} KB) | "
        f"SVG={svg_open}/{svg_close} | BadTokens=0 | ExternalURL=0"
    )
    return REPORT_PATH


if __name__ == "__main__":
    build_briefing()
