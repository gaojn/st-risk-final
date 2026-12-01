"""Experiment script: (1) Base_200 from 2020-01-02 to 2026-07-16; (2) 3M & 6M short-horizon ST prediction vs 12M."""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
SCRIPT_DIR = ROOT / "scripts"
for p in (SRC_DIR, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backtest_base200 import _build_st_masks, replicate_base200_pool  # noqa: E402
from st_risk.config import ASHARE_CACHE_DIR, FINAL_FEATURES, METRIC_DIR, OUTPUT_DIR, PRED_DIR  # noqa: E402
from st_risk.data_loader import compute_month_end_dates, fetch_barra_factor_return_l, load_local_raw  # noqa: E402
from st_risk.evaluator import barra_hac_attribution, prepare_market_data, simulate_batch_realistic  # noqa: E402
from st_risk.model import train_final_bundle  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass
class HorizonFold:
    name: str
    train_end: str
    test_start: str
    test_end: str


FOLDS_3M = [
    HorizonFold("Fold1_2024_OOS", "2023-09-28", "2023-12-29", "2024-11-29"),
    HorizonFold("Fold2_2025_OOS", "2024-09-30", "2024-12-31", "2025-11-28"),
    HorizonFold("Fold3_2026_H1", "2025-09-30", "2025-12-31", "2026-06-30"),
]

FOLDS_6M = [
    HorizonFold("Fold1_2024_OOS", "2023-06-30", "2023-12-29", "2024-11-29"),
    HorizonFold("Fold2_2025_OOS", "2024-06-28", "2024-12-31", "2025-11-28"),
    HorizonFold("Fold3_2026_H1", "2025-06-30", "2025-12-31", "2026-06-30"),
]


def _days_to_apr30(dt_series: pd.Series) -> np.ndarray:
    dts = pd.to_datetime(dt_series)
    out = np.empty(len(dts), dtype=float)
    for i, ts in enumerate(dts):
        yr = ts.year if (ts.month, ts.day) <= (4, 30) else ts.year + 1
        out[i] = float((pd.Timestamp(yr, 4, 30) - ts).days)
    return out


def _nav_stats(nav_vec: np.ndarray, dates: pd.DatetimeIndex) -> dict[str, float]:
    r = nav_vec[1:] / nav_vec[:-1] - 1.0
    n_days = len(r)
    cum_ret = (nav_vec[-1] / nav_vec[0] - 1.0) * 100.0
    ann_ret = ((nav_vec[-1] / nav_vec[0]) ** (252.0 / max(n_days, 1)) - 1.0) * 100.0
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0) * 100.0) if n_days > 1 else 0.0
    sharpe = float((np.mean(r) * 252.0) / (np.std(r, ddof=1) * np.sqrt(252.0) + 1e-12))
    peak = np.maximum.accumulate(nav_vec)
    max_dd = float(np.min(nav_vec / peak - 1.0) * 100.0)
    return {
        "days": int(n_days),
        "cum_ret_pct": round(cum_ret, 2),
        "ann_ret_pct": round(ann_ret, 2),
        "ann_vol_pct": round(ann_vol, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd, 2),
    }


def run_part1_base200_from_2020(raw: dict[str, pd.DataFrame]) -> dict:
    """Run Base_200 from 2020-01-02 ~ 2026-07-16 (both realistic cost and zero-cost)."""
    cal = raw["calendar"]
    me_all = compute_month_end_dates(cal, start_date="2019-12-31")
    dts_79 = [pd.Timestamp(d) for d in me_all if pd.Timestamp(d) <= pd.Timestamp("2026-06-30")]
    pool_79 = replicate_base200_pool(dts_79, raw["ashare_st"], raw["ashare_desc"], raw["eod_deriv"], raw["eod_prices"])

    cnt_by_dt = pool_79[pool_79["in_base_200"]].groupby("asof_date").size()
    assert int(cnt_by_dt.min()) == 200 and len(cnt_by_dt) == 79, f"Unexpected Base200 monthly counts: min={cnt_by_dt.min()}, n={len(cnt_by_dt)}"

    cols = ["code", "date", "open", "close", "vwap", "limit_up", "limit_down", "adj_close", "adj_vwap", "trade_status"]
    daily_df = pd.concat(
        [pd.read_parquet(ASHARE_CACHE_DIR / f"ashare_daily_{y}.parquet", columns=cols) for y in range(2020, 2027)],
        ignore_index=True,
    )
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df = daily_df.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)

    mkt = prepare_market_data(daily_df, pool_79, start_date="2020-01-02")
    n_r, n_u = len(mkt.signal_dates), len(mkt.codes)
    masks = np.zeros((1, n_r, n_u), dtype=bool)
    for ri, sd in enumerate(mkt.signal_dates):
        sub = pool_79[(pool_79["asof_date"] == sd) & pool_79["in_base_200"]]
        for c in sub["S_INFO_WINDCODE"]:
            si = mkt.code_to_idx.get(c, -1)
            if si >= 0:
                masks[0, ri, si] = True

    nav_cost, sum_cost = simulate_batch_realistic(mkt, masks)
    nav_zero, sum_zero = simulate_batch_realistic(mkt, masks, cost_buy=0.0, cost_sell=0.0)

    dts_idx = pd.to_datetime(mkt.dates)
    idx_2023_end = int(np.searchsorted(dts_idx, pd.Timestamp("2023-12-29"), side="right") - 1)
    idx_2024_start = int(np.searchsorted(dts_idx, pd.Timestamp("2024-01-02"), side="left"))

    def _slice_summary(nav_row: np.ndarray) -> dict:
        out = {
            "full_2020_2026_07": _nav_stats(nav_row, dts_idx),
            "sub_2020_2023": _nav_stats(nav_row[: idx_2023_end + 1], dts_idx[: idx_2023_end + 1]),
            "sub_2024_2026_07": _nav_stats(nav_row[idx_2024_start:], dts_idx[idx_2024_start:]),
            "yearly": {},
        }
        for yr in range(2020, 2027):
            yr_pos = np.where(dts_idx.year == yr)[0]
            if len(yr_pos) == 0:
                continue
            start_pos = max(0, int(yr_pos[0]) - 1) if yr > 2020 else int(yr_pos[0])
            end_pos = int(yr_pos[-1])
            st_yr = _nav_stats(nav_row[start_pos : end_pos + 1], dts_idx[start_pos : end_pos + 1])
            st_yr["period"] = f"{dts_idx[int(yr_pos[0])].strftime('%Y-%m-%d')}~{dts_idx[end_pos].strftime('%Y-%m-%d')}"
            out["yearly"][str(yr)] = st_yr
        return out

    res = {
        "n_months": len(dts_79),
        "window": f"{dts_idx[0].strftime('%Y-%m-%d')} ~ {dts_idx[-1].strftime('%Y-%m-%d')}",
        "realistic_cost": {
            "engine_summary": sum_cost.round(4).to_dict("records")[0],
            "slices": _slice_summary(nav_cost[0]),
        },
        "zero_fee": {
            "engine_summary": sum_zero.round(4).to_dict("records")[0],
            "slices": _slice_summary(nav_zero[0]),
        },
    }
    return res


def _run_horizon_oos(panel: pd.DataFrame, horizon_days: int, folds: list[HorizonFold], add_cal_feat: bool) -> pd.DataFrame:
    df = panel.copy()
    df["asof_date"] = pd.to_datetime(df["asof_date"])
    df["first_event_dt"] = pd.to_datetime(df["first_event_dt"], errors="coerce")
    days_ev = (df["first_event_dt"] - df["asof_date"]).dt.days
    df["y_any"] = (days_ev.notna() & (days_ev >= 1) & (days_ev <= horizon_days)).astype("int8")
    df["label_end_date"] = df["asof_date"] + pd.Timedelta(days=horizon_days)

    feat_cols = list(FINAL_FEATURES)
    if add_cal_feat:
        df["days_to_apr30"] = _days_to_apr30(df["asof_date"])
        feat_cols = feat_cols + ["days_to_apr30"]

    parts = []
    for f in folds:
        tr = df[df["asof_date"] <= pd.Timestamp(f.train_end)].copy()
        te = df[(df["asof_date"] >= pd.Timestamp(f.test_start)) & (df["asof_date"] <= pd.Timestamp(f.test_end))].copy()
        gap = (pd.Timestamp(te["asof_date"].min()) - pd.Timestamp(tr["asof_date"].max())).days
        assert pd.Timestamp(tr["label_end_date"].max()) < pd.Timestamp(te["asof_date"].min()), f"Leakage in {f.name}"
        assert gap >= horizon_days + 1, f"Gap {gap} < {horizon_days + 1}"

        bundle = train_final_bundle(tr, feature_cols=feat_cols, model_version=f"exp_{horizon_days}d_{f.name}")
        preds = bundle.predict_proba(te)
        te_out = te[["asof_date", "S_INFO_WINDCODE", "y_any", "R1_FIN_COMBO", "R2_NEG_EQUITY", "R4_LIAN_DIAOCHA"]].copy().reset_index(drop=True)
        te_out["fold"] = f.name
        te_out["prob"] = preds["prob_st_12m"].to_numpy()
        te_out["rank_pct"] = te_out.groupby("asof_date")["prob"].rank(pct=True, ascending=True)
        te_out["is_r124"] = ((te_out["R1_FIN_COMBO"] == 1) | (te_out["R2_NEG_EQUITY"] == 1) | (te_out["R4_LIAN_DIAOCHA"] == 1)).astype("int8")
        parts.append(te_out)
    return pd.concat(parts, ignore_index=True)


def _eval_multi_targets(oos_scores: pd.DataFrame, base_panel: pd.DataFrame, prob_col: str, label: str) -> dict:
    m = oos_scores.merge(
        base_panel[["asof_date", "S_INFO_WINDCODE", "first_event_dt", "y_any"]],
        on=["asof_date", "S_INFO_WINDCODE"],
        how="left",
        suffixes=("", "_orig12"),
    )
    m = m[m["asof_date"] <= pd.Timestamp("2025-11-28")].copy()
    m["first_event_dt"] = pd.to_datetime(m["first_event_dt"], errors="coerce")
    days_ev = (m["first_event_dt"] - pd.to_datetime(m["asof_date"])).dt.days
    m["rk"] = m.groupby("asof_date")[prob_col].rank(pct=True, ascending=True)

    out = {"model": label, "n": int(len(m))}
    for h_lbl, h_days in (("1m", 31), ("3m", 90), ("6m", 180), ("12m", 365)):
        yt = (days_ev.notna() & (days_ev >= 1) & (days_ev <= h_days)).astype(int)
        p = m[prob_col].to_numpy(dtype=float)
        rk = m["rk"].to_numpy(dtype=float)
        m[f"_yt_{h_lbl}"] = yt
        m[f"_hit2"] = ((rk >= 0.98) & (yt == 1)).astype(int)
        m[f"_hit3"] = ((rk >= 0.97) & (yt == 1)).astype(int)
        m[f"_hit5"] = ((rk >= 0.95) & (yt == 1)).astype(int)

        g = m.groupby("asof_date").agg(pos=(f"_yt_{h_lbl}", "sum"), h2=("_hit2", "sum"), h3=("_hit3", "sum"), h5=("_hit5", "sum"))
        g = g[g["pos"] > 0]
        out[h_lbl] = {
            "pos": int(yt.sum()),
            "rec2_pct": round(float((g["h2"] / g["pos"]).mean() * 100.0), 2),
            "rec3_pct": round(float((g["h3"] / g["pos"]).mean() * 100.0), 2),
            "rec5_pct": round(float((g["h5"] / g["pos"]).mean() * 100.0), 2),
            "pr_auc": round(float(average_precision_score(yt, p)), 4),
            "roc_auc": round(float(roc_auc_score(yt, p)), 4),
        }
    return out


def main() -> None:
    t0 = time.time()
    raw, _ = load_local_raw(allow_ck_deriv=False)
    part1 = run_part1_base200_from_2020(raw)

    panel = pd.read_parquet(OUTPUT_DIR / "panel_final_v1.parquet")
    panel["asof_date"] = pd.to_datetime(panel["asof_date"])
    oos_12m = pd.read_parquet(PRED_DIR / "oos_monthly_scores_final_v1.parquet")
    oos_12m["asof_date"] = pd.to_datetime(oos_12m["asof_date"])

    logger.info("Training OOS 6M (H=180d) & 3M (H=90d) short-horizon ensembles with strict embargo...")
    oos_6m = _run_horizon_oos(panel, 180, FOLDS_6M, add_cal_feat=False)
    oos_6m_cal = _run_horizon_oos(panel, 180, FOLDS_6M, add_cal_feat=True)
    oos_3m = _run_horizon_oos(panel, 90, FOLDS_3M, add_cal_feat=False)
    oos_3m_cal = _run_horizon_oos(panel, 90, FOLDS_3M, add_cal_feat=True)

    oos_12m_eval = oos_12m[["asof_date", "S_INFO_WINDCODE", "prob_st_12m", "is_blacklist"]].rename(columns={"prob_st_12m": "prob"})
    oos_cmp = [
        _eval_multi_targets(oos_12m_eval, panel, "prob", "12M_final_v1 (35f)"),
        _eval_multi_targets(oos_6m, panel, "prob", "6M_model (35f)"),
        _eval_multi_targets(oos_6m_cal, panel, "prob", "6M_model (+days_to_apr30)"),
        _eval_multi_targets(oos_3m, panel, "prob", "3M_model (35f)"),
        _eval_multi_targets(oos_3m_cal, panel, "prob", "3M_model (+days_to_apr30)"),
    ]

    # Backtest all horizon strategies on Base_200 (2024-01-02 ~ 2026-07-16)
    dts = sorted(oos_12m["asof_date"].unique())
    pool_b200 = replicate_base200_pool(dts, raw["ashare_st"], raw["ashare_desc"], raw["eod_deriv"], raw["eod_prices"])
    cols = ["code", "date", "open", "close", "vwap", "limit_up", "limit_down", "adj_close", "adj_vwap", "trade_status"]
    daily_df = pd.concat(
        [pd.read_parquet(ASHARE_CACHE_DIR / f"ashare_daily_{y}.parquet", columns=cols) for y in range(2024, 2027)],
        ignore_index=True,
    )
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df = daily_df.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)

    mkt = prepare_market_data(daily_df, pool_b200, start_date="2024-01-02")
    st_1m, st_12m = _build_st_masks(pool_b200, oos_12m, mkt)

    m = pool_b200.merge(
        oos_12m[["asof_date", "S_INFO_WINDCODE", "risk_rank_pct", "is_blacklist"]].rename(
            columns={"risk_rank_pct": "rk12", "is_blacklist": "bl12"}
        ),
        on=["asof_date", "S_INFO_WINDCODE"],
        how="left",
    ).merge(
        oos_6m_cal[["asof_date", "S_INFO_WINDCODE", "prob", "rank_pct", "is_r124"]].rename(
            columns={"prob": "p6c", "rank_pct": "rk6c", "is_r124": "r124"}
        ),
        on=["asof_date", "S_INFO_WINDCODE"],
        how="left",
    ).merge(
        oos_6m[["asof_date", "S_INFO_WINDCODE", "prob", "rank_pct"]].rename(columns={"prob": "p6", "rank_pct": "rk6"}),
        on=["asof_date", "S_INFO_WINDCODE"],
        how="left",
    ).merge(
        oos_3m_cal[["asof_date", "S_INFO_WINDCODE", "prob", "rank_pct"]].rename(columns={"prob": "p3c", "rank_pct": "rk3c"}),
        on=["asof_date", "S_INFO_WINDCODE"],
        how="left",
    ).merge(
        oos_3m[["asof_date", "S_INFO_WINDCODE", "prob", "rank_pct"]].rename(columns={"prob": "p3", "rank_pct": "rk3"}),
        on=["asof_date", "S_INFO_WINDCODE"],
        how="left",
    )
    for c in ("rk12", "rk6", "rk6c", "rk3", "rk3c"):
        m[c] = m[c].fillna(0.5)
    for c in ("p6", "p6c", "p3", "p3c", "bl12", "r124"):
        m[c] = m[c].fillna(0.0)

    strat_defs = [
        ("Base_200", lambda s: s["in_base_200"], "none"),
        ("12M_Top5_NoRefill", lambda s: s["in_base_200"] & (s["rk12"] < 0.95), "none"),
        ("12M_BL_NoRefill", lambda s: s["in_base_200"] & (s["bl12"] == 0), "none"),
        ("6M_Top2_NoRefill", lambda s: s["in_base_200"] & (s["rk6"] < 0.98), "none"),
        ("6M_Top3_NoRefill", lambda s: s["in_base_200"] & (s["rk6"] < 0.97), "none"),
        ("6M_Top5_NoRefill", lambda s: s["in_base_200"] & (s["rk6"] < 0.95), "none"),
        ("6MCal_Top3_NoRefill", lambda s: s["in_base_200"] & (s["rk6c"] < 0.97), "none"),
        ("6MCal_Top3_R124_NoRefill", lambda s: s["in_base_200"] & (s["rk6c"] < 0.97) & (s["r124"] == 0), "none"),
        ("6MCal_Prob5pct_NoRefill", lambda s: s["in_base_200"] & (s["p6c"] < 0.05), "none"),
        ("6MCal_Prob5pct_R124_Refill", lambda s: (s["p6c"] < 0.05) & (s["r124"] == 0), "refill200"),
        ("6MCal_Prob8pct_NoRefill", lambda s: s["in_base_200"] & (s["p6c"] < 0.08), "none"),
        ("3M_Top2_NoRefill", lambda s: s["in_base_200"] & (s["rk3"] < 0.98), "none"),
        ("3M_Top3_NoRefill", lambda s: s["in_base_200"] & (s["rk3"] < 0.97), "none"),
        ("3M_Top5_NoRefill", lambda s: s["in_base_200"] & (s["rk3"] < 0.95), "none"),
        ("3MCal_Top3_NoRefill", lambda s: s["in_base_200"] & (s["rk3c"] < 0.97), "none"),
        ("3MCal_Top3_R124_NoRefill", lambda s: s["in_base_200"] & (s["rk3c"] < 0.97) & (s["r124"] == 0), "none"),
        ("3MCal_Prob3pct_NoRefill", lambda s: s["in_base_200"] & (s["p3c"] < 0.03), "none"),
        ("3MCal_Prob5pct_NoRefill", lambda s: s["in_base_200"] & (s["p3c"] < 0.05), "none"),
        ("3MCal_Prob3pct_R124_Refill", lambda s: (s["p3c"] < 0.03) & (s["r124"] == 0), "refill200"),
    ]
    names = [x[0] for x in strat_defs]
    n_r, n_u = len(mkt.signal_dates), len(mkt.codes)
    masks = np.zeros((len(names), n_r, n_u), dtype=bool)
    for ri, sd in enumerate(mkt.signal_dates):
        sub = m[m["asof_date"] == sd].sort_values("mv_rank").reset_index(drop=True)
        for mi, (_, fn, mode) in enumerate(strat_defs):
            sel = sub[fn(sub)]
            if mode == "refill200":
                sel = sel.head(200)
            for c in sel["S_INFO_WINDCODE"]:
                si = mkt.code_to_idx.get(c, -1)
                if si >= 0:
                    masks[mi, ri, si] = True

    navs, sum_df = simulate_batch_realistic(mkt, masks, st_1m_masks=st_1m, st_12m_masks=st_12m)
    sum_df.insert(0, "strategy", names)
    base_ann = float(sum_df.loc[0, "ann_ret_pct"])
    sum_df["excess_ann_pct"] = sum_df["ann_ret_pct"] - base_ann
    sum_df["avg_dropped"] = 200.0 - sum_df["avg_holdings"]

    barra_df = fetch_barra_factor_return_l()
    barra_piv = barra_df.pivot(index="trade_date", columns="factor_name", values="ret").drop(columns=["未知"], errors="ignore")
    ret_dates = pd.to_datetime(mkt.dates[1:])
    d_rets = navs[:, 1:] / navs[:, :-1] - 1.0

    barra_rows = []
    for i, n in enumerate(names):
        if i == 0:
            barra_rows.append({"style_alpha": 0.0, "style_t": 0.0, "style_p": 1.0, "resvol_contrib": 0.0})
            continue
        ex = pd.Series(d_rets[i] - d_rets[0], index=ret_dates)
        sm = barra_hac_attribution(ex, barra_piv, maxlags=5)["style_model"]
        rv = next((f for f in sm["factors"] if f["name"] == "ResidualVolatility"), {"contrib_ann_pct": 0.0})
        barra_rows.append({
            "style_alpha": sm["alpha_ann_pct"],
            "style_t": sm["alpha_nw_t"],
            "style_p": sm["alpha_pval"],
            "resvol_contrib": rv["contrib_ann_pct"],
        })
    bdf = pd.DataFrame(barra_rows)
    full_bt = pd.concat([sum_df, bdf], axis=1)

    payload = {
        "part1_base200_from_2020": part1,
        "part2_oos_multi_horizon": oos_cmp,
        "part2_base200_backtest": full_bt.round(4).to_dict("records"),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = METRIC_DIR / "exp_short_horizon_base200.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print("\n=== PART 1: Base_200 from 2020-01-02 ~ 2026-07-16 ===")
    for mode_k in ("realistic_cost", "zero_fee"):
        s = part1[mode_k]["slices"]
        print(f"  [{mode_k}]")
        print(f"    Full 2020-01~2026-07: {s['full_2020_2026_07']}")
        print(f"    Sub  2020-01~2023-12: {s['sub_2020_2023']}")
        print(f"    Sub  2024-01~2026-07: {s['sub_2024_2026_07']}")
        for yr, yv in s["yearly"].items():
            print(f"      {yr} ({yv['period']}): ann={yv['ann_ret_pct']:+.2f}% | cum={yv['cum_ret_pct']:+.2f}% | mdd={yv['max_dd_pct']:.2f}%")

    print("\n=== PART 2A: Fold1+2 (2024-2025) OOS Multi-Target Comparison ===")
    for row in oos_cmp:
        print(
            f"  {row['model']:28s} | vs 3M: Rec3={row['3m']['rec3_pct']:5.2f}% Rec5={row['3m']['rec5_pct']:5.2f}% PR={row['3m']['pr_auc']:.4f}"
            f" | vs 6M: Rec5={row['6m']['rec5_pct']:5.2f}% PR={row['6m']['pr_auc']:.4f}"
            f" | vs 12M: Rec5={row['12m']['rec5_pct']:5.2f}% PR={row['12m']['pr_auc']:.4f}"
        )

    print("\n=== PART 2B: Base_200 Backtest (2024-01-02 ~ 2026-07-16) ===")
    print(full_bt[["strategy", "avg_holdings", "ann_ret_pct", "excess_ann_pct", "sharpe", "hit_1m_st_trades", "hit_12m_st_trades", "sell_defer_days", "style_alpha", "style_t", "style_p", "resvol_contrib"]].round(3).to_string(index=False))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
