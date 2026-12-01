"""Realistic T+1 VWAP Base-200 micro-cap backtest & control validation for st_risk_final_v1."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from st_risk.config import ASHARE_CACHE_DIR, METRIC_DIR, PRED_DIR  # noqa: E402
from st_risk.data_loader import fetch_barra_factor_return_l, load_local_raw  # noqa: E402
from st_risk.evaluator import (  # noqa: E402
    PreparedMarketData,
    barra_hac_attribution,
    circular_block_bootstrap_excess,
    prepare_market_data,
    simulate_batch_realistic,
)

logger = logging.getLogger(__file__)


def _build_st_interval_map(ashare_st: pd.DataFrame) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    st = ashare_st[ashare_st["S_TYPE_ST"].isin(["S", "Y", "L"])].copy()
    st["ENTRY_DT"] = pd.to_datetime(st["ENTRY_DT"], errors="coerce")
    st["REMOVE_DT"] = pd.to_datetime(st["REMOVE_DT"], errors="coerce")
    st["ANN_DT"] = pd.to_datetime(st["ANN_DT"], errors="coerce")
    valid_ann = st["ANN_DT"].notna() & (st["ANN_DT"] > pd.Timestamp("1990-01-01"))
    st["EVENT_DT"] = pd.to_datetime(np.where(valid_ann, np.minimum(st["ANN_DT"], st["ENTRY_DT"]), st["ENTRY_DT"]))
    mp: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for code, grp in st.groupby("S_INFO_WINDCODE"):
        mp[code] = [
            (r["EVENT_DT"], r["REMOVE_DT"] if pd.notna(r["REMOVE_DT"]) else pd.Timestamp("2099-12-31"))
            for _, r in grp.iterrows()
        ]
    return mp


def replicate_base200_pool(
    target_dates: list[pd.Timestamp],
    ashare_st: pd.DataFrame,
    ashare_desc: pd.DataFrame,
    eod_deriv: pd.DataFrame,
    eod_prices: pd.DataFrame,
) -> pd.DataFrame:
    """Build PIT Base-200 universe: non-ST, listed>=120d, non-BSE, amount>=500w RMB (5000 k-RMB), non-susp, MV asc."""
    sy_map = _build_st_interval_map(ashare_st)
    desc = ashare_desc[
        ["S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME", "S_INFO_LISTDATE", "S_INFO_DELISTDATE"]
    ].drop_duplicates("S_INFO_WINDCODE").copy()
    desc["S_INFO_LISTDATE"] = pd.to_datetime(desc["S_INFO_LISTDATE"], errors="coerce")
    desc["S_INFO_DELISTDATE"] = pd.to_datetime(desc["S_INFO_DELISTDATE"], errors="coerce")

    deriv = eod_deriv.copy()
    deriv["TRADE_DT"] = pd.to_datetime(deriv["TRADE_DT"])
    deriv = deriv.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last")

    px = eod_prices[pd.to_datetime(eod_prices["TRADE_DT"]).isin(target_dates)][
        ["S_INFO_WINDCODE", "TRADE_DT", "S_DQ_TRADESTATUS", "S_DQ_AMOUNT"]
    ].copy()
    px["TRADE_DT"] = pd.to_datetime(px["TRADE_DT"])
    px = px.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last")

    parts = []
    for dt in target_dates:
        dt = pd.Timestamp(dt)
        sub = deriv[deriv["TRADE_DT"] == dt][["S_INFO_WINDCODE", "S_VAL_MV"]].copy()
        sub = sub.merge(desc, on="S_INFO_WINDCODE", how="left")
        sub = sub.merge(
            px[px["TRADE_DT"] == dt][["S_INFO_WINDCODE", "S_DQ_TRADESTATUS", "S_DQ_AMOUNT"]],
            on="S_INFO_WINDCODE",
            how="left",
        )

        is_sh_sz = sub["S_INFO_WINDCODE"].str.endswith((".SH", ".SZ"), na=False)
        not_bse = sub["S_INFO_LISTBOARDNAME"].fillna("") != "北证"
        listed_ok = sub["S_INFO_LISTDATE"].notna() & ((dt - sub["S_INFO_LISTDATE"]).dt.days >= 120)
        not_delist = sub["S_INFO_DELISTDATE"].isna() | (sub["S_INFO_DELISTDATE"] > dt)
        not_susp = sub["S_DQ_TRADESTATUS"].fillna("停牌") != "停牌"
        # ASHAREEODPRICES.S_DQ_AMOUNT is in 1,000 RMB -> 5,000 k-RMB == 500 wan RMB
        amt_ok = sub["S_DQ_AMOUNT"].fillna(0.0) >= 5000.0
        mv_ok = sub["S_VAL_MV"].notna() & (sub["S_VAL_MV"] > 0)
        not_st = [not any(s_dt <= dt < e_dt for s_dt, e_dt in sy_map.get(c, ())) for c in sub["S_INFO_WINDCODE"]]

        elig = sub[is_sh_sz & not_bse & listed_ok & not_delist & not_susp & amt_ok & mv_ok & pd.Series(not_st, index=sub.index)].copy()
        elig = elig.sort_values(["S_VAL_MV", "S_INFO_WINDCODE"], ascending=[True, True]).reset_index(drop=True)
        elig["asof_date"] = dt
        elig["mv_rank"] = np.arange(1, len(elig) + 1)
        elig["in_base_200"] = elig["mv_rank"] <= 200
        parts.append(elig.head(600)[["asof_date", "S_INFO_WINDCODE", "S_VAL_MV", "mv_rank", "in_base_200"]])
    return pd.concat(parts, ignore_index=True)


def _build_st_masks(pool_df: pd.DataFrame, oos_df: pd.DataFrame, mkt: PreparedMarketData) -> tuple[np.ndarray, np.ndarray]:
    n_r, n_u = len(mkt.signal_dates), len(mkt.codes)
    m1 = np.zeros((n_r, n_u), dtype=bool)
    m12 = np.zeros((n_r, n_u), dtype=bool)
    merged = pool_df.merge(
        oos_df[["asof_date", "S_INFO_WINDCODE", "y_any", "first_event_dt"]],
        on=["asof_date", "S_INFO_WINDCODE"],
        how="left",
    )
    for ri, sd in enumerate(mkt.signal_dates):
        next_sd = mkt.signal_dates[ri + 1] if ri + 1 < len(mkt.signal_dates) else pd.Timestamp("2026-07-31")
        sub = merged[merged["asof_date"] == sd]
        for c, fev, y12 in zip(sub["S_INFO_WINDCODE"], sub["first_event_dt"], sub["y_any"].fillna(0)):
            si = mkt.code_to_idx.get(c, -1)
            if si < 0:
                continue
            fev_ts = pd.to_datetime(fev)
            if pd.notna(fev_ts) and (sd < fev_ts <= next_sd):
                m1[ri, si] = True
            if int(y12) == 1:
                m12[ri, si] = True
    return m1, m12


def _build_persistent_random_masks(
    pool_df: pd.DataFrame,
    mkt: PreparedMarketData,
    drop_counts: list[tuple[int, int]],
    n_sim: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_r, n_u = len(mkt.signal_dates), len(mkt.codes)
    masks_rf = np.zeros((n_sim, n_r, n_u), dtype=bool)
    masks_nr = np.zeros((n_sim, n_r, n_u), dtype=bool)
    rand_scores = rng.random((n_sim, n_u))

    for ri, sd in enumerate(mkt.signal_dates):
        sub = pool_df[pool_df["asof_date"] == sd].sort_values("mv_rank").reset_index(drop=True)
        idx_arr = np.array([mkt.code_to_idx.get(c, -1) for c in sub["S_INFO_WINDCODE"]], dtype=int)
        in200 = sub["in_base_200"].to_numpy(dtype=bool)
        in_idx = idx_arr[in200]
        ext_idx = idx_arr[~in200]
        in_idx = in_idx[in_idx >= 0]
        ext_idx = ext_idx[ext_idx >= 0]

        k_in, k_ext = drop_counts[ri]
        n_in_keep = max(0, len(in_idx) - k_in)
        n_ext_keep = max(0, len(ext_idx) - k_ext)
        need_ext = min(200 - n_in_keep, n_ext_keep)

        if n_in_keep > 0:
            sc_in = rand_scores[:, in_idx]
            keep_in_pos = np.argpartition(sc_in, n_in_keep - 1, axis=1)[:, :n_in_keep]
            sel_in_mat = in_idx[keep_in_pos]
            rows_idx = np.arange(n_sim)[:, None]
            masks_nr[rows_idx, ri, sel_in_mat] = True
            masks_rf[rows_idx, ri, sel_in_mat] = True

        if need_ext > 0 and n_ext_keep > 0:
            sc_ext = rand_scores[:, ext_idx]
            drop_thresh = np.partition(sc_ext, n_ext_keep - 1, axis=1)[:, n_ext_keep - 1 : n_ext_keep]
            keep_ext_mask = sc_ext <= drop_thresh
            ext_rank = np.cumsum(keep_ext_mask, axis=1)
            b_idx, e_pos = np.where(keep_ext_mask & (ext_rank <= need_ext))
            masks_rf[b_idx, ri, ext_idx[e_pos]] = True
    return masks_rf, masks_nr


def main() -> None:
    t0 = time.time()
    raw, _ = load_local_raw(allow_ck_deriv=False)
    oos = pd.read_parquet(PRED_DIR / "oos_monthly_scores_final_v1.parquet")
    oos["asof_date"] = pd.to_datetime(oos["asof_date"])

    dts = sorted(oos["asof_date"].unique())
    pool = replicate_base200_pool(dts, raw["ashare_st"], raw["ashare_desc"], raw["eod_deriv"], raw["eod_prices"])

    cols = ["code", "date", "open", "close", "vwap", "limit_up", "limit_down", "adj_close", "adj_vwap", "trade_status"]
    daily_df = pd.concat(
        [pd.read_parquet(ASHARE_CACHE_DIR / f"ashare_daily_{y}.parquet", columns=cols) for y in range(2024, 2027)],
        ignore_index=True,
    )
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df = daily_df.drop_duplicates(subset=["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)

    mkt = prepare_market_data(daily_df, pool, start_date="2024-01-02")
    st_1m, st_12m = _build_st_masks(pool, oos, mkt)

    merged = pool.merge(
        oos[["asof_date", "S_INFO_WINDCODE", "risk_rank_pct", "is_blacklist", "simple_rank_pct"]],
        on=["asof_date", "S_INFO_WINDCODE"],
        how="left",
    )
    b200_only = merged[merged["in_base_200"]]
    oos_cov_pct = float(b200_only["risk_rank_pct"].notna().mean() * 100.0)
    logger.info("Base_200 OOS score coverage across 31 months: %.2f%% (%d/%d)", oos_cov_pct, int(b200_only["risk_rank_pct"].notna().sum()), len(b200_only))

    merged["risk_rank_pct"] = merged["risk_rank_pct"].fillna(0.5)
    merged["is_blacklist"] = merged["is_blacklist"].fillna(0)
    merged["simple_rank_pct"] = merged["simple_rank_pct"].fillna(0.5)

    n_r, n_u = len(mkt.signal_dates), len(mkt.codes)
    names = [
        "Base_200",
        "Final_Drop_Top5_Refill200",
        "Final_Drop_Top5_NoRefill",
        "Final_Drop_Blacklist_Refill200",
        "Final_Drop_Blacklist_NoRefill",
        "Simple_Drop_Top5_Refill200",
        "SizeDrop_MatchedN_Refill200",
        "SizeDrop_MatchedN_NoRefill",
    ]
    masks = np.zeros((len(names), n_r, n_u), dtype=bool)
    dc_top5: list[tuple[int, int]] = []
    dc_bl: list[tuple[int, int]] = []
    mv_medians: dict[str, list[float]] = {n: [] for n in names}

    for ri, sd in enumerate(mkt.signal_dates):
        sub = merged[merged["asof_date"] == sd].sort_values("mv_rank").reset_index(drop=True)
        keep_top5 = sub["risk_rank_pct"] < 0.95
        keep_bl = sub["is_blacklist"] == 0
        keep_sm = sub["simple_rank_pct"] < 0.95

        k_in = int((sub["in_base_200"] & (~keep_top5)).sum())
        k_ext = int(((~sub["in_base_200"]) & (~keep_top5)).sum())
        dc_top5.append((k_in, k_ext))
        dc_bl.append((int((sub["in_base_200"] & (~keep_bl)).sum()), int(((~sub["in_base_200"]) & (~keep_bl)).sum())))

        sels = {
            "Base_200": sub[sub["in_base_200"]],
            "Final_Drop_Top5_Refill200": sub[keep_top5].head(200),
            "Final_Drop_Top5_NoRefill": sub[keep_top5 & sub["in_base_200"]],
            "Final_Drop_Blacklist_Refill200": sub[keep_bl].head(200),
            "Final_Drop_Blacklist_NoRefill": sub[keep_bl & sub["in_base_200"]],
            "Simple_Drop_Top5_Refill200": sub[keep_sm].head(200),
            "SizeDrop_MatchedN_Refill200": sub.iloc[k_in : k_in + 200],
            "SizeDrop_MatchedN_NoRefill": sub[sub["in_base_200"]].iloc[k_in:],
        }
        for mi, n in enumerate(names):
            sel = sels[n]
            mv_medians[n].append(float(sel["S_VAL_MV"].median() / 1e4))
            for c in sel["S_INFO_WINDCODE"]:
                si = mkt.code_to_idx.get(c, -1)
                if si >= 0:
                    masks[mi, ri, si] = True

    navs, sum_df = simulate_batch_realistic(mkt, masks, st_1m_masks=st_1m, st_12m_masks=st_12m)
    sum_df.insert(0, "strategy", names)
    base_ann = float(sum_df.loc[0, "ann_ret_pct"])
    sum_df["excess_ann_pct"] = sum_df["ann_ret_pct"] - base_ann
    sum_df["median_mv_yi"] = [round(float(np.mean(mv_medians[n])), 3) for n in names]

    # Persistent turnover-matched random blacklist controls (N=1000)
    rand_top5_rf, rand_top5_nr = _build_persistent_random_masks(pool, mkt, dc_top5, n_sim=1000, seed=42)
    _, rand_t5_rf_sum = simulate_batch_realistic(mkt, rand_top5_rf, st_1m_masks=st_1m, st_12m_masks=st_12m)
    _, rand_t5_nr_sum = simulate_batch_realistic(mkt, rand_top5_nr, st_1m_masks=st_1m, st_12m_masks=st_12m)

    rand_bl_rf, rand_bl_nr = _build_persistent_random_masks(pool, mkt, dc_bl, n_sim=1000, seed=43)
    _, rand_bl_rf_sum = simulate_batch_realistic(mkt, rand_bl_rf, st_1m_masks=st_1m, st_12m_masks=st_12m)
    _, rand_bl_nr_sum = simulate_batch_realistic(mkt, rand_bl_nr, st_1m_masks=st_1m, st_12m_masks=st_12m)

    def _rand_cmp(rdf: pd.DataFrame, obs_row: pd.Series) -> dict[str, Any]:
        ex = rdf["ann_ret_pct"].to_numpy(dtype="float64") - base_ann
        st12 = rdf["hit_12m_st_trades"].to_numpy(dtype="float64")
        obs_ex = float(obs_row["ann_ret_pct"] - base_ann)
        obs_st = int(obs_row["hit_12m_st_trades"])
        return {
            "rand_mean_excess_ann_pct": round(float(np.mean(ex)), 4),
            "rand_p05_p95": [round(float(np.quantile(ex, 0.05)), 4), round(float(np.quantile(ex, 0.95)), 4)],
            "rand_avg_turnover_pct": round(float(rdf["ann_turnover_pct"].mean()), 1),
            "rand_mean_st12": round(float(np.mean(st12)), 1),
            "obs_excess_ann_pct": round(obs_ex, 4),
            "excess_p_one_sided": round(float((np.sum(ex >= obs_ex) + 1) / (len(ex) + 1)), 4),
            "obs_st12": obs_st,
            "st12_p_one_sided": round(float((np.sum(st12 <= obs_st) + 1) / (len(st12) + 1)), 4),
        }

    row_map = {r["strategy"]: r for _, r in sum_df.iterrows()}
    rand_controls = {
        "Final_Top5_Refill200_vs_RandomPersist": _rand_cmp(rand_t5_rf_sum, row_map["Final_Drop_Top5_Refill200"]),
        "Final_Top5_NoRefill_vs_RandomPersist": _rand_cmp(rand_t5_nr_sum, row_map["Final_Drop_Top5_NoRefill"]),
        "Final_Blacklist_Refill200_vs_RandomPersist": _rand_cmp(rand_bl_rf_sum, row_map["Final_Drop_Blacklist_Refill200"]),
        "Final_Blacklist_NoRefill_vs_RandomPersist": _rand_cmp(rand_bl_nr_sum, row_map["Final_Drop_Blacklist_NoRefill"]),
    }

    barra_df = fetch_barra_factor_return_l()
    barra_piv = barra_df.pivot(index="trade_date", columns="factor_name", values="ret")
    if "未知" in barra_piv.columns:
        barra_piv = barra_piv.drop(columns=["未知"])

    ret_dates = pd.to_datetime(mkt.dates[1:])
    d_rets = navs[:, 1:] / navs[:, :-1] - 1.0
    excess_map = {n: pd.Series(d_rets[i] - d_rets[0], index=ret_dates) for i, n in enumerate(names) if i > 0}
    barra_attr = {n: barra_hac_attribution(ex, barra_piv, maxlags=5) for n, ex in excess_map.items()}

    style_cols = ["Country"] + sorted(c for c in barra_piv.columns if c.isascii() and c != "Country")
    barra_style = barra_piv[style_cols]
    boot_bt = {
        "Final_Refill200_vs_Simple_Refill200": circular_block_bootstrap_excess(
            excess_map["Final_Drop_Top5_Refill200"], excess_map["Simple_Drop_Top5_Refill200"], barra_style_df=barra_style, block_len=21, n_boot=1000, seed=42
        ),
        "Final_NoRefill_vs_SizeDrop_NoRefill": circular_block_bootstrap_excess(
            excess_map["Final_Drop_Top5_NoRefill"], excess_map["SizeDrop_MatchedN_NoRefill"], barra_style_df=barra_style, block_len=21, n_boot=1000, seed=43
        ),
        "Final_Blacklist_Refill200": circular_block_bootstrap_excess(
            excess_map["Final_Drop_Blacklist_Refill200"], barra_style_df=barra_style, block_len=21, n_boot=1000, seed=44
        ),
        "Final_Blacklist_NoRefill": circular_block_bootstrap_excess(
            excess_map["Final_Drop_Blacklist_NoRefill"], barra_style_df=barra_style, block_len=21, n_boot=1000, seed=45
        ),
    }

    payload = {
        "pool_spec": "MV smallest 200 eq-weight (ex-ST, listed>=120d, non-BSE, amount>=500w RMB, non-suspended)",
        "oos_coverage_pct": round(oos_cov_pct, 2),
        "window": f"{pd.Timestamp(mkt.dates[0]).strftime('%Y-%m-%d')} ~ {pd.Timestamp(mkt.dates[-1]).strftime('%Y-%m-%d')}",
        "n_rebal_months": len(mkt.signal_dates),
        "n_trade_days": len(mkt.dates),
        "strategies": sum_df.round(4).to_dict("records"),
        "random_persist_controls": rand_controls,
        "barra_attribution": barra_attr,
        "block_bootstrap": boot_bt,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = METRIC_DIR / "final_v1_base200_backtest.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print(f"\n=== Base-200 Realistic Backtest ({payload['window']}, T+1 VWAP, OOS Cov={oos_cov_pct:.2f}%) ===")
    print(sum_df[["strategy", "avg_holdings", "ann_ret_pct", "excess_ann_pct", "sharpe", "max_dd_pct", "ann_turnover_pct", "hit_1m_st_trades", "hit_12m_st_trades", "sell_defer_days", "delist_writeoffs", "median_mv_yi"]].round(3).to_string(index=False))
    print("\n=== Persistent Random Control (N=1000) ===")
    for k, v in rand_controls.items():
        print(f"  {k}: ObsEx={v['obs_excess_ann_pct']:+.2f}% vs Rand={v['rand_mean_excess_ann_pct']:+.2f}% (p={v['excess_p_one_sided']:.4f}) | ST12={v['obs_st12']} vs {v['rand_mean_st12']} (p={v['st12_p_one_sided']:.4f})")
    print("\n=== Barra CNE6 HAC Attribution ===")
    for s in ["Final_Drop_Top5_Refill200", "Final_Drop_Top5_NoRefill", "Final_Drop_Blacklist_Refill200", "Final_Drop_Blacklist_NoRefill"]:
        ba = barra_attr[s]
        sm = ba["style_model"]
        print(f"  {s:32s}: Raw={ba['raw_excess_ann_pct']:+.2f}% | StyleAlpha={sm['alpha_ann_pct']:+.2f}% (t={sm['alpha_nw_t']:+.2f}, p={sm['alpha_pval']:.4f}, R2={sm['r2']:.3f})")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
