"""Strict PIT biweekly (every 10 trading days) Base_200 backtest with hysteresis & 6m/12m switch."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
SCRIPT_DIR = ROOT / "scripts"
for p in (SRC_DIR, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backtest_base200 import replicate_base200_pool  # noqa: E402
from st_risk.config import ASHARE_CACHE_DIR, METRIC_DIR, OUTPUT_DIR, get_horizon_config  # noqa: E402
from st_risk.data_loader import _normalize_df, fetch_barra_factor_return_l, load_local_raw  # noqa: E402
from st_risk.db import query_df  # noqa: E402
from st_risk.evaluator import PreparedMarketData, barra_hac_attribution, prepare_market_data, simulate_batch_realistic  # noqa: E402
from st_risk.feature_builder import build_single_date_features, compute_days_to_apr30, prepare_feature_context  # noqa: E402
from st_risk.label_builder import get_normal_universe_at_date  # noqa: E402
from st_risk.model import HORIZON_FOLDS, assert_fold_embargo, train_final_bundle  # noqa: E402

logger = logging.getLogger(__name__)
BW_DERIV_CACHE = OUTPUT_DIR / "biweekly_eod_deriv.parquet"


def get_biweekly_signal_dates(cal_df: pd.DataFrame, start: str = "2023-12-29", end: str = "2026-06-30", step: int = 10) -> list[pd.Timestamp]:
    dts = sorted(pd.to_datetime(cal_df["TRADE_DT"]).drop_duplicates())
    s_ts, e_ts = pd.Timestamp(start), pd.Timestamp(end)
    i0 = next(i for i, d in enumerate(dts) if d >= s_ts)
    return [pd.Timestamp(dts[i]) for i in range(i0, len(dts), step) if pd.Timestamp(dts[i]) <= e_ts]


def fetch_biweekly_deriv(dates: list[pd.Timestamp]) -> pd.DataFrame:
    need = {pd.Timestamp(d) for d in dates}
    if BW_DERIV_CACHE.exists():
        cached = pd.read_parquet(BW_DERIV_CACHE)
        cached["TRADE_DT"] = pd.to_datetime(cached["TRADE_DT"])
        have = set(cached["TRADE_DT"].unique())
        if need.issubset(have):
            return cached[cached["TRADE_DT"].isin(need)].reset_index(drop=True)

    dt_list = ", ".join(f"toDate('{d.strftime('%Y-%m-%d')}')" for d in sorted(need))
    sql = f"""
    SELECT S_INFO_WINDCODE, TRADE_DT,
           toFloat64OrNull(toString(S_VAL_MV)) AS S_VAL_MV,
           toFloat64OrNull(toString(S_DQ_MV)) AS S_DQ_MV,
           toFloat64OrNull(toString(S_DQ_CLOSE_TODAY)) AS S_DQ_CLOSE_TODAY,
           toFloat64OrNull(toString(S_DQ_TURN)) AS S_DQ_TURN,
           toFloat64OrNull(toString(S_DQ_FREETURNOVER)) AS S_DQ_FREETURNOVER,
           toFloat64OrNull(toString(S_VAL_PB_NEW)) AS S_VAL_PB_NEW
    FROM wind_db.ASHAREEODDERIVATIVEINDICATOR
    WHERE TRADE_DT IN ({dt_list})
    """
    df = _normalize_df(query_df(sql), date_cols=("TRADE_DT",))
    df = df.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last").sort_values(["TRADE_DT", "S_INFO_WINDCODE"]).reset_index(drop=True)
    df.to_parquet(BW_DERIV_CACHE, index=False)
    logger.info("Cached %d biweekly eod_deriv rows -> %s", len(df), BW_DERIV_CACHE)
    return df


def _build_st_event_map(ashare_st: pd.DataFrame) -> dict[str, list[pd.Timestamp]]:
    st = ashare_st[ashare_st["S_TYPE_ST"].isin(["S", "Y", "L"])].copy()
    st["ENTRY_DT"] = pd.to_datetime(st["ENTRY_DT"], errors="coerce")
    st["ANN_DT"] = pd.to_datetime(st["ANN_DT"], errors="coerce")
    valid_ann = st["ANN_DT"].notna() & (st["ANN_DT"] > pd.Timestamp("1990-01-01"))
    st["EVENT_DT"] = pd.to_datetime(np.where(valid_ann, np.minimum(st["ANN_DT"], st["ENTRY_DT"]), st["ENTRY_DT"]))
    return st.groupby("S_INFO_WINDCODE")["EVENT_DT"].apply(lambda s: sorted(s.dropna().tolist())).to_dict()


def _build_bw_st_masks(pool_df: pd.DataFrame, ev_map: dict[str, list[pd.Timestamp]], mkt: PreparedMarketData) -> tuple[np.ndarray, np.ndarray]:
    n_r, n_u = len(mkt.signal_dates), len(mkt.codes)
    m1p = np.zeros((n_r, n_u), dtype=bool)
    m12 = np.zeros((n_r, n_u), dtype=bool)
    for ri, sd in enumerate(mkt.signal_dates):
        next_sd = mkt.signal_dates[ri + 1] if ri + 1 < len(mkt.signal_dates) else pd.Timestamp("2026-07-31")
        sub = pool_df[pool_df["asof_date"] == sd]
        for c in sub["S_INFO_WINDCODE"]:
            si = mkt.code_to_idx.get(c, -1)
            if si < 0:
                continue
            for ev in ev_map.get(c, ()):
                if ev > sd:
                    if ev <= next_sd:
                        m1p[ri, si] = True
                    if (ev - sd).days <= 365:
                        m12[ri, si] = True
                    break
    return m1p, m12


def _score_biweekly_oos(panel_orig: pd.DataFrame, bw_feats: pd.DataFrame, max_obs_dt: pd.Timestamp, horizon: str) -> pd.DataFrame:
    hcfg = get_horizon_config(horizon)
    folds = HORIZON_FOLDS[horizon]
    panel = panel_orig.copy()
    panel["asof_date"] = pd.to_datetime(panel["asof_date"])
    if hcfg.use_calendar_feature and "days_to_apr30" not in panel.columns:
        panel["days_to_apr30"] = panel["asof_date"].map(compute_days_to_apr30)

    if horizon != "12m":
        panel["first_event_dt"] = pd.to_datetime(panel["first_event_dt"], errors="coerce")
        days_ev = (panel["first_event_dt"] - panel["asof_date"]).dt.days
        panel["y_any"] = (days_ev.notna() & (days_ev >= 1) & (days_ev <= hcfg.horizon_days)).astype("int8")
        panel["label_end_date"] = panel["asof_date"] + pd.Timedelta(days=hcfg.horizon_days)
        panel["label_complete"] = panel["label_end_date"] <= max_obs_dt
    else:
        panel["label_end_date"] = pd.to_datetime(panel["label_end_date"])

    fold_windows = [
        (folds[0], pd.Timestamp("2023-12-29"), pd.Timestamp("2024-12-30")),
        (folds[1], pd.Timestamp("2024-12-31"), pd.Timestamp("2025-12-30")),
        (folds[2], pd.Timestamp("2025-12-31"), pd.Timestamp("2026-06-30")),
    ]
    parts = []
    for fold, te_lo, te_hi in fold_windows:
        tr = panel[(panel["asof_date"] <= pd.Timestamp(fold.train_end)) & (panel["label_complete"])].copy()
        te = bw_feats[(bw_feats["asof_date"] >= te_lo) & (bw_feats["asof_date"] <= te_hi)].copy()
        assert not te.empty, f"No biweekly test rows in {fold.name}"
        assert_fold_embargo(tr, te, f"bw_{horizon}_{fold.name}", embargo_days=hcfg.embargo_days)

        bundle = train_final_bundle(
            tr,
            feature_cols=list(hcfg.feature_cols),
            model_version=f"bw_{horizon}_{fold.name}",
            horizon=hcfg.name,
            horizon_days=hcfg.horizon_days,
            trigger_mode=hcfg.trigger_mode,
            prob_threshold=hcfg.prob_threshold,
        )
        sc = bundle.score_cross_section(te)
        parts.append(sc[["asof_date", "S_INFO_WINDCODE", "prob_st_12m", "risk_rank_pct", "is_blacklist", "R1_FIN_COMBO", "R2_NEG_EQUITY", "R4_LIAN_DIAOCHA"]])
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    t0 = time.time()
    raw, _ = load_local_raw(allow_ck_deriv=False)
    bw_dates = get_biweekly_signal_dates(raw["calendar"], start="2023-12-29", end="2026-06-30", step=10)
    bw_deriv = fetch_biweekly_deriv(bw_dates)

    raw_bw = dict(raw)
    raw_bw["eod_deriv"] = bw_deriv

    logger.info("Extracting PIT features across %d biweekly cross-sections...", len(bw_dates))
    ctx = prepare_feature_context(raw_bw, bw_dates, lookback_px_days=None)
    cs_parts = []
    for dt in bw_dates:
        cs_base = get_normal_universe_at_date(dt, raw_bw)
        cs_parts.append(build_single_date_features(dt, cs_base, ctx))
    bw_feats = pd.concat(cs_parts, ignore_index=True)
    bw_feats["asof_date"] = pd.to_datetime(bw_feats["asof_date"])

    panel = pd.read_parquet(OUTPUT_DIR / "panel_final_v1.parquet")
    max_obs_dt = pd.to_datetime(raw["eod_prices"]["TRADE_DT"]).max()
    oos12 = _score_biweekly_oos(panel, bw_feats, max_obs_dt, "12m")
    oos6 = _score_biweekly_oos(panel, bw_feats, max_obs_dt, "6m")

    pool = replicate_base200_pool(bw_dates, raw["ashare_st"], raw["ashare_desc"], bw_deriv, raw["eod_prices"])
    cnt_min = int(pool[pool["in_base_200"]].groupby("asof_date").size().min())
    assert cnt_min == 200, f"Biweekly Base_200 min count={cnt_min} < 200"

    cols = ["code", "date", "open", "close", "vwap", "limit_up", "limit_down", "adj_close", "adj_vwap", "trade_status"]
    daily_df = pd.concat(
        [pd.read_parquet(ASHARE_CACHE_DIR / f"ashare_daily_{y}.parquet", columns=cols) for y in range(2024, 2027)],
        ignore_index=True,
    )
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df = daily_df.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)

    mkt = prepare_market_data(daily_df, pool, start_date="2024-01-02")
    ev_map = _build_st_event_map(raw["ashare_st"])
    st_1p, st_12m = _build_bw_st_masks(pool, ev_map, mkt)

    m = (
        pool
        .merge(
            oos12[["asof_date", "S_INFO_WINDCODE", "prob_st_12m", "risk_rank_pct", "is_blacklist", "R1_FIN_COMBO", "R2_NEG_EQUITY", "R4_LIAN_DIAOCHA"]].rename(
                columns={"prob_st_12m": "p12", "risk_rank_pct": "rk12", "is_blacklist": "bl12"}
            ),
            on=["asof_date", "S_INFO_WINDCODE"],
            how="left",
        )
        .merge(
            oos6[["asof_date", "S_INFO_WINDCODE", "prob_st_12m", "is_blacklist"]].rename(
                columns={"prob_st_12m": "p6", "is_blacklist": "bl6"}
            ),
            on=["asof_date", "S_INFO_WINDCODE"],
            how="left",
        )
    )
    m["p12"] = m["p12"].fillna(0.0)
    m["p6"] = m["p6"].fillna(0.0)
    m["rk12"] = m["rk12"].fillna(0.5)
    m["bl12"] = m["bl12"].fillna(0).astype(int)
    m["bl6"] = m["bl6"].fillna(0).astype(int)
    for rc in ("R1_FIN_COMBO", "R2_NEG_EQUITY", "R4_LIAN_DIAOCHA"):
        m[rc] = m[rc].fillna(0).astype(int)
    m["hard124"] = (m["R1_FIN_COMBO"] | m["R2_NEG_EQUITY"] | m["R4_LIAN_DIAOCHA"]).astype(int)

    names = [
        "Base_200_Biweekly",
        "6m_Prob5pct_NoRefill",
        "6m_Prob5pct_Hyst5_7_NoRefill",
        "6m_BL_NoRefill",
        "6m_BL_Hyst5_7_NoRefill",
        "6m_BL_Refill200",
        "6m_BL_Hyst5_7_Refill200",
        "12m_BL_NoRefill",
        "12m_BL_Hyst5_3_NoRefill",
        "12m_Pool200_Drop50_Hold150",
        "12m_Pool200_Drop50_Hyst_Hold150",
    ]
    n_r, n_u = len(mkt.signal_dates), len(mkt.codes)
    masks = np.zeros((len(names), n_r, n_u), dtype=bool)
    prev_held: dict[str, set[str]] = {n: set() for n in names}

    for ri, sd in enumerate(mkt.signal_dates):
        sub = m[m["asof_date"] == sd].sort_values("mv_rank").reset_index(drop=True)
        in200 = sub[sub["in_base_200"]]
        h = prev_held

        # Stateful selections
        s_6p_nr = in200[in200["p6"] < 0.05]
        s_6p_hyst = in200[
            (in200["S_INFO_WINDCODE"].isin(h["6m_Prob5pct_Hyst5_7_NoRefill"]) & (in200["p6"] < 0.07))
            | (~in200["S_INFO_WINDCODE"].isin(h["6m_Prob5pct_Hyst5_7_NoRefill"]) & (in200["p6"] < 0.05))
        ]

        s_6bl_nr = in200[in200["bl6"] == 0]
        s_6bl_hyst = in200[(in200["hard124"] == 0) & (
            (in200["S_INFO_WINDCODE"].isin(h["6m_BL_Hyst5_7_NoRefill"]) & (in200["p6"] < 0.07))
            | (~in200["S_INFO_WINDCODE"].isin(h["6m_BL_Hyst5_7_NoRefill"]) & (in200["p6"] < 0.05))
        )]

        s_6bl_rf = sub[sub["bl6"] == 0].head(200)
        cand_hyst_rf = sub[(sub["hard124"] == 0) & (
            (sub["S_INFO_WINDCODE"].isin(h["6m_BL_Hyst5_7_Refill200"]) & (sub["p6"] < 0.07))
            | (~sub["S_INFO_WINDCODE"].isin(h["6m_BL_Hyst5_7_Refill200"]) & (sub["p6"] < 0.05))
        )].head(200)

        s_12bl_nr = in200[in200["bl12"] == 0]
        s_12bl_hyst = in200[(in200["hard124"] == 0) & (
            (in200["S_INFO_WINDCODE"].isin(h["12m_BL_Hyst5_3_NoRefill"]) & (in200["rk12"] < 0.97))
            | (~in200["S_INFO_WINDCODE"].isin(h["12m_BL_Hyst5_3_NoRefill"]) & (in200["rk12"] < 0.95))
        )]

        s_d50 = in200.sort_values("p12", ascending=True).head(150)
        # Drop50 with R1/R2/R4 first + small hysteresis bonus (reduce effective risk score for held stocks outside hard124 unless extreme)
        d50_tmp = in200.copy()
        is_h_d50 = d50_tmp["S_INFO_WINDCODE"].isin(h["12m_Pool200_Drop50_Hyst_Hold150"])
        d50_tmp["eff_risk"] = np.where(d50_tmp["hard124"] == 1, 10.0 + d50_tmp["p12"], np.where(is_h_d50, d50_tmp["p12"] - 0.03, d50_tmp["p12"]))
        s_d50_hyst = d50_tmp.sort_values("eff_risk", ascending=True).head(150)

        sels = {
            "Base_200_Biweekly": in200,
            "6m_Prob5pct_NoRefill": s_6p_nr,
            "6m_Prob5pct_Hyst5_7_NoRefill": s_6p_hyst,
            "6m_BL_NoRefill": s_6bl_nr,
            "6m_BL_Hyst5_7_NoRefill": s_6bl_hyst,
            "6m_BL_Refill200": s_6bl_rf,
            "6m_BL_Hyst5_7_Refill200": cand_hyst_rf,
            "12m_BL_NoRefill": s_12bl_nr,
            "12m_BL_Hyst5_3_NoRefill": s_12bl_hyst,
            "12m_Pool200_Drop50_Hold150": s_d50,
            "12m_Pool200_Drop50_Hyst_Hold150": s_d50_hyst,
        }
        for mi, n in enumerate(names):
            codes_sel = list(sels[n]["S_INFO_WINDCODE"])
            prev_held[n] = set(codes_sel)
            for c in codes_sel:
                si = mkt.code_to_idx.get(c, -1)
                if si >= 0:
                    masks[mi, ri, si] = True

    navs, sum_df = simulate_batch_realistic(mkt, masks, st_1m_masks=st_1p, st_12m_masks=st_12m)
    sum_df = sum_df.rename(columns={"hit_1m_st_trades": "hit_1p_biweekly_st"})
    sum_df.insert(0, "strategy", names)
    base_ann = float(sum_df.loc[0, "ann_ret_pct"])
    sum_df["excess_ann_pct"] = sum_df["ann_ret_pct"] - base_ann

    barra_df = fetch_barra_factor_return_l()
    barra_piv = barra_df.pivot(index="trade_date", columns="factor_name", values="ret").drop(columns=["未知"], errors="ignore")
    ret_dates = pd.to_datetime(mkt.dates[1:])
    d_rets = navs[:, 1:] / navs[:, :-1] - 1.0

    alphas, alpha_ps, rvs = [0.0], [1.0], [0.0]
    for i in range(1, len(names)):
        ex = pd.Series(d_rets[i] - d_rets[0], index=ret_dates)
        sm = barra_hac_attribution(ex, barra_piv, maxlags=5)["style_model"]
        rv = next((f for f in sm["factors"] if f["name"] == "ResidualVolatility"), {"contrib_ann_pct": 0.0})
        alphas.append(sm["alpha_ann_pct"])
        alpha_ps.append(sm["alpha_pval"])
        rvs.append(rv["contrib_ann_pct"])
    sum_df["style_alpha"] = alphas
    sum_df["style_p"] = alpha_ps
    sum_df["resvol_contrib"] = rvs

    payload = {
        "rebalance_freq": "every_10_trading_days",
        "n_rebal_periods": len(mkt.signal_dates),
        "window": f"{pd.Timestamp(mkt.dates[0]).strftime('%Y-%m-%d')} ~ {pd.Timestamp(mkt.dates[-1]).strftime('%Y-%m-%d')}",
        "n_trade_days": len(mkt.dates),
        "strategies": sum_df.round(4).to_dict("records"),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = METRIC_DIR / "final_v1_base200_biweekly_backtest.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print(f"\n=== Biweekly (10d) Base_200 Realistic Backtest ({payload['window']}, {payload['n_rebal_periods']} periods) ===")
    print(
        sum_df[[
            "strategy", "avg_holdings", "ann_ret_pct", "excess_ann_pct", "sharpe",
            "max_dd_pct", "ann_turnover_pct", "hit_1p_biweekly_st", "hit_12m_st_trades",
            "sell_defer_days", "delist_writeoffs", "style_alpha", "resvol_contrib",
        ]].round(3).to_string(index=False)
    )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
