"""Strict Point-in-Time (PIT) 35-feature engine & R1-R6 regulatory rule layer."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from st_risk.config import R4_SETTLE_WAIT_DAYS, get_mv_threshold_wan, get_rev_threshold

logger = logging.getLogger(__name__)

STMT_PRIORITY = {"408001000": 0, "408004000": 1, "408005000": 2}


def _prep_statements(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare financial statement table with eff_ann_dt = max(ANN_DT, ACTUAL_ANN_DT) and statement priority."""
    out = df.copy()
    out["ANN_DT"] = pd.to_datetime(out["ANN_DT"], errors="coerce")
    if "ACTUAL_ANN_DT" in out.columns:
        out["ACTUAL_ANN_DT"] = pd.to_datetime(out["ACTUAL_ANN_DT"], errors="coerce")
        out["eff_ann_dt"] = out[["ANN_DT", "ACTUAL_ANN_DT"]].max(axis=1)
    else:
        out["eff_ann_dt"] = out["ANN_DT"]
    out["REPORT_PERIOD"] = pd.to_datetime(out["REPORT_PERIOD"], errors="coerce")
    if "STATEMENT_TYPE" in out.columns:
        out["stmt_prio"] = out["STATEMENT_TYPE"].map(STMT_PRIORITY).fillna(9).astype("int8")
    else:
        out["stmt_prio"] = np.int8(0)
    out = out[out["eff_ann_dt"].notna() & out["REPORT_PERIOD"].notna()].copy()
    return out.sort_values(
        ["S_INFO_WINDCODE", "REPORT_PERIOD", "eff_ann_dt", "stmt_prio"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)


def _pit_latest_periods(stmt_sorted: pd.DataFrame, asof_ts: pd.Timestamp) -> pd.DataFrame:
    """Return latest PIT-visible version of every (code, REPORT_PERIOD) as of asof_ts."""
    sub = stmt_sorted[stmt_sorted["eff_ann_dt"] <= asof_ts]
    return sub.drop_duplicates(subset=["S_INFO_WINDCODE", "REPORT_PERIOD"], keep="first")


def _compute_ttm_from_ytd(pit_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute PIT TTM and latest-annual values per stock from YTD cumulative statements."""
    if pit_df.empty:
        return pd.DataFrame(columns=["S_INFO_WINDCODE"])
    sorted_p = pit_df.sort_values(["S_INFO_WINDCODE", "REPORT_PERIOD"])
    latest = sorted_p.groupby("S_INFO_WINDCODE", as_index=False).last()
    latest["latest_month"] = latest["REPORT_PERIOD"].dt.month
    latest["prior_yr_end"] = pd.to_datetime((latest["REPORT_PERIOD"].dt.year - 1).astype(str) + "-12-31")
    latest["prior_same_q"] = latest["REPORT_PERIOD"] - pd.DateOffset(years=1)

    lookup = sorted_p.set_index(["S_INFO_WINDCODE", "REPORT_PERIOD"])[cols]
    ann = sorted_p[sorted_p["REPORT_PERIOD"].dt.month == 12].copy()
    ann["ann_rank"] = ann.groupby("S_INFO_WINDCODE")["REPORT_PERIOD"].rank(ascending=False, method="first")
    ann_y0 = ann[ann["ann_rank"] == 1].set_index("S_INFO_WINDCODE")

    idx_yr = pd.MultiIndex.from_arrays([latest["S_INFO_WINDCODE"], latest["prior_yr_end"]])
    idx_sq = pd.MultiIndex.from_arrays([latest["S_INFO_WINDCODE"], latest["prior_same_q"]])
    val_yr = lookup.reindex(idx_yr).reset_index(drop=True)
    val_sq = lookup.reindex(idx_sq).reset_index(drop=True)

    res = pd.DataFrame({"S_INFO_WINDCODE": latest["S_INFO_WINDCODE"].values})
    is_q4 = (latest["latest_month"] == 12).to_numpy()
    for c in cols:
        cur_v = latest[c].to_numpy(dtype="float64")
        yr_v = val_yr[c].to_numpy(dtype="float64")
        sq_v = val_sq[c].to_numpy(dtype="float64")
        res[f"{c}_ttm"] = np.where(is_q4, cur_v, cur_v + yr_v - sq_v)
        res[f"{c}_y0"] = latest["S_INFO_WINDCODE"].map(ann_y0[c]).to_numpy(dtype="float64")
    return res


def _precompute_daily_price_features(
    eod_prices: pd.DataFrame,
    target_dates: list[pd.Timestamp],
    lookback_days: int | None = None,
) -> pd.DataFrame:
    """Compute strictly backward-looking close_px and 120d adjusted return at target_dates."""
    px = eod_prices[["S_INFO_WINDCODE", "TRADE_DT", "S_DQ_CLOSE", "S_DQ_ADJCLOSE"]].copy()
    px["TRADE_DT"] = pd.to_datetime(px["TRADE_DT"])
    if lookback_days is not None and len(target_dates) > 0:
        min_t = pd.Timestamp(min(target_dates)) - pd.Timedelta(days=lookback_days)
        max_t = pd.Timestamp(max(target_dates))
        px = px[(px["TRADE_DT"] >= min_t) & (px["TRADE_DT"] <= max_t)].copy()

    px = px.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last")
    px = px.sort_values(["S_INFO_WINDCODE", "TRADE_DT"]).reset_index(drop=True)
    px["ret_120d"] = px.groupby("S_INFO_WINDCODE", sort=False)["S_DQ_ADJCLOSE"].pct_change(120)
    px["close_px"] = px["S_DQ_CLOSE"].astype("float64")

    target_set = set(pd.to_datetime(target_dates))
    return (
        px[px["TRADE_DT"].isin(target_set)][["S_INFO_WINDCODE", "TRADE_DT", "close_px", "ret_120d"]]
        .rename(columns={"TRADE_DT": "asof_date"})
        .reset_index(drop=True)
    )


def compute_active_lian_codes(
    ill_vis: pd.DataFrame,
    asof_ts: pd.Timestamp,
    lookback_days: int = 730,
    settle_wait_days: int = R4_SETTLE_WAIT_DAYS,
) -> set[str]:
    """Return stock codes with an active CSRC investigation as of asof_ts."""
    asof_ts = pd.Timestamp(asof_ts)
    vis = ill_vis[ill_vis["ANN_DT"] <= asof_ts]
    if vis.empty:
        return set()
    lian_win = vis[(vis["is_lian"] == 1) & (vis["ANN_DT"] > asof_ts - pd.Timedelta(days=lookback_days))]
    if lian_win.empty:
        return set()
    last_lian = lian_win.groupby("S_INFO_WINDCODE")["ANN_DT"].max()
    last_settle = vis[vis["is_csrc_settle"] == 1].groupby("S_INFO_WINDCODE")["ANN_DT"].max()
    active: set[str] = set()
    for code, ldt in last_lian.items():
        sdt = last_settle.get(code, pd.NaT)
        if pd.notna(sdt) and (sdt > ldt) and ((asof_ts - sdt).days >= settle_wait_days):
            continue
        active.add(code)
    return active


def compute_days_to_apr30(asof_ts: pd.Timestamp) -> float:
    """Return calendar days from asof_ts to the next April 30 annual-report deadline (zero look-ahead)."""
    ts = pd.Timestamp(asof_ts)
    yr = ts.year if (ts.month, ts.day) <= (4, 30) else ts.year + 1
    return float((pd.Timestamp(yr, 4, 30) - ts).days)


def prepare_illegality_df(raw_ill: pd.DataFrame) -> pd.DataFrame:
    """Normalize ASHAREILLEGALITY and precompute enforcement/behavior indicators."""
    ill = raw_ill.copy()
    ill["ANN_DT"] = pd.to_datetime(ill["ANN_DT"], errors="coerce")
    ill = ill[ill["ANN_DT"].notna()].copy()
    for col in ("DISPOSAL_TYPE", "ILLEG_TYPE", "PROCESSOR", "METHOD", "BEHAVIOR", "SUBJECT_TYPE"):
        ill[col] = ill[col].fillna("").astype(str) if col in ill.columns else ""

    ill["is_lian"] = ill["DISPOSAL_TYPE"].str.contains("立案调查", na=False).astype("int8")
    ill["is_csrc"] = ill["PROCESSOR"].str.contains("证监会|证券监督管理委员会|证监局", na=False).astype("int8")
    ill["is_csrc_settle"] = (
        (ill["is_lian"] == 0)
        & (ill["is_csrc"] == 1)
        & (
            ill["DISPOSAL_TYPE"].str.contains("罚款|警告|市场禁入|没收", na=False)
            | ill["METHOD"].str.contains("行政处罚决定书|结案|不予行政处罚|撤销立案", na=False)
        )
    ).astype("int8")
    ill["is_severe"] = ill["DISPOSAL_TYPE"].str.contains("公开谴责|通报批评|罚款|市场禁入|立案调查|责令改正", na=False).astype("int8")
    ill["is_fraud"] = ill["ILLEG_TYPE"].str.contains("虚假|财务会计报告|重大遗漏", na=False).astype("int8")
    beh_all = ill["ILLEG_TYPE"] + " " + ill["BEHAVIOR"]
    ill["is_company_subj"] = (ill["SUBJECT_TYPE"] == "113002000").astype("int8")
    ill["is_audit_beh"] = beh_all.str.contains(
        "审计|会计师|保留意见|否定意见|无法表示|年报.*问询|财务会计报告",
        na=False,
    ).astype("int8")
    return ill


def prepare_feature_context(
    raw: dict[str, pd.DataFrame],
    target_dates: list[pd.Timestamp],
    lookback_px_days: int | None = None,
) -> dict[str, Any]:
    """Pre-normalize all raw tables once for fast single-date or multi-date PIT feature extraction."""
    inc = _prep_statements(raw["income"])
    inc["rev_use"] = inc["OPER_REV"].fillna(inc["TOT_OPER_REV"])
    if "RD_EXPENSE" not in inc.columns:
        inc["RD_EXPENSE"] = np.nan

    bal = _prep_statements(raw["balance"])
    bal["int_debt"] = (
        bal["ST_BORROW"].fillna(0.0)
        + bal["LT_BORROW"].fillna(0.0)
        + bal["NON_CUR_LIAB_DUE_WITHIN_1Y"].fillna(0.0)
        + bal["BONDS_PAYABLE"].fillna(0.0)
    )
    bal["short_debt"] = bal["ST_BORROW"].fillna(0.0) + bal["NON_CUR_LIAB_DUE_WITHIN_1Y"].fillna(0.0)
    cf = _prep_statements(raw["cashflow"])
    fi = _prep_statements(raw["fin_indicator"])

    px_feats = _precompute_daily_price_features(raw["eod_prices"], target_dates, lookback_days=lookback_px_days)

    deriv = raw["eod_deriv"].copy()
    deriv["TRADE_DT"] = pd.to_datetime(deriv["TRADE_DT"])
    deriv = deriv.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last").rename(columns={"TRADE_DT": "asof_date"})

    pn = raw["profit_notice"].copy()
    pn["S_PROFITNOTICE_DATE"] = pd.to_datetime(pn["S_PROFITNOTICE_DATE"], errors="coerce")
    pn = pn[pn["S_PROFITNOTICE_DATE"].notna()].sort_values(["S_INFO_WINDCODE", "S_PROFITNOTICE_DATE"])
    pn["pn_np_min"] = pn["S_PROFITNOTICE_NETPROFITMIN"] * 1e4
    pn["pn_ded_min"] = pn["S_PROFITNOTICE_NI_MIN_DED"] * 1e4

    # Optional rule-layer tables (absent -> rule flags degrade cleanly to 0)
    pe = None
    if "profit_express" in raw and not raw["profit_express"].empty:
        pe = _prep_statements(raw["profit_express"])
        pe["pe_min_3p"] = np.nanmin(
            np.vstack(
                [
                    pe["TOT_PROFIT"].fillna(np.inf).to_numpy(dtype=float),
                    pe["NET_PROFIT_EXCL_MIN_INT_INC"].fillna(np.inf).to_numpy(dtype=float),
                    pe["PERFORMEXP_NPDEDTOSHAREHOLDER"].fillna(np.inf).to_numpy(dtype=float),
                ]
            ),
            axis=0,
        )
        pe.loc[np.isinf(pe["pe_min_3p"]), "pe_min_3p"] = np.nan

    ip = raw["issuing_predict"].copy()
    ip["ANN_DT"] = pd.to_datetime(ip["ANN_DT"], errors="coerce")
    ip["REPORT_PERIOD"] = pd.to_datetime(ip["REPORT_PERIOD"], errors="coerce")
    ip["S_STM_ACTUAL_ISSUINGDATE"] = pd.to_datetime(ip["S_STM_ACTUAL_ISSUINGDATE"], errors="coerce")
    ip["pred_dt"] = pd.to_datetime(ip["S_STM_PREDICT_ISSUINGDATE"], errors="coerce")
    ip["corr_num"] = pd.to_numeric(ip["S_STM_CORRECT_NUM"], errors="coerce").fillna(0.0)
    ip["eff_ann_dt"] = ip["ANN_DT"].fillna(ip["S_STM_ACTUAL_ISSUINGDATE"])
    ip_ann = ip[ip["REPORT_PERIOD"].dt.month == 12].copy()

    ill = prepare_illegality_df(raw["illegality"])

    plg = raw["pledge"].copy()
    plg["S_ENDDATE"] = pd.to_datetime(plg["S_ENDDATE"], errors="coerce")
    plg = plg[plg["S_ENDDATE"].notna()].sort_values(["S_INFO_WINDCODE", "S_ENDDATE"])

    ih = raw["inside_holder"].copy()
    ih["ANN_DT"] = pd.to_datetime(ih["ANN_DT"], errors="coerce")
    ih["REPORT_PERIOD"] = pd.to_datetime(ih["REPORT_PERIOD"], errors="coerce")
    ih = ih[ih["ANN_DT"].notna()].sort_values(["S_INFO_WINDCODE", "ANN_DT", "REPORT_PERIOD"])

    div = None
    if "dividend" in raw and not raw["dividend"].empty:
        div = raw["dividend"].copy()
        div["ANN_DT"] = pd.to_datetime(div["ANN_DT"], errors="coerce")
        div["REPORT_PERIOD"] = pd.to_datetime(div["REPORT_PERIOD"], errors="coerce")
        div["cash_div_tot"] = div["TOT_CASH_DVD"].fillna(0.0) + div["OTHER_TOT_CASH_DVD"].fillna(0.0)
        div = div[div["ANN_DT"].notna() & div["REPORT_PERIOD"].notna()].copy()

    repo = None
    if "stock_repo" in raw and not raw["stock_repo"].empty:
        repo = raw["stock_repo"].copy()
        repo["ANN_DT"] = pd.to_datetime(repo["ANN_DT"], errors="coerce")
        repo = repo[repo["ANN_DT"].notna() & repo["AMT"].notna()].copy()

    cons = raw["consensus"].copy()
    cons["LAST_EST_DT"] = pd.to_datetime(cons["LAST_EST_DT"], errors="coerce")
    cons = cons[cons["LAST_EST_DT"].notna()].sort_values(["S_INFO_WINDCODE", "LAST_EST_DT"])

    st_hist = raw["ashare_st"].copy()
    st_hist = st_hist[st_hist["S_TYPE_ST"].isin(["S", "Y"])].copy()
    st_hist["ENTRY_DT"] = pd.to_datetime(st_hist["ENTRY_DT"], errors="coerce")
    st_hist["REMOVE_DT"] = pd.to_datetime(st_hist["REMOVE_DT"], errors="coerce")

    return {
        "inc": inc,
        "bal": bal,
        "cf": cf,
        "fi": fi,
        "px_feats": px_feats,
        "deriv": deriv,
        "pn": pn,
        "pe": pe,
        "ip_ann": ip_ann,
        "ill": ill,
        "plg": plg,
        "ih": ih,
        "div": div,
        "repo": repo,
        "cons": cons,
        "st_hist": st_hist,
    }


def build_single_date_features(
    asof_ts: pd.Timestamp,
    cs_base: pd.DataFrame,
    ctx: dict[str, Any],
) -> pd.DataFrame:
    """Compute all 35 converged PIT features and R1-R6 hard rule flags for a single cross-section."""
    asof_ts = pd.Timestamp(asof_ts)
    cs = cs_base.copy()
    code_set = set(cs["S_INFO_WINDCODE"].unique())

    inc_p = _pit_latest_periods(ctx["inc"][ctx["inc"]["S_INFO_WINDCODE"].isin(code_set)], asof_ts)
    bal_p = _pit_latest_periods(ctx["bal"][ctx["bal"]["S_INFO_WINDCODE"].isin(code_set)], asof_ts)
    cf_p = _pit_latest_periods(ctx["cf"][ctx["cf"]["S_INFO_WINDCODE"].isin(code_set)], asof_ts)
    fi_p = _pit_latest_periods(ctx["fi"][ctx["fi"]["S_INFO_WINDCODE"].isin(code_set)], asof_ts)

    inc_ttm = _compute_ttm_from_ytd(inc_p, ["rev_use", "TOT_PROFIT", "NET_PROFIT_EXCL_MIN_INT_INC", "RD_EXPENSE"])
    cf_ttm = _compute_ttm_from_ytd(cf_p, ["NET_CASH_FLOWS_OPER_ACT"])
    fi_ttm = _compute_ttm_from_ytd(fi_p, ["S_FA_DEDUCTEDPROFIT"])

    bal_latest = bal_p.sort_values(["S_INFO_WINDCODE", "REPORT_PERIOD"]).groupby("S_INFO_WINDCODE", as_index=False).last()
    bal_prev1y = bal_p[["S_INFO_WINDCODE", "REPORT_PERIOD", "TOT_SHRHLDR_EQY_EXCL_MIN_INT"]].copy()
    bal_prev1y["NEXT_PERIOD"] = bal_prev1y["REPORT_PERIOD"] + pd.DateOffset(years=1)
    bal_latest = bal_latest.merge(
        bal_prev1y.drop(columns=["REPORT_PERIOD"]).rename(
            columns={"NEXT_PERIOD": "REPORT_PERIOD", "TOT_SHRHLDR_EQY_EXCL_MIN_INT": "EQUITY_1y"}
        ),
        on=["S_INFO_WINDCODE", "REPORT_PERIOD"],
        how="left",
    )
    fi_latest = fi_p.sort_values(["S_INFO_WINDCODE", "REPORT_PERIOD"]).groupby("S_INFO_WINDCODE", as_index=False).last()

    # Annual history for consecutive losses & R6 R&D exemption
    ann_inc = inc_p[inc_p["REPORT_PERIOD"].dt.month == 12][
        ["S_INFO_WINDCODE", "REPORT_PERIOD", "rev_use", "TOT_PROFIT", "NET_PROFIT_EXCL_MIN_INT_INC", "RD_EXPENSE"]
    ].merge(
        fi_p[fi_p["REPORT_PERIOD"].dt.month == 12][["S_INFO_WINDCODE", "REPORT_PERIOD", "S_FA_DEDUCTEDPROFIT"]],
        on=["S_INFO_WINDCODE", "REPORT_PERIOD"],
        how="left",
    )
    ann_inc["min3_ann"] = np.nanmin(
        np.vstack(
            [
                ann_inc["TOT_PROFIT"].fillna(np.inf).to_numpy(float),
                ann_inc["NET_PROFIT_EXCL_MIN_INT_INC"].fillna(np.inf).to_numpy(float),
                ann_inc["S_FA_DEDUCTEDPROFIT"].fillna(np.inf).to_numpy(float),
            ]
        ),
        axis=0,
    )
    ann_inc.loc[np.isinf(ann_inc["min3_ann"]), "min3_ann"] = np.nan
    ann_inc = ann_inc.sort_values(["S_INFO_WINDCODE", "REPORT_PERIOD"], ascending=[True, False])

    consec_ded_map, avg_np_3y_map, rd_3y_exempt_map = {}, {}, {}
    for c, grp in ann_inc.groupby("S_INFO_WINDCODE", sort=False):
        m3 = grp["min3_ann"].to_numpy()
        np_arr = grp["NET_PROFIT_EXCL_MIN_INT_INC"].to_numpy()
        cd = 0
        for v in m3[:4]:
            if np.isfinite(v) and v < 0:
                cd += 1
            else:
                break
        consec_ded_map[c] = cd
        avg_np_3y_map[c] = float(np.nanmean(np_arr[:3])) if len(np_arr[:3]) > 0 else np.nan
        rd_3y = float(np.nansum(grp["RD_EXPENSE"].to_numpy()[:3]))
        rev_3y = float(np.nansum(grp["rev_use"].to_numpy()[:3]))
        rd_3y_exempt_map[c] = int((rd_3y >= 3.0e8) or (rev_3y > 0 and (rd_3y / rev_3y) >= 0.15))

    cs = cs.merge(inc_ttm, on="S_INFO_WINDCODE", how="left")
    cs = cs.merge(cf_ttm[["S_INFO_WINDCODE", "NET_CASH_FLOWS_OPER_ACT_ttm"]], on="S_INFO_WINDCODE", how="left")
    cs = cs.merge(
        fi_ttm[["S_INFO_WINDCODE", "S_FA_DEDUCTEDPROFIT_ttm", "S_FA_DEDUCTEDPROFIT_y0"]],
        on="S_INFO_WINDCODE",
        how="left",
    )
    cs = cs.merge(
        bal_latest[
            [
                "S_INFO_WINDCODE", "TOT_ASSETS", "TOT_LIAB", "TOT_SHRHLDR_EQY_EXCL_MIN_INT",
                "MONETARY_CAP", "ACCT_RCV", "OTH_RCV", "int_debt", "short_debt", "UNDISTRIBUTED_PROFIT", "EQUITY_1y",
            ]
        ],
        on="S_INFO_WINDCODE",
        how="left",
    )
    cs = cs.merge(
        fi_latest[["S_INFO_WINDCODE", "S_FA_DEBTTOASSETS", "S_FA_ROE", "S_FA_YOY_OR"]],
        on="S_INFO_WINDCODE",
        how="left",
    )
    cs = cs.copy()

    boards = cs["S_INFO_LISTBOARDNAME"].fillna("").tolist()
    rev_th_cur = np.array([get_rev_threshold(b, asof_ts, force_latest=False) for b in boards], dtype=float)
    rev_th_new = np.array([get_rev_threshold(b, asof_ts, force_latest=True) for b in boards], dtype=float)
    mv_th_cur = np.array([get_mv_threshold_wan(b, asof_ts, force_latest=False) for b in boards], dtype=float)

    rev_ttm = cs["rev_use_ttm"].to_numpy(dtype=float)
    tp_ttm = cs["TOT_PROFIT_ttm"].to_numpy(dtype=float)
    np_ttm = cs["NET_PROFIT_EXCL_MIN_INT_INC_ttm"].to_numpy(dtype=float)
    ded_ttm = cs["S_FA_DEDUCTEDPROFIT_ttm"].to_numpy(dtype=float)
    min_3p_ttm = np.nanmin(
        np.vstack([np.where(np.isnan(tp_ttm), np.inf, tp_ttm), np.where(np.isnan(np_ttm), np.inf, np_ttm), np.where(np.isnan(ded_ttm), np.inf, ded_ttm)]),
        axis=0,
    )
    min_3p_ttm[np.isinf(min_3p_ttm)] = np.nan

    tp_y0 = cs["TOT_PROFIT_y0"].to_numpy(dtype=float)
    np_y0 = cs["NET_PROFIT_EXCL_MIN_INT_INC_y0"].to_numpy(dtype=float)
    ded_y0 = cs["S_FA_DEDUCTEDPROFIT_y0"].to_numpy(dtype=float)
    min_3p_y0 = np.nanmin(
        np.vstack([np.where(np.isnan(tp_y0), np.inf, tp_y0), np.where(np.isnan(np_y0), np.inf, np_y0), np.where(np.isnan(ded_y0), np.inf, ded_y0)]),
        axis=0,
    )
    min_3p_y0[np.isinf(min_3p_y0)] = np.nan

    assets = np.maximum(cs["TOT_ASSETS"].to_numpy(dtype=float), 1e6)
    equity = cs["TOT_SHRHLDR_EQY_EXCL_MIN_INT"].to_numpy(dtype=float)
    ocf_ttm = cs["NET_CASH_FLOWS_OPER_ACT_ttm"].to_numpy(dtype=float)

    # 1. Financial redline & solvency
    cs["min_3profit_ttm_to_assets"] = np.clip(min_3p_ttm / assets, -2.0, 2.0)
    cs["min_3profit_y0_to_assets"] = np.clip(min_3p_y0 / assets, -2.0, 2.0)
    cs["rev_ttm_to_thresh_cur"] = np.log1p(np.maximum(rev_ttm, 0.0) / rev_th_cur)
    cs["rev_ttm_to_thresh_new"] = np.log1p(np.maximum(rev_ttm, 0.0) / rev_th_new)
    burn = np.where(min_3p_ttm < 0, equity / np.maximum(-min_3p_ttm, 1e4), 10.0)
    cs["equity_burn_runway"] = np.clip(burn, -2.0, 10.0)
    eq_1y = cs["EQUITY_1y"].to_numpy(dtype=float)
    cs["equity_yoy"] = np.clip((equity - eq_1y) / np.maximum(np.abs(eq_1y), 1e6), -2.0, 3.0)
    cs["net_assets_to_assets"] = np.clip(equity / assets, -2.0, 1.5)
    cs["roe_ttm"] = np.clip(cs["S_FA_ROE"].to_numpy(dtype=float) / 100.0, -3.0, 2.0)
    cs["debt_to_assets"] = np.clip(cs["S_FA_DEBTTOASSETS"].fillna(cs["TOT_LIAB"] / assets * 100.0) / 100.0, 0.0, 3.0)
    cs["consec_loss_years_ded"] = cs["S_INFO_WINDCODE"].map(consec_ded_map).fillna(0).astype("int8")

    # 2. Earnings quality & cash
    cs["rev_yoy"] = np.clip(cs["S_FA_YOY_OR"].to_numpy(dtype=float) / 100.0, -1.0, 5.0)
    cs["ocf_ttm_to_assets"] = np.clip(ocf_ttm / assets, -1.0, 1.0)
    cs["cash_to_short_debt"] = np.clip(cs["MONETARY_CAP"].fillna(0.0) / np.maximum(cs["short_debt"].fillna(0.0), 1e4), 0.0, 20.0)
    cs["undistributed_profit_to_assets"] = np.clip(cs["UNDISTRIBUTED_PROFIT"].fillna(0.0) / assets, -2.0, 1.0)
    cash_r = cs["MONETARY_CAP"].fillna(0.0).to_numpy(dtype=float) / assets
    debt_r = cs["int_debt"].fillna(0.0).to_numpy(dtype=float) / assets
    cs["cash_debt_both_high"] = np.minimum(cash_r, debt_r)
    cs["oth_rcv_to_assets"] = np.clip(cs["OTH_RCV"].fillna(0.0).to_numpy(dtype=float) / assets, 0.0, 1.0)
    cs["acct_rcv_to_rev"] = np.clip(cs["ACCT_RCV"].fillna(0.0).to_numpy(dtype=float) / np.maximum(np.abs(rev_ttm), 1e6), 0.0, 5.0)

    # 3. Profit notice & annual report timing
    pn = ctx["pn"]
    pn_w = pn[(pn["S_PROFITNOTICE_DATE"] <= asof_ts) & (pn["S_PROFITNOTICE_DATE"] > asof_ts - pd.Timedelta(days=180))]
    pn_lat = pn_w.groupby("S_INFO_WINDCODE", as_index=False).last()
    cs = cs.merge(
        pn_lat[["S_INFO_WINDCODE", "pn_np_min", "pn_ded_min"]].rename(
            columns={"pn_np_min": "_pn_np", "pn_ded_min": "_pn_ded"}
        ),
        on="S_INFO_WINDCODE",
        how="left",
    )
    cs["notice_min_np_to_equity"] = np.clip(cs["_pn_np"] / np.maximum(np.abs(equity), 1e6), -3.0, 3.0)
    cs["notice_hit_combo"] = (((cs["_pn_np"] < 0) | (cs["_pn_ded"] < 0)) & (rev_ttm < rev_th_cur)).fillna(False).astype("int8")

    ip_vis = ctx["ip_ann"][ctx["ip_ann"]["eff_ann_dt"] <= asof_ts].sort_values(["S_INFO_WINDCODE", "REPORT_PERIOD", "eff_ann_dt"])
    ip_lat = ip_vis.groupby("S_INFO_WINDCODE", as_index=False).last()
    pred_apr = np.where(
        ip_lat["pred_dt"].dt.month == 4,
        ip_lat["pred_dt"].dt.day,
        np.where(ip_lat["pred_dt"].dt.month > 4, 31, 0),
    )
    ip_lat["annual_pred_apr_day"] = np.where(ip_lat["pred_dt"].notna(), pred_apr, 0)
    cs = cs.merge(
        ip_lat[["S_INFO_WINDCODE", "annual_pred_apr_day", "corr_num"]].rename(
            columns={"corr_num": "annual_pred_postpone_cnt"}
        ),
        on="S_INFO_WINDCODE",
        how="left",
    )
    cs["annual_pred_apr_day"] = cs["annual_pred_apr_day"].fillna(0)
    cs["annual_pred_postpone_cnt"] = cs["annual_pred_postpone_cnt"].fillna(0)

    # 4. Regulatory illegality & CSRC investigation
    ill_vis = ctx["ill"][ctx["ill"]["ANN_DT"] <= asof_ts]
    ill_2y = ill_vis[ill_vis["ANN_DT"] > asof_ts - pd.Timedelta(days=730)]
    ill_3y_lian = ill_vis[(ill_vis["ANN_DT"] > asof_ts - pd.Timedelta(days=1095)) & (ill_vis["is_lian"] == 1)]

    comp_days_mp = ill_2y[ill_2y["is_company_subj"] == 1].groupby("S_INFO_WINDCODE")["ANN_DT"].nunique()
    audit_days_mp = ill_2y[ill_2y["is_audit_beh"] == 1].groupby("S_INFO_WINDCODE")["ANN_DT"].nunique()
    cs["illeg_company_days_2y"] = cs["S_INFO_WINDCODE"].map(comp_days_mp).fillna(0).astype("int16")
    cs["illeg_audit_beh_2y"] = cs["S_INFO_WINDCODE"].map(audit_days_mp).fillna(0).astype("int16")
    lian_last = ill_3y_lian.groupby("S_INFO_WINDCODE")["ANN_DT"].max()
    if lian_last.empty:
        cs["days_since_lian_diaocha"] = 1095.0
    else:
        cs["days_since_lian_diaocha"] = np.clip((asof_ts - cs["S_INFO_WINDCODE"].map(lian_last)).dt.days.fillna(1095.0), 0.0, 1095.0)
    cs["illeg_cnt_2y"] = cs["S_INFO_WINDCODE"].map(ill_2y.groupby("S_INFO_WINDCODE").size()).fillna(0).astype("int16")
    cs["illeg_fraud_2y"] = cs["S_INFO_WINDCODE"].map(ill_2y.groupby("S_INFO_WINDCODE")["is_fraud"].sum()).fillna(0).astype("int16")
    cs["severe_disposal_cnt_2y"] = cs["S_INFO_WINDCODE"].map(ill_2y.groupby("S_INFO_WINDCODE")["is_severe"].sum()).fillna(0).astype("int16")
    active_lian_codes = compute_active_lian_codes(ill_vis, asof_ts)

    # 5. Governance, market tail & ST history (keep NaN on pledge_ratio / analyst_cov_num for native LGBM handling)
    plg_vis = ctx["plg"][ctx["plg"]["S_ENDDATE"] <= asof_ts]
    plg_lat = plg_vis.groupby("S_INFO_WINDCODE")["S_PLEDGE_RATIO"].last()
    cs["pledge_ratio"] = cs["S_INFO_WINDCODE"].map(plg_lat).astype("float64")

    ih_vis = ctx["ih"][ctx["ih"]["ANN_DT"] <= asof_ts]
    ih_lat = ih_vis.groupby("S_INFO_WINDCODE")["top1_holder_pct"].last()
    cs["top1_holder_pct"] = cs["S_INFO_WINDCODE"].map(ih_lat).astype("float64")

    cons = ctx["cons"]
    cons_now = cons[(cons["LAST_EST_DT"] <= asof_ts) & (cons["LAST_EST_DT"] > asof_ts - pd.Timedelta(days=90))].groupby("S_INFO_WINDCODE")["NUM_EST_INST"].last()
    cs["analyst_cov_num"] = cs["S_INFO_WINDCODE"].map(cons_now).astype("float64")

    px_sub = ctx["px_feats"][ctx["px_feats"]["asof_date"] == asof_ts].drop(columns=["asof_date"]).drop_duplicates("S_INFO_WINDCODE")
    drv_sub = ctx["deriv"][ctx["deriv"]["asof_date"] == asof_ts][["S_INFO_WINDCODE", "S_VAL_MV"]].drop_duplicates("S_INFO_WINDCODE")
    n_before = len(cs)
    cs = cs.merge(px_sub, on="S_INFO_WINDCODE", how="left")
    cs = cs.merge(drv_sub, on="S_INFO_WINDCODE", how="left")
    assert len(cs) == n_before, f"Row count mismatch after market merge on {asof_ts}"
    cs = cs.copy()

    cs["dist_to_1yuan"] = np.clip(cs["close_px"].to_numpy(dtype=float) / 1.0 - 1.0, -0.5, 20.0)
    cs["dist_to_mv_thresh"] = np.clip(np.log(np.maximum(cs["S_VAL_MV"].to_numpy(dtype=float), 100.0) / mv_th_cur), -2.0, 8.0)
    med_r120 = cs["ret_120d"].median()
    cs["rel_ret_120d"] = cs["ret_120d"] - (med_r120 if pd.notna(med_r120) else 0.0)

    st_hist = ctx["st_hist"]
    st_rem = st_hist[st_hist["REMOVE_DT"].notna() & (st_hist["REMOVE_DT"] <= asof_ts)].groupby("S_INFO_WINDCODE")["REMOVE_DT"].max()
    if st_rem.empty:
        cs["ever_st_before"] = np.int8(0)
    else:
        cs["ever_st_before"] = cs["S_INFO_WINDCODE"].map(st_rem).notna().astype("int8")

    # Deterministic rule flags (R1-R6)
    hit_fin_combo_ttm = pd.Series((min_3p_ttm < 0) & (rev_ttm < rev_th_cur), index=cs.index).fillna(False)
    is_neg_equity = pd.Series(equity < 0, index=cs.index).fillna(False)

    if ctx["pe"] is not None:
        pe = ctx["pe"]
        pe_w = pe[(pe["eff_ann_dt"] <= asof_ts) & (pe["eff_ann_dt"] > asof_ts - pd.Timedelta(days=180))]
        pe_lat = pe_w.sort_values(["S_INFO_WINDCODE", "eff_ann_dt"]).groupby("S_INFO_WINDCODE", as_index=False).last()
        cs = cs.merge(
            pe_lat[["S_INFO_WINDCODE", "OPER_REV", "pe_min_3p", "TOT_SHRHLDR_EQY_EXCL_MIN_INT"]].rename(
                columns={"OPER_REV": "_pe_rev", "TOT_SHRHLDR_EQY_EXCL_MIN_INT": "_pe_eq"}
            ),
            on="S_INFO_WINDCODE",
            how="left",
        )
        express_neg_eq = (cs["_pe_eq"] < 0).fillna(False)
        express_hit_combo = ((cs["pe_min_3p"] < 0) & (cs["_pe_rev"] < rev_th_cur)).fillna(False)
    else:
        express_neg_eq = pd.Series(False, index=cs.index)
        express_hit_combo = pd.Series(False, index=cs.index)

    if ctx["div"] is not None:
        div = ctx["div"]
        div_vis = div[(div["ANN_DT"] <= asof_ts) & (div["REPORT_PERIOD"] >= asof_ts - pd.Timedelta(days=1150))]
        div_3y = div_vis.sort_values("ANN_DT").drop_duplicates(["S_INFO_WINDCODE", "REPORT_PERIOD"], keep="last").groupby("S_INFO_WINDCODE")["cash_div_tot"].sum()
        tot_ret_3y = cs["S_INFO_WINDCODE"].map(div_3y).fillna(0.0)
        if ctx["repo"] is not None:
            repo = ctx["repo"]
            repo_vis = repo[(repo["ANN_DT"] <= asof_ts) & (repo["ANN_DT"] > asof_ts - pd.Timedelta(days=1095))]
            repo_3y = repo_vis.groupby("S_INFO_WINDCODE")["AMT"].sum()
            tot_ret_3y = tot_ret_3y + cs["S_INFO_WINDCODE"].map(repo_3y).fillna(0.0)
        avg_np_3y = cs["S_INFO_WINDCODE"].map(avg_np_3y_map)
        rd_exempt = cs["S_INFO_WINDCODE"].map(rd_3y_exempt_map).fillna(0)
        div_amt_floor = np.where(cs["S_INFO_LISTBOARDNAME"].isin(["创业板", "科创板"]), 3e7, 5e7)
        r6 = (
            (cs["NET_PROFIT_EXCL_MIN_INT_INC_y0"] > 0)
            & (cs["UNDISTRIBUTED_PROFIT"] > 0)
            & (tot_ret_3y < 0.30 * np.maximum(avg_np_3y, 0.0))
            & (tot_ret_3y < div_amt_floor)
            & (rd_exempt == 0)
        ).fillna(False)
    else:
        r6 = pd.Series(False, index=cs.index)

    cs["R1_FIN_COMBO"] = (hit_fin_combo_ttm | (cs["notice_hit_combo"] == 1) | express_hit_combo).astype("int8")
    cs["R2_NEG_EQUITY"] = (is_neg_equity | express_neg_eq).astype("int8")
    cs["R3_CONSEC_3Y_LOSS"] = (cs["consec_loss_years_ded"] >= 3).astype("int8")
    cs["R4_LIAN_DIAOCHA"] = cs["S_INFO_WINDCODE"].isin(active_lian_codes).astype("int8")
    cs["R5_PRICE_MV_REDLINE"] = ((cs["dist_to_1yuan"] < 0.25) | (cs["dist_to_mv_thresh"] < 0.25)).fillna(False).astype("int8")
    cs["R6_DIVIDEND_RISK"] = r6.astype("int8")
    cs["rule_hit_count"] = (
        cs["R1_FIN_COMBO"] + cs["R2_NEG_EQUITY"] + cs["R3_CONSEC_3Y_LOSS"] + cs["R4_LIAN_DIAOCHA"] + cs["R5_PRICE_MV_REDLINE"]
    ).astype("int8")
    cs["days_to_apr30"] = compute_days_to_apr30(asof_ts)

    drop_cols = [c for c in cs.columns if c.startswith("_") or c in {
        "TOT_ASSETS", "TOT_LIAB", "TOT_SHRHLDR_EQY_EXCL_MIN_INT", "MONETARY_CAP", "ACCT_RCV", "OTH_RCV",
        "int_debt", "short_debt", "UNDISTRIBUTED_PROFIT", "EQUITY_1y", "S_FA_DEBTTOASSETS", "S_FA_ROE",
        "S_FA_YOY_OR", "OPER_REV", "pe_min_3p", "S_VAL_MV", "close_px", "ret_120d",
        "rev_use_ttm", "rev_use_y0", "TOT_PROFIT_ttm", "TOT_PROFIT_y0",
        "NET_PROFIT_EXCL_MIN_INT_INC_ttm", "NET_PROFIT_EXCL_MIN_INT_INC_y0",
        "RD_EXPENSE_ttm", "RD_EXPENSE_y0", "NET_CASH_FLOWS_OPER_ACT_ttm",
        "S_FA_DEDUCTEDPROFIT_ttm", "S_FA_DEDUCTEDPROFIT_y0",
    }]
    return cs.drop(columns=[c for c in drop_cols if c in cs.columns])


def build_feature_matrix(panel_labels: pd.DataFrame, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build strict PIT 35-feature matrix aligned to panel_labels (asof_date, S_INFO_WINDCODE)."""
    panel = panel_labels.copy()
    panel["asof_date"] = pd.to_datetime(panel["asof_date"])
    asof_dates = sorted(panel["asof_date"].unique())
    logger.info("Building PIT final features for %d cross-sections (%d rows)...", len(asof_dates), len(panel))

    ctx = prepare_feature_context(raw, asof_dates, lookback_px_days=None)
    cs_list = [
        build_single_date_features(asof_ts, panel[panel["asof_date"] == asof_ts], ctx)
        for asof_ts in asof_dates
    ]
    out = pd.concat(cs_list, ignore_index=True)
    return out.sort_values(["asof_date", "S_INFO_WINDCODE"]).reset_index(drop=True)
