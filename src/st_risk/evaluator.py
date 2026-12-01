"""Evaluation metrics, realistic vectorized T+1 VWAP backtesting, Barra CNE6 HAC attribution & bootstrap inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def recall_at_k_pct(y_true: np.ndarray, y_score: np.ndarray, pct: float) -> float:
    """Fraction of positive samples captured within top pct% highest-score predictions."""
    n = len(y_true)
    pos = int(np.sum(y_true))
    if n == 0 or pos == 0:
        return np.nan
    k = max(1, int(np.floor(n * pct)))
    order = np.argsort(-y_score, kind="mergesort")
    return float(np.sum(y_true[order[:k]]) / pos)


def evaluate_predictions(df: pd.DataFrame, score_col: str, target_col: str = "y_any") -> dict[str, float]:
    """Compute cross-sectional monthly average Recall@5%/10% and pooled AUC/PR-AUC/Brier."""
    y = df[target_col].to_numpy(dtype="int32")
    p = df[score_col].to_numpy(dtype="float64")
    valid = np.isfinite(p) & np.isfinite(y)
    y = y[valid]
    p = p[valid]
    if len(y) == 0 or y.sum() == 0:
        return {
            "n": int(len(y)),
            "pos": int(y.sum()),
            "base_rate_pct": 0.0,
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "recall_5pct_cs_mean": np.nan,
            "recall_5pct_pooled": np.nan,
            "recall_10pct_cs_mean": np.nan,
            "brier": np.nan,
        }

    m_rec5, m_rec10 = [], []
    for _, grp in df.groupby("asof_date"):
        yg = grp[target_col].to_numpy(dtype="int32")
        pg = grp[score_col].to_numpy(dtype="float64")
        if yg.sum() >= 3 and len(yg) >= 50:
            m_rec5.append(recall_at_k_pct(yg, pg, 0.05))
            m_rec10.append(recall_at_k_pct(yg, pg, 0.10))

    r5_pool = recall_at_k_pct(y, p, 0.05)
    r10_pool = recall_at_k_pct(y, p, 0.10)
    cs_r5 = float(np.mean(m_rec5)) if m_rec5 else r5_pool
    cs_r10 = float(np.mean(m_rec10)) if m_rec10 else r10_pool

    return {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "base_rate_pct": float(y.mean() * 100.0),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "recall_5pct_cs_mean": cs_r5,
        "recall_5pct_pooled": r5_pool,
        "recall_10pct_cs_mean": cs_r10,
        "brier": float(brier_score_loss(y, np.clip(p, 0.0, 1.0))),
    }


def decile_calibration_table(df: pd.DataFrame, score_col: str, target_col: str = "y_any") -> pd.DataFrame:
    """Compute cross-sectional decile calibration table (1=lowest risk, 10=highest risk)."""
    tmp = df[["asof_date", score_col, target_col]].copy()
    tmp["decile"] = tmp.groupby("asof_date")[score_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) + 1
    )
    return (
        tmp.groupby("decile", as_index=False)
        .agg(
            n=(target_col, "count"),
            pos=(target_col, "sum"),
            mean_pred_pct=(score_col, lambda s: float(s.mean() * 100.0)),
            actual_rate_pct=(target_col, lambda s: float(s.mean() * 100.0)),
        )
        .sort_values("decile")
    )


def track_recall_diagnostics(df: pd.DataFrame, score_col: str, target_col: str = "y_any") -> pd.DataFrame:
    """Break down Top-5% and Top-10% capture rate by ST mechanism, season, and board."""
    tmp = df.copy()
    tmp["pct_rank"] = tmp.groupby("asof_date")[score_col].rank(pct=True, ascending=True)
    tmp["in_top5"] = tmp["pct_rank"] >= 0.95
    tmp["in_top10"] = tmp["pct_rank"] >= 0.90

    pos_df = tmp[tmp[target_col] == 1].copy()
    if pos_df.empty:
        return pd.DataFrame()

    pos_df["ev_month"] = pd.to_datetime(pos_df["first_event_dt"]).dt.month
    pos_df["is_annual_season"] = pos_df["ev_month"].isin([4, 5])
    pos_df["is_fraud_tag"] = pos_df["first_event_tags"].fillna("").str.contains("财务造假|信披违规|事先告知书")
    pos_df["is_fin_combo_tag"] = pos_df["first_event_tags"].fillna("").str.contains("亏损\\+低营收|净资产为负|连亏")
    pos_df["is_ctrl_tag"] = pos_df["first_event_tags"].fillna("").str.contains("内控|资金占用|审计非标")

    slices = [
        ("全部阳性样本", pos_df),
        ("机制1: 财务/红线类 (y_fin_audit)", pos_df[pos_df["y_fin_audit"] == 1]),
        ("机制2: 造假/合规类 (y_compliance)", pos_df[pos_df["y_compliance"] == 1]),
        ("细分类: 亏损+低营收/净资产负/连亏", pos_df[pos_df["is_fin_combo_tag"]]),
        ("细分类: 财务造假/事先告知书", pos_df[pos_df["is_fraud_tag"]]),
        ("细分类: 内控非标/资金占用/审计非标", pos_df[pos_df["is_ctrl_tag"]]),
        ("季节: 年报季 (4–5月戴帽)", pos_df[pos_df["is_annual_season"]]),
        ("季节: 非年报季 (6–3月戴帽)", pos_df[~pos_df["is_annual_season"]]),
        ("板块: 主板", pos_df[pos_df["S_INFO_LISTBOARDNAME"] == "主板"]),
        ("板块: 创业板", pos_df[pos_df["S_INFO_LISTBOARDNAME"] == "创业板"]),
        ("板块: 科创板/北证", pos_df[pos_df["S_INFO_LISTBOARDNAME"].isin(["科创板", "北证"])]),
    ]
    rows = []
    for name, sub in slices:
        if len(sub) == 0:
            continue
        rows.append(
            {
                "slice_name": name,
                "pos_samples": int(len(sub)),
                "uniq_stocks": int(sub["S_INFO_WINDCODE"].nunique()),
                "recall_top5_pct": float(sub["in_top5"].mean() * 100.0),
                "recall_top10_pct": float(sub["in_top10"].mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


@dataclass
class PreparedMarketData:
    """Precomputed daily execution matrices for fast batch simulation."""

    dates: np.ndarray
    codes: np.ndarray
    code_to_idx: dict[str, int]
    adj_close: np.ndarray
    adj_vwap: np.ndarray
    can_buy: np.ndarray
    can_sell: np.ndarray
    last_valid_t: np.ndarray
    hold_mult: np.ndarray
    exit_mult: np.ndarray
    buy_intra_mult: np.ndarray
    exec_t_indices: np.ndarray
    signal_dates: list[pd.Timestamp]


def prepare_market_data(
    daily_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    start_date: str | None = None,
) -> PreparedMarketData:
    """Slice daily cache to pool universe and build T+1 VWAP execution matrices."""
    pool_codes = set(pool_df["S_INFO_WINDCODE"].unique())
    d_sub = daily_df[daily_df["code"].isin(pool_codes)].copy()
    d_sub["date"] = pd.to_datetime(d_sub["date"])
    if start_date is not None:
        d_sub = d_sub[d_sub["date"] >= pd.Timestamp(start_date)].copy()

    dates = np.sort(d_sub["date"].unique())
    codes = np.sort(d_sub["code"].unique())
    n_t, n_s = len(dates), len(codes)
    code_to_idx = {str(c): i for i, c in enumerate(codes)}

    def _piv(col: str) -> np.ndarray:
        return d_sub.pivot(index="date", columns="code", values=col).reindex(index=dates, columns=codes).to_numpy(dtype="float64")

    adj_close = _piv("adj_close")
    adj_vwap = _piv("adj_vwap")
    open_px = _piv("open")
    close_px = _piv("close")
    vwap_px = _piv("vwap")
    lim_up = _piv("limit_up")
    lim_dn = _piv("limit_down")
    ts_piv = d_sub.pivot(index="date", columns="code", values="trade_status").reindex(index=dates, columns=codes)
    is_susp = (ts_piv == "停牌").fillna(True).to_numpy(dtype=bool)

    valid_px = np.isfinite(adj_vwap) & (adj_vwap > 0) & np.isfinite(adj_close) & (adj_close > 0)
    can_buy = (~is_susp) & valid_px & (
        ~(np.isfinite(lim_up) & (lim_up > 0) & ((open_px >= lim_up * 0.999) | (vwap_px >= lim_up * 0.999)))
    )
    can_sell = (~is_susp) & valid_px & (
        ~(np.isfinite(lim_dn) & (lim_dn > 0) & ((close_px <= lim_dn * 1.001) | (vwap_px <= lim_dn * 1.001)))
    )

    last_valid_t = np.full(n_s, -1, dtype=int)
    for si in range(n_s):
        vt = np.where(valid_px[:, si])[0]
        if len(vt) > 0:
            last_valid_t[si] = int(vt[-1])

    hold_mult = np.ones((n_t, n_s), dtype="float64")
    exit_mult = np.ones((n_t, n_s), dtype="float64")
    if n_t > 1:
        prev_c = adj_close[:-1]
        cur_c = adj_close[1:]
        cur_v = adj_vwap[1:]
        ok_prev = np.isfinite(prev_c) & (prev_c > 0)
        ok_hold = ok_prev & np.isfinite(cur_c)
        r_hold = np.where(ok_hold, np.clip(cur_c / np.where(ok_prev, prev_c, 1.0) - 1.0, -0.5, 0.5), 0.0)
        hold_mult[1:] = np.where(ok_hold, 1.0 + r_hold, 1.0)

        ok_exit = ok_prev & np.isfinite(cur_v)
        r_exit = np.where(ok_exit, np.clip(cur_v / np.where(ok_prev, prev_c, 1.0) - 1.0, -0.5, 0.5), 0.0)
        exit_mult[1:] = np.where(ok_exit, 1.0 + r_exit, 1.0)

    ok_intra = np.isfinite(adj_vwap) & (adj_vwap > 0) & np.isfinite(adj_close)
    r_intra = np.where(ok_intra, np.clip(adj_close / np.where(ok_intra, adj_vwap, 1.0) - 1.0, -0.3, 0.3), 0.0)
    buy_intra_mult = np.where(ok_intra, 1.0 + r_intra, 1.0)

    sig_dates_all = sorted(pd.to_datetime(pool_df["asof_date"]).unique())
    exec_t_list: list[int] = []
    sig_dates_kept: list[pd.Timestamp] = []
    for idx_d, sd in enumerate(sig_dates_all):
        sd_ts = pd.Timestamp(sd)
        t_exec = int(np.searchsorted(dates, np.datetime64(sd_ts), side="right"))
        if t_exec >= n_t:
            continue
        if idx_d + 1 < len(sig_dates_all) and pd.Timestamp(sig_dates_all[idx_d + 1]) < pd.Timestamp(dates[0]):
            continue
        exec_t_list.append(t_exec)
        sig_dates_kept.append(sd_ts)

    return PreparedMarketData(
        dates=dates,
        codes=codes,
        code_to_idx=code_to_idx,
        adj_close=adj_close,
        adj_vwap=adj_vwap,
        can_buy=can_buy,
        can_sell=can_sell,
        last_valid_t=last_valid_t,
        hold_mult=hold_mult,
        exit_mult=exit_mult,
        buy_intra_mult=buy_intra_mult,
        exec_t_indices=np.array(exec_t_list, dtype=int),
        signal_dates=sig_dates_kept,
    )


def simulate_batch_realistic(
    mkt: PreparedMarketData,
    target_masks: np.ndarray,
    cost_buy: float = 0.001,
    cost_sell: float = 0.002,
    st_1m_masks: np.ndarray | None = None,
    st_12m_masks: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Vectorized realistic T+1 VWAP A-share backtest engine across B portfolios."""
    target_masks = np.asarray(target_masks, dtype=bool)
    n_b, n_r, n_s = target_masks.shape
    n_t = len(mkt.dates)
    assert n_r == len(mkt.exec_t_indices)
    assert n_s == len(mkt.codes)

    exec_lookup = {int(t_ex): r_idx for r_idx, t_ex in enumerate(mkt.exec_t_indices)}
    holdings = np.zeros((n_b, n_s), dtype="float64")
    cash = np.ones(n_b, dtype="float64")
    pending_sell = np.zeros((n_b, n_s), dtype=bool)
    navs = np.empty((n_b, n_t), dtype="float64")

    tot_turn = np.zeros(n_b, dtype="float64")
    total_buys = np.zeros(n_b, dtype=int)
    buy_fail_lu = np.zeros(n_b, dtype=int)
    sell_defer_days = np.zeros(n_b, dtype=int)
    delist_wo = np.zeros(n_b, dtype=int)
    hit_1m_st = np.zeros(n_b, dtype=int)
    hit_12m_st = np.zeros(n_b, dtype=int)
    target_size_sum = np.zeros(n_b, dtype="float64")

    for t in range(n_t):
        r_idx = exec_lookup.get(t, -1)
        is_exec = r_idx >= 0
        if is_exec:
            tgt = target_masks[:, r_idx, :]
            target_cnt = tgt.sum(axis=1)
            target_size_sum += target_cnt
            pending_sell |= (holdings > 0.0) & (~tgt)

        active_ps = pending_sell & (holdings > 0.0)
        if np.any(active_ps):
            delist_mask = active_ps & (t > mkt.last_valid_t)[None, :]
            if np.any(delist_mask):
                delist_wo += delist_mask.sum(axis=1)
                cash += np.where(delist_mask, holdings * (1.0 - cost_sell), 0.0).sum(axis=1)
                holdings[delist_mask] = 0.0
                pending_sell[delist_mask] = False

            sell_now = active_ps & (~delist_mask) & mkt.can_sell[t][None, :]
            if np.any(sell_now):
                val = np.where(sell_now, holdings * mkt.exit_mult[t][None, :], 0.0)
                tot_turn += val.sum(axis=1)
                cash += val.sum(axis=1) * (1.0 - cost_sell)
                holdings[sell_now] = 0.0
                pending_sell[sell_now] = False

            deferred = active_ps & (~delist_mask) & (~mkt.can_sell[t][None, :])
            if np.any(deferred):
                sell_defer_days += deferred.sum(axis=1)

        if t > 0:
            holdings *= mkt.hold_mult[t][None, :]

        if is_exec:
            has_tgt = target_cnt > 0
            new_slot = tgt & (holdings == 0.0) & has_tgt[:, None]
            buyable = new_slot & mkt.can_buy[t][None, :]
            unbuyable = new_slot & (~mkt.can_buy[t][None, :])

            port_val = cash + holdings.sum(axis=1)
            slot_budget = np.where(has_tgt, port_val / np.maximum(target_cnt, 1), 0.0)
            has_cash = cash > 1e-6

            rank = np.cumsum(buyable, axis=1)
            prev_spent = np.maximum(rank - 1, 0) * slot_budget[:, None]
            rem_cash = np.maximum(cash[:, None] - prev_spent, 0.0)
            alloc = np.where(buyable & has_cash[:, None], np.minimum(rem_cash, slot_budget[:, None]), 0.0)
            actual_buy = alloc > 1e-8
            alloc = np.where(actual_buy, alloc, 0.0)

            cash -= alloc.sum(axis=1)
            holdings += alloc * (1.0 - cost_buy) * mkt.buy_intra_mult[t][None, :]
            tot_turn += alloc.sum(axis=1)
            total_buys += actual_buy.sum(axis=1)

            still_has_cash = (cash > 1e-8)[:, None]
            buy_fail_lu += (unbuyable & has_cash[:, None] & (slot_budget[:, None] > 1e-8) & still_has_cash).sum(axis=1)

            if st_1m_masks is not None:
                hit_1m_st += (actual_buy & st_1m_masks[r_idx][None, :]).sum(axis=1)
            if st_12m_masks is not None:
                hit_12m_st += (actual_buy & st_12m_masks[r_idx][None, :]).sum(axis=1)

        navs[:, t] = cash + holdings.sum(axis=1)

    d_rets = navs[:, 1:] / navs[:, :-1] - 1.0
    yrs = max(d_rets.shape[1] / 252.0, 0.1)
    cum_ret = (navs[:, -1] - 1.0) * 100.0
    ann_ret = (np.power(navs[:, -1], 1.0 / yrs) - 1.0) * 100.0
    ann_vol = np.std(d_rets, axis=1, ddof=1) * np.sqrt(252.0) * 100.0 if d_rets.shape[1] > 1 else np.zeros(n_b)
    sharpe = np.where(ann_vol > 0, (ann_ret - 2.0) / ann_vol, 0.0)
    running_max = np.maximum.accumulate(navs, axis=1)
    max_dd = np.min(navs / running_max - 1.0, axis=1) * 100.0
    ann_turn = (tot_turn / yrs) * 100.0
    avg_hold = target_size_sum / max(n_r, 1)

    summary = pd.DataFrame(
        {
            "avg_holdings": avg_hold,
            "cum_ret_pct": cum_ret,
            "ann_ret_pct": ann_ret,
            "ann_vol_pct": ann_vol,
            "sharpe": sharpe,
            "max_dd_pct": max_dd,
            "ann_turnover_pct": ann_turn,
            "total_buys": total_buys,
            "hit_1m_st_trades": hit_1m_st,
            "hit_12m_st_trades": hit_12m_st,
            "buy_fail_limit_up": buy_fail_lu,
            "sell_defer_days": sell_defer_days,
            "delist_writeoffs": delist_wo,
        }
    )
    return navs, summary


def barra_hac_attribution(
    excess_ret: pd.Series,
    barra_piv: pd.DataFrame,
    maxlags: int = 5,
) -> dict[str, Any]:
    """Regress daily excess return against Barra CNE6 factor returns (Style-only & Full) with Newey-West HAC."""
    e = excess_ret.dropna().copy()
    e.index = pd.to_datetime(e.index)
    bp = barra_piv.copy()
    bp.index = pd.to_datetime(bp.index)
    if "未知" in bp.columns:
        bp = bp.drop(columns=["未知"])

    common = e.index.intersection(bp.index)
    if len(common) < 30:
        raise ValueError(f"Insufficient aligned days for Barra attribution: {len(common)}")
    y = e.loc[common].astype("float64")
    X_all = bp.loc[common].astype("float64")
    valid_cols = [c for c in X_all.columns if X_all[c].notna().all()]
    X_all = X_all[valid_cols]

    style_cols = sorted(c for c in valid_cols if c.isascii() and c != "Country")
    ind_cols = sorted(c for c in valid_cols if not c.isascii())
    style_design_cols = (["Country"] if "Country" in valid_cols else []) + style_cols
    full_design_cols = style_design_cols + ind_cols

    def _fit_one(cols: list[str]) -> dict[str, Any]:
        X = sm.add_constant(X_all[cols], has_constant="add")
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
        alpha_d = float(res.params["const"])
        resid_std = float(np.std(res.resid, ddof=1))
        resid_ir = (alpha_d * 252.0) / (resid_std * np.sqrt(252.0)) if resid_std > 0 else 0.0
        factors = []
        for c in cols:
            beta = float(res.params[c])
            fmean = float(X_all[c].mean())
            factors.append(
                {
                    "name": c,
                    "beta": round(beta, 4),
                    "nw_t": round(float(res.tvalues[c]), 3),
                    "pval": round(float(res.pvalues[c]), 4),
                    "contrib_ann_pct": round(beta * fmean * 252.0 * 100.0, 4),
                }
            )
        factors.sort(key=lambda r: abs(r["contrib_ann_pct"]), reverse=True)
        return {
            "n_factors": len(cols),
            "alpha_ann_pct": round(alpha_d * 252.0 * 100.0, 4),
            "alpha_nw_t": round(float(res.tvalues["const"]), 3),
            "alpha_pval": round(float(res.pvalues["const"]), 4),
            "r2": round(float(res.rsquared), 4),
            "adj_r2": round(float(res.rsquared_adj), 4),
            "resid_ir": round(float(resid_ir), 4),
            "factors": factors,
        }

    raw_mean_d = float(y.mean())
    raw_std_d = float(y.std(ddof=1))
    raw_ir = (raw_mean_d * 252.0) / (raw_std_d * np.sqrt(252.0)) if raw_std_d > 0 else 0.0

    return {
        "n_days": int(len(common)),
        "start_date": common.min().strftime("%Y-%m-%d"),
        "end_date": common.max().strftime("%Y-%m-%d"),
        "raw_excess_ann_pct": round(raw_mean_d * 252.0 * 100.0, 4),
        "raw_ir": round(float(raw_ir), 4),
        "style_model": _fit_one(style_design_cols),
        "full_model": _fit_one(full_design_cols),
    }


def weighted_recall_at_k_from_sorted(y_sorted: np.ndarray, w_sorted: np.ndarray, pct: float) -> float:
    """Compute exact weighted Recall@K% on arrays already sorted descending by score."""
    tot_w = float(w_sorted.sum())
    tot_pos = float((w_sorted * y_sorted).sum())
    if tot_w <= 0 or tot_pos <= 0:
        return float("nan")
    k = max(1, int(np.floor(tot_w * pct)))
    cw = np.cumsum(w_sorted)
    prev_cw = cw - w_sorted
    take = np.clip(k - prev_cw, 0, w_sorted)
    return float((take * y_sorted).sum() / tot_pos)


def _weighted_roc_pr_from_grouped(
    y_pos_sum_by_grp: np.ndarray,
    w_sum_by_grp: np.ndarray,
    tot_pos: float,
    tot_neg: float,
) -> tuple[float, float]:
    """Compute exact weighted ROC-AUC and PR-AUC from score-descending grouped weights."""
    if tot_pos <= 0 or tot_neg <= 0:
        return float("nan"), float("nan")
    tp = np.cumsum(y_pos_sum_by_grp)
    fp = np.cumsum(w_sum_by_grp - y_pos_sum_by_grp)
    tpr = tp / tot_pos
    fpr = fp / tot_neg
    tpr_prev = np.concatenate(([0.0], tpr[:-1]))
    fpr_prev = np.concatenate(([0.0], fpr[:-1]))
    roc_auc = float(np.sum((fpr - fpr_prev) * (tpr + tpr_prev) * 0.5))

    tot_sel = tp + fp
    precision = np.divide(tp, tot_sel, out=np.ones_like(tp, dtype="float64"), where=tot_sel > 0)
    pr_auc = float(np.sum(precision * (tpr - tpr_prev)))
    return roc_auc, pr_auc


def stock_cluster_bootstrap_metrics(
    df_eval: pd.DataFrame,
    score_cols: list[str],
    target_col: str = "y_any",
    n_boot: int = 1000,
    seed: int = 42,
    pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Multinomial stock-cluster bootstrap for cross-sectional Recall@5%/10%, PR-AUC, and ROC-AUC."""
    df = df_eval[["asof_date", "S_INFO_WINDCODE", target_col] + score_cols].copy()
    df["asof_date"] = pd.to_datetime(df["asof_date"])
    codes, stock_idx = np.unique(df["S_INFO_WINDCODE"].astype(str).to_numpy(), return_inverse=True)
    n_stocks = len(codes)
    y_all = df[target_col].to_numpy(dtype="int32")

    month_groups: list[tuple[pd.Timestamp, np.ndarray]] = []
    for dt, idx in df.groupby("asof_date").indices.items():
        if y_all[idx].sum() >= 3 and len(idx) >= 50:
            month_groups.append((pd.Timestamp(dt), np.asarray(idx, dtype=int)))

    pre_data: dict[str, dict[str, Any]] = {}
    for sc in score_cols:
        s_vals = df[sc].to_numpy(dtype="float64")
        order_pool = np.argsort(-s_vals, kind="mergesort")
        s_ord = s_vals[order_pool]
        y_ord = y_all[order_pool]
        st_ord = stock_idx[order_pool]
        grp_starts = np.flatnonzero(np.r_[True, s_ord[1:] != s_ord[:-1]])

        m_pre = []
        for _, m_idx in month_groups:
            m_ord = m_idx[np.argsort(-s_vals[m_idx], kind="mergesort")]
            m_pre.append((y_all[m_ord], stock_idx[m_ord]))

        pre_data[sc] = {"y_ord": y_ord, "st_ord": st_ord, "grp_starts": grp_starts, "months": m_pre}

    def _eval_with_weights(w_stock: np.ndarray) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for sc in score_cols:
            pd_sc = pre_data[sc]
            w_ord = w_stock[pd_sc["st_ord"]].astype("float64")
            tot_w = float(w_ord.sum())
            tot_pos = float((w_ord * pd_sc["y_ord"]).sum())
            tot_neg = tot_w - tot_pos
            if len(pd_sc["grp_starts"]) == len(w_ord):
                y_grp = w_ord * pd_sc["y_ord"]
                w_grp = w_ord
            else:
                y_grp = np.add.reduceat(w_ord * pd_sc["y_ord"], pd_sc["grp_starts"])
                w_grp = np.add.reduceat(w_ord, pd_sc["grp_starts"])
            roc_auc, pr_auc = _weighted_roc_pr_from_grouped(y_grp, w_grp, tot_pos, tot_neg)

            r5_list, r10_list = [], []
            for ym, stm in pd_sc["months"]:
                wm = w_stock[stm]
                if (wm * ym).sum() >= 3 and wm.sum() >= 50:
                    r5_list.append(weighted_recall_at_k_from_sorted(ym, wm, 0.05))
                    r10_list.append(weighted_recall_at_k_from_sorted(ym, wm, 0.10))
            out[sc] = {
                "recall_5pct": float(np.mean(r5_list)) if r5_list else float("nan"),
                "recall_10pct": float(np.mean(r10_list)) if r10_list else float("nan"),
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
            }
        return out

    point = _eval_with_weights(np.ones(n_stocks, dtype=int))
    rng = np.random.default_rng(seed)
    pvals = np.full(n_stocks, 1.0 / n_stocks)
    metrics_keys = ["recall_5pct", "recall_10pct", "pr_auc", "roc_auc"]
    boot_vals: dict[str, dict[str, np.ndarray]] = {
        sc: {mk: np.empty(n_boot, dtype="float64") for mk in metrics_keys} for sc in score_cols
    }
    for b in range(n_boot):
        res_b = _eval_with_weights(rng.multinomial(n_stocks, pvals))
        for sc in score_cols:
            for mk in metrics_keys:
                boot_vals[sc][mk][b] = res_b[sc][mk]

    models_out: dict[str, Any] = {}
    for sc in score_cols:
        models_out[sc] = {}
        for mk in metrics_keys:
            v = boot_vals[sc][mk]
            v = v[np.isfinite(v)]
            models_out[sc][mk] = {
                "point": round(float(point[sc][mk]), 5),
                "ci_low": round(float(np.quantile(v, 0.025)), 5),
                "ci_high": round(float(np.quantile(v, 0.975)), 5),
                "se": round(float(np.std(v, ddof=1)), 5),
            }

    diffs_out: dict[str, Any] = {}
    for a, b in pairs or []:
        if a not in boot_vals or b not in boot_vals:
            continue
        pkey = f"{a}__minus__{b}"
        diffs_out[pkey] = {}
        for mk in metrics_keys:
            diff_arr = boot_vals[a][mk] - boot_vals[b][mk]
            v = diff_arr[np.isfinite(diff_arr)]
            pt_diff = float(point[a][mk] - point[b][mk])
            p_two = float(2.0 * min(np.mean(v <= 0.0), np.mean(v >= 0.0)))
            diffs_out[pkey][mk] = {
                "point": round(pt_diff, 5),
                "ci_low": round(float(np.quantile(v, 0.025)), 5),
                "ci_high": round(float(np.quantile(v, 0.975)), 5),
                "p_val": round(min(1.0, p_two), 4),
            }

    return {
        "n_rows": int(len(df)),
        "n_stocks": int(n_stocks),
        "n_pos": int(y_all.sum()),
        "n_boot": int(n_boot),
        "models": models_out,
        "paired_diffs": diffs_out,
    }


def circular_block_bootstrap_excess(
    excess_ret_a: pd.Series,
    excess_ret_b: pd.Series | None = None,
    barra_style_df: pd.DataFrame | None = None,
    block_len: int = 21,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Circular block bootstrap for daily excess return, paired difference, and optional Barra style alpha."""
    ea = excess_ret_a.dropna().astype("float64")
    ea.index = pd.to_datetime(ea.index)
    idx = ea.index

    if excess_ret_b is not None:
        eb = excess_ret_b.dropna().astype("float64")
        eb.index = pd.to_datetime(eb.index)
        idx = idx.intersection(eb.index)

    X_style = None
    if barra_style_df is not None:
        bs = barra_style_df.copy()
        bs.index = pd.to_datetime(bs.index)
        idx = idx.intersection(bs.index)
        style_cols = sorted(c for c in bs.columns if c.isascii() and c != "Country")
        design_cols = (["Country"] if "Country" in bs.columns else []) + style_cols
        X_style = np.column_stack([np.ones(len(idx)), bs.loc[idx, design_cols].to_numpy(dtype="float64")])

    a_arr = ea.loc[idx].to_numpy(dtype="float64")
    b_arr = eb.loc[idx].to_numpy(dtype="float64") if excess_ret_b is not None else None
    n_t = len(a_arr)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_t / block_len))
    offsets = np.arange(block_len)[None, :]

    boot_a = np.empty(n_boot, dtype="float64")
    boot_diff = np.empty(n_boot, dtype="float64") if b_arr is not None else None
    boot_alpha = np.empty(n_boot, dtype="float64") if X_style is not None else None

    for i in range(n_boot):
        starts = rng.integers(0, n_t, size=n_blocks)[:, None]
        sel_idx = ((starts + offsets) % n_t).ravel()[:n_t]
        sa = a_arr[sel_idx]
        boot_a[i] = sa.mean() * 252.0 * 100.0
        if b_arr is not None and boot_diff is not None:
            boot_diff[i] = (sa - b_arr[sel_idx]).mean() * 252.0 * 100.0
        if X_style is not None and boot_alpha is not None:
            beta, *_ = np.linalg.lstsq(X_style[sel_idx], sa, rcond=None)
            boot_alpha[i] = beta[0] * 252.0 * 100.0

    def _summ(arr: np.ndarray, pt: float) -> dict[str, float]:
        p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        return {
            "point": round(float(pt), 4),
            "ci_low": round(float(np.quantile(arr, 0.025)), 4),
            "ci_high": round(float(np.quantile(arr, 0.975)), 4),
            "se": round(float(np.std(arr, ddof=1)), 4),
            "p_val": round(min(1.0, p_two), 4),
        }

    res: dict[str, Any] = {
        "n_days": int(n_t),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "excess_a_ann_pct": _summ(boot_a, float(a_arr.mean() * 252.0 * 100.0)),
    }
    if b_arr is not None and boot_diff is not None:
        res["diff_a_minus_b_ann_pct"] = _summ(boot_diff, float((a_arr - b_arr).mean() * 252.0 * 100.0))
    if X_style is not None and boot_alpha is not None:
        pt_beta, *_ = np.linalg.lstsq(X_style, a_arr, rcond=None)
        res["style_alpha_ann_pct"] = _summ(boot_alpha, float(pt_beta[0] * 252.0 * 100.0))
    return res
