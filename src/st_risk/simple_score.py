"""Zero-ML 5-indicator composite ST/*ST risk score used as drift thermometer & fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_simple_st_score(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the transparent 5-indicator composite ST risk score from feature_builder columns."""
    out = df.copy()
    r1 = pd.to_numeric(out["R1_FIN_COMBO"], errors="coerce").fillna(0).astype(float)
    r2 = pd.to_numeric(out["R2_NEG_EQUITY"], errors="coerce").fillna(0).astype(float)
    r4 = pd.to_numeric(out["R4_LIAN_DIAOCHA"], errors="coerce").fillna(0).astype(float)
    r5 = pd.to_numeric(out["R5_PRICE_MV_REDLINE"], errors="coerce").fillna(0).astype(float)

    prof = pd.to_numeric(out["min_3profit_ttm_to_assets"], errors="coerce").fillna(0.0)
    rev_ratio = np.expm1(pd.to_numeric(out["rev_ttm_to_thresh_cur"], errors="coerce").fillna(2.0))
    loss_sev = np.clip((0.02 - prof) / 0.17, 0.0, 1.0)
    rev_near = np.clip((3.0 - rev_ratio) / 2.0, 0.0, 1.0)
    consec = np.clip(pd.to_numeric(out["consec_loss_years_ded"], errors="coerce").fillna(0.0) / 3.0, 0.0, 1.0)
    s1 = np.maximum(r1, 0.55 * (loss_sev * rev_near) + 0.30 * loss_sev + 0.15 * consec) * 100.0

    burn = pd.to_numeric(out["equity_burn_runway"], errors="coerce").fillna(10.0)
    burn_risk = np.clip((5.0 - burn) / 5.0, 0.0, 1.0)
    eqy_drop = np.clip((-pd.to_numeric(out["equity_yoy"], errors="coerce").fillna(0.0)) / 0.50, 0.0, 1.0)
    s2 = np.maximum(r2, 0.60 * burn_risk + 0.40 * eqy_drop) * 100.0

    ill_days = pd.to_numeric(out["illeg_company_days_2y"], errors="coerce").fillna(0.0)
    ill_risk = np.clip(np.log1p(ill_days) / np.log1p(4.0), 0.0, 1.0)
    s3 = np.maximum(r4, ill_risk) * 100.0

    pledge = pd.to_numeric(out["pledge_ratio"], errors="coerce").fillna(0.0)
    apr_day = pd.to_numeric(out["annual_pred_apr_day"], errors="coerce").fillna(0.0)
    pledge_risk = np.clip((pledge - 10.0) / 50.0, 0.0, 1.0)
    late_risk = np.where(apr_day > 0, np.clip((apr_day - 15.0) / 16.0, 0.0, 1.0), 0.0)
    s4 = np.maximum(r5 * 0.85, 0.55 * pledge_risk + 0.45 * late_risk) * 100.0

    rev_yoy = pd.to_numeric(out["rev_yoy"], errors="coerce").fillna(0.0)
    cov = pd.to_numeric(out["analyst_cov_num"], errors="coerce").fillna(0.0)
    rev_drop = np.clip(-rev_yoy / 0.50, 0.0, 1.0)
    no_cov = (cov <= 0).astype(float)
    s5 = (0.65 * rev_drop + 0.35 * no_cov) * 100.0

    hard_cnt = (r1 + r2 + r4 + r5).astype(int)
    raw_score = 0.36 * s1 + 0.22 * s2 + 0.20 * s3 + 0.12 * s4 + 0.10 * s5 + 35.0 * np.minimum(hard_cnt, 2)

    out["simple_risk_score"] = np.round(raw_score, 4)
    if "asof_date" in out.columns and out["asof_date"].nunique() > 1:
        out["simple_rank_pct"] = out.groupby("asof_date")["simple_risk_score"].rank(pct=True, ascending=True)
    else:
        out["simple_rank_pct"] = out["simple_risk_score"].rank(pct=True, ascending=True)
    out["simple_is_top5"] = (out["simple_rank_pct"] >= 0.95).astype("int8")
    return out
