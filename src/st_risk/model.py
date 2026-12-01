"""Converged 2-model ensemble (CalibratedLGBM Unified + decollinearized L2 LogReg) & risk scoring."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from st_risk.config import EMBARGO_DAYS, FINAL_FEATURES, MODEL_DIR
from st_risk.feature_builder import compute_days_to_apr30

logger = logging.getLogger(__name__)


@dataclass
class FoldSpec:
    name: str
    train_end: str
    test_start: str
    test_end: str
    require_complete: bool = True


DEFAULT_FOLDS = [
    FoldSpec(
        name="Fold1_2024_OOS",
        train_end="2022-11-30",
        test_start="2023-12-29",
        test_end="2024-11-29",
        require_complete=True,
    ),
    FoldSpec(
        name="Fold2_2025_OOS",
        train_end="2023-11-30",
        test_start="2024-12-31",
        test_end="2025-11-28",
        require_complete=True,
    ),
    FoldSpec(
        name="Fold3_2026_H1_YTD",
        train_end="2024-11-29",
        test_start="2025-12-31",
        test_end="2026-06-30",
        require_complete=False,
    ),
]

HORIZON_FOLDS: dict[str, list[FoldSpec]] = {
    "12m": DEFAULT_FOLDS,
    "6m": [
        FoldSpec("Fold1_2024_OOS", "2023-06-30", "2023-12-29", "2024-11-29", True),
        FoldSpec("Fold2_2025_OOS", "2024-06-28", "2024-12-31", "2025-11-28", True),
        FoldSpec("Fold3_2026_H1_YTD", "2025-06-30", "2025-12-31", "2026-06-30", False),
    ],
    "3m": [
        FoldSpec("Fold1_2024_OOS", "2023-09-28", "2023-12-29", "2024-11-29", True),
        FoldSpec("Fold2_2025_OOS", "2024-09-30", "2024-12-31", "2025-11-28", True),
        FoldSpec("Fold3_2026_H1_YTD", "2025-09-30", "2025-12-31", "2026-06-30", False),
    ],
}


def assert_fold_embargo(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fold_name: str,
    embargo_days: int = EMBARGO_DAYS,
) -> None:
    """Hard assertion verifying zero temporal leakage across train label window and test asof_date."""
    tr_max_asof = pd.Timestamp(train_df["asof_date"].max())
    tr_max_label_end = pd.Timestamp(train_df["label_end_date"].max())
    te_min_asof = pd.Timestamp(test_df["asof_date"].min())
    gap_days = (te_min_asof - tr_max_asof).days
    assert tr_max_label_end < te_min_asof, (
        f"[{fold_name}] Embargo violation: train max label_end={tr_max_label_end} >= test min asof={te_min_asof}"
    )
    assert gap_days >= embargo_days, f"[{fold_name}] Embargo days {gap_days} < required {embargo_days}"
    logger.info(
        "[%s] Embargo OK: train_asof<=%s (label_end<=%s) | test_asof>=%s (gap=%dd, req>=%dd, n_tr=%d, n_te=%d)",
        fold_name, tr_max_asof.strftime("%Y-%m-%d"), tr_max_label_end.strftime("%Y-%m-%d"),
        te_min_asof.strftime("%Y-%m-%d"), gap_days, embargo_days, len(train_df), len(test_df),
    )


class TabularLogReg:
    """Winsorized, median-imputed L2 Logistic Regression with train-only collinearity pruning."""

    def __init__(self, c: float = 0.15, corr_threshold: float | None = 0.90):
        self.c = c
        self.corr_threshold = corr_threshold
        self.medians_: np.ndarray | None = None
        self.lo_: np.ndarray | None = None
        self.hi_: np.ndarray | None = None
        self.keep_idx_: np.ndarray | None = None
        self.scaler_ = StandardScaler()
        self.clf_ = LogisticRegression(C=self.c, max_iter=1000, solver="lbfgs")

    def _transform(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X = X.astype("float64", copy=True)
        if fit:
            self.medians_ = np.nanmedian(X, axis=0)
            self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        inds = np.where(~np.isfinite(X))
        if len(inds[0]) > 0:
            X[inds] = np.take(self.medians_, inds[1])
        if fit:
            self.lo_ = np.quantile(X, 0.01, axis=0)
            self.hi_ = np.quantile(X, 0.99, axis=0)
        X = np.clip(X, self.lo_, self.hi_)
        if fit:
            return self.scaler_.fit_transform(X)
        return self.scaler_.transform(X)

    def _select_uncorrelated_cols(self, Xt: np.ndarray, y: np.ndarray) -> np.ndarray:
        n_feat = Xt.shape[1]
        if self.corr_threshold is None or n_feat <= 1:
            return np.arange(n_feat)
        y_f = y.astype("float64")
        y_c = y_f - y_f.mean()
        y_std = float(np.sqrt((y_c ** 2).sum()))
        Xt_c = Xt - Xt.mean(axis=0, keepdims=True)
        x_std = np.sqrt((Xt_c ** 2).sum(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            uni_sig = np.abs((Xt_c * y_c[:, None]).sum(axis=0) / np.maximum(x_std * y_std, 1e-12))
            uni_sig = np.where(np.isfinite(uni_sig) & (x_std > 1e-12), uni_sig, 0.0)
            corr_mat = np.abs((Xt_c.T @ Xt_c) / np.maximum(np.outer(x_std, x_std), 1e-12))
            corr_mat = np.where(np.isfinite(corr_mat), corr_mat, 0.0)

        order = np.argsort(-uni_sig)
        kept: list[int] = []
        for idx in order:
            if x_std[idx] <= 1e-12:
                continue
            if any(corr_mat[idx, k] >= self.corr_threshold for k in kept):
                continue
            kept.append(int(idx))
        return np.array(sorted(kept), dtype=int) if kept else np.arange(n_feat)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularLogReg":
        Xt = self._transform(X, fit=True)
        self.keep_idx_ = self._select_uncorrelated_cols(Xt, y) if self.corr_threshold is not None else None
        X_use = Xt[:, self.keep_idx_] if self.keep_idx_ is not None else Xt
        self.clf_.fit(X_use, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xt = self._transform(X, fit=False)
        keep = getattr(self, "keep_idx_", None)
        X_use = Xt[:, keep] if keep is not None else Xt
        return self.clf_.predict_proba(X_use)[:, 1]


def _make_lgb_model(seed: int = 42, n_estimators: int = 350) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=15.0,
        reg_alpha=2.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


class CalibratedLGBM:
    """Regularized LightGBM with embargo-safe chronological 3-block OOF Platt calibration."""

    def __init__(self, seed: int = 42, n_estimators: int = 350):
        self.seed = seed
        self.n_estimators = n_estimators
        self.model_: lgb.LGBMClassifier | None = None
        self.platt_: LogisticRegression | None = None

    def fit(self, df_train: pd.DataFrame, feature_cols: list[str], target_col: str = "y_any") -> "CalibratedLGBM":
        X_df = df_train[feature_cols].astype("float32")
        y = df_train[target_col].to_numpy(dtype="int32")

        dates = np.sort(df_train["asof_date"].unique())
        asof_all = pd.to_datetime(df_train["asof_date"]).to_numpy()
        if "label_end_date" in df_train.columns:
            label_end_all = pd.to_datetime(df_train["label_end_date"]).to_numpy()
        else:
            label_end_all = asof_all + np.timedelta64(EMBARGO_DAYS, "D")

        oof_raw = np.full(len(df_train), np.nan, dtype="float64")
        if len(dates) >= 9:
            blocks = np.array_split(dates, 3)
            for bi in range(1, 3):
                val_dates = set(blocks[bi])
                val_start = np.datetime64(pd.Timestamp(blocks[bi].min()))
                tr_dates = set(np.concatenate(blocks[:bi]))
                tr_mask = (df_train["asof_date"].isin(tr_dates).to_numpy()) & (label_end_all < val_start)
                va_mask = df_train["asof_date"].isin(val_dates).to_numpy()
                if y[tr_mask].sum() >= 10 and y[va_mask].sum() >= 1:
                    m_cv = _make_lgb_model(self.seed + bi, self.n_estimators)
                    m_cv.fit(X_df.iloc[tr_mask], y[tr_mask])
                    oof_raw[va_mask] = m_cv.predict_proba(X_df.iloc[va_mask])[:, 1]

        self.model_ = _make_lgb_model(self.seed, self.n_estimators)
        self.model_.fit(X_df, y)

        valid_oof = np.isfinite(oof_raw)
        if valid_oof.sum() >= 500 and y[valid_oof].sum() >= 10:
            self.platt_ = LogisticRegression(C=1.0, max_iter=500)
            self.platt_.fit(_logit(oof_raw[valid_oof]).reshape(-1, 1), y[valid_oof])
        else:
            self.platt_ = None
        return self

    def predict_proba(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        assert self.model_ is not None
        X_df = df[feature_cols].astype("float32")
        raw = self.model_.predict_proba(X_df)[:, 1]
        if self.platt_ is not None:
            return self.platt_.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        return raw


def _risk_tier(pct_rank: float) -> str:
    if pct_rank >= 0.95:
        return "极高危(Top5%拉黑)"
    if pct_rank >= 0.90:
        return "高危(Top10%预警)"
    if pct_rank >= 0.80:
        return "关注(Top20%)"
    return "正常"


def explain_row_risks(row: pd.Series) -> str:
    """Generate concise human-readable Top-3 risk attribution tags for a single stock row."""
    reasons: list[tuple[int, str]] = []
    if row.get("R2_NEG_EQUITY", 0) == 1:
        reasons.append((100, "净资产为负"))
    if row.get("R1_FIN_COMBO", 0) == 1:
        reasons.append((95, "亏损且营收低于板块红线"))
    if row.get("R4_LIAN_DIAOCHA", 0) == 1:
        reasons.append((92, "近2年立案调查(未结案)"))
    if row.get("notice_hit_combo", 0) == 1:
        reasons.append((90, "业绩预告直触亏损+低营收"))
    elif pd.notna(row.get("notice_min_np_to_equity")) and float(row["notice_min_np_to_equity"]) < 0:
        reasons.append((65, "近期业绩预告亏损"))
    if row.get("R3_CONSEC_3Y_LOSS", 0) == 1:
        reasons.append((85, "连续3年+扣非/净利亏损"))
    elif row.get("consec_loss_years_ded", 0) == 2:
        reasons.append((60, "连续2年亏损"))
    if pd.notna(row.get("dist_to_1yuan")) and float(row["dist_to_1yuan"]) < 0.35:
        reasons.append((82, "股价逼近1元面值线"))
    if pd.notna(row.get("dist_to_mv_thresh")) and float(row["dist_to_mv_thresh"]) < 0.35:
        reasons.append((80, "市值逼近退市红线"))
    if row.get("illeg_fraud_2y", 0) > 0:
        reasons.append((78, "近2年涉信披/财报违规"))
    if row.get("illeg_audit_beh_2y", 0) > 0:
        reasons.append((74, "近2年涉审计/年报问询记录"))
    if row.get("severe_disposal_cnt_2y", 0) > 0:
        reasons.append((70, f"近2年重处分({int(row['severe_disposal_cnt_2y'])}次)"))
    if row.get("ever_st_before", 0) == 1:
        reasons.append((64, "历史曾戴帽"))
    if row.get("equity_burn_runway", 10.0) < 1.5 and row.get("min_3profit_ttm_to_assets", 0.0) < 0:
        reasons.append((62, "净资产消耗跑道<1.5年"))
    if row.get("annual_pred_apr_day", 0) >= 24:
        reasons.append((55, "年报预约4月最后一周"))
    if row.get("oth_rcv_to_assets", 0.0) > 0.08:
        reasons.append((52, "其他应收款占比较高"))
    if pd.notna(row.get("pledge_ratio")) and float(row["pledge_ratio"]) > 30.0:
        reasons.append((50, f"高质押率({float(row['pledge_ratio']):.1f}%)"))
    if pd.notna(row.get("rel_ret_120d")) and float(row["rel_ret_120d"]) < -0.30:
        reasons.append((45, f"近半年显著跑输({float(row['rel_ret_120d'])*100:.0f}%)"))
    if row.get("R6_DIVIDEND_RISK", 0) == 1:
        reasons.append((40, "分红不达标警示"))

    if not reasons:
        return "综合财务与市场尾部偏弱"
    reasons.sort(key=lambda x: x[0], reverse=True)
    return "；".join(r[1] for r in reasons[:3])


@dataclass
class FinalSTModelBundle:
    """Converged 2-model ST risk bundle (0.75*LGBM_Unified + 0.25*LogReg_L2)."""

    feature_cols: list[str]
    lgb_unified: CalibratedLGBM
    logreg: TabularLogReg
    w_lgb: float = 0.75
    w_lr: float = 0.25
    model_version: str = ""
    horizon: str = "12m"
    horizon_days: int = 365
    trigger_mode: str = "rank_top5"
    prob_threshold: float | None = None

    def _ensure_feature_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        if "days_to_apr30" in self.feature_cols and "days_to_apr30" not in df.columns:
            out = df.copy()
            out["days_to_apr30"] = pd.to_datetime(out["asof_date"]).map(compute_days_to_apr30)
            return out
        return df

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        feat_df = self._ensure_feature_frame(df)
        X = feat_df[self.feature_cols].to_numpy(dtype="float32")
        p_lgb = self.lgb_unified.predict_proba(feat_df, self.feature_cols)
        p_lr = self.logreg.predict_proba(X)
        p_ens = self.w_lgb * p_lgb + self.w_lr * p_lr
        return pd.DataFrame(
            {"prob_lgb": p_lgb, "prob_logreg": p_lr, "prob_st_12m": p_ens},
            index=df.index,
        )

    def score_cross_section(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a single or multi-date cross-section with Top-5% / prob_threshold + R1/R2/R4 blacklist and R6 warning."""
        preds = self.predict_proba(df)
        out = pd.concat([df.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
        if out["asof_date"].nunique() > 1:
            out["risk_rank_pct"] = out.groupby("asof_date")["prob_st_12m"].rank(pct=True, ascending=True)
        else:
            out["risk_rank_pct"] = out["prob_st_12m"].rank(pct=True, ascending=True)

        out["is_top5"] = (out["risk_rank_pct"] >= 0.95).astype("int8")
        out["is_top10_warning"] = (out["risk_rank_pct"] >= 0.90).astype("int8")

        trig_mode = getattr(self, "trigger_mode", "rank_top5")
        prob_th = getattr(self, "prob_threshold", None)
        out["horizon"] = getattr(self, "horizon", "12m")
        if trig_mode == "prob_threshold" and prob_th is not None:
            out["is_ml_trigger"] = (out["prob_st_12m"] >= float(prob_th)).astype("int8")
        else:
            out["is_ml_trigger"] = out["is_top5"].astype("int8")

        r1 = out.get("R1_FIN_COMBO", pd.Series(0, index=out.index)).fillna(0).astype(int)
        r2 = out.get("R2_NEG_EQUITY", pd.Series(0, index=out.index)).fillna(0).astype(int)
        r4 = out.get("R4_LIAN_DIAOCHA", pd.Series(0, index=out.index)).fillna(0).astype(int)
        r6 = out.get("R6_DIVIDEND_RISK", pd.Series(0, index=out.index)).fillna(0).astype(int)

        out["is_blacklist"] = ((out["is_ml_trigger"] == 1) | (r4 == 1) | (r1 == 1) | (r2 == 1)).astype("int8")
        out["is_div_warning"] = (r6 == 1).astype("int8")
        out["risk_tier"] = out["risk_rank_pct"].apply(_risk_tier)
        rule_keys = ["R1_FIN_COMBO", "R2_NEG_EQUITY", "R3_CONSEC_3Y_LOSS", "R4_LIAN_DIAOCHA", "R5_PRICE_MV_REDLINE", "R6_DIVIDEND_RISK"]
        out["rule_flags"] = out.apply(
            lambda r: ",".join(k for k in rule_keys if r.get(k, 0) == 1),
            axis=1,
        )
        out["top_risk_reasons"] = out.apply(explain_row_risks, axis=1)
        return out


def train_final_bundle(
    train_df: pd.DataFrame,
    feature_cols: list[str] = FINAL_FEATURES,
    model_version: str = "",
    horizon: str = "12m",
    horizon_days: int = 365,
    trigger_mode: str = "rank_top5",
    prob_threshold: float | None = None,
) -> FinalSTModelBundle:
    """Train converged 2-model bundle (CalibratedLGBM Unified + decollinearized L2 LogReg)."""
    cols = list(feature_cols)
    if "days_to_apr30" in cols and "days_to_apr30" not in train_df.columns:
        train_df = train_df.copy()
        train_df["days_to_apr30"] = pd.to_datetime(train_df["asof_date"]).map(compute_days_to_apr30)

    X = train_df[cols].to_numpy(dtype="float32")
    y = train_df["y_any"].to_numpy(dtype="int32")

    logger.info("Training TabularLogReg(C=0.15, corr_thresh=0.90) [%s] on %d rows (pos=%d)...", horizon, len(train_df), int(y.sum()))
    lr = TabularLogReg(c=0.15, corr_threshold=0.90).fit(X, y)

    logger.info("Training CalibratedLGBM(Unified, n_estimators=350) [%s]...", horizon)
    lgb_u = CalibratedLGBM(seed=42, n_estimators=350).fit(train_df, cols, "y_any")

    return FinalSTModelBundle(
        feature_cols=cols,
        lgb_unified=lgb_u,
        logreg=lr,
        w_lgb=0.75,
        w_lr=0.25,
        model_version=model_version,
        horizon=horizon,
        horizon_days=horizon_days,
        trigger_mode=trigger_mode,
        prob_threshold=prob_threshold,
    )


def save_bundle(bundle: FinalSTModelBundle, name: str) -> str:
    path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(bundle, path)
    return str(path)


def load_bundle(name: str) -> FinalSTModelBundle:
    path = MODEL_DIR / f"{name}.joblib"
    return joblib.load(path)
