"""Project configuration, paths, regulatory thresholds, and converged 35-feature specification."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
_DEFAULT_RAW_DIR = ROOT_DIR.parent / "股票风险建模" / "data" / "raw"
_LOCAL_RAW_DIR = ROOT_DIR / "data" / "raw"

if os.environ.get("ST_RISK_DATA_DIR"):
    RAW_DIR = Path(os.environ["ST_RISK_DATA_DIR"]).expanduser().resolve()
elif _LOCAL_RAW_DIR.exists() and any(_LOCAL_RAW_DIR.glob("*.parquet")):
    RAW_DIR = _LOCAL_RAW_DIR
elif _DEFAULT_RAW_DIR.exists():
    RAW_DIR = _DEFAULT_RAW_DIR
else:
    RAW_DIR = _LOCAL_RAW_DIR

ASHARE_CACHE_DIR = Path(os.environ.get("ASHARE_CACHE_DIR", "~/quant_data/ashare_cache")).expanduser().resolve()

OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
PRED_DIR = OUTPUT_DIR / "predictions"
METRIC_DIR = OUTPUT_DIR / "metrics"
DAILY_DIR = OUTPUT_DIR / "daily"

for _d in (OUTPUT_DIR, MODEL_DIR, PRED_DIR, METRIC_DIR, DAILY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MODEL_VERSION = "20261201_st_risk_final_v1"

# Horizon and strict embargo (H + 1 days)
HORIZON_DAYS = 365
EMBARGO_DAYS = 366

# Panel start date (post-2020 registration/delisting reform baseline)
PANEL_START_DATE = "2020-12-31"
# Minimum listing age (calendar days) for normal universe
MIN_LISTED_DAYS = 365

# 2024 "New 9 Rules" effective date
NEW_RULES_DATE = pd.Timestamp("2024-04-30")

# Cooling-off days after CSRC administrative punishment / closure before clearing R4_LIAN_DIAOCHA
R4_SETTLE_WAIT_DAYS = 60

# Converged 35 core features (12 core business tables + ashare_st/ashare_desc/citics_ind)
FINAL_FEATURES: list[str] = [
    # 1. Financial redline & solvency (10)
    "min_3profit_ttm_to_assets",
    "min_3profit_y0_to_assets",
    "rev_ttm_to_thresh_cur",
    "rev_ttm_to_thresh_new",
    "equity_burn_runway",
    "equity_yoy",
    "net_assets_to_assets",
    "roe_ttm",
    "debt_to_assets",
    "consec_loss_years_ded",
    # 2. Earnings quality & cash (7)
    "rev_yoy",
    "ocf_ttm_to_assets",
    "cash_to_short_debt",
    "undistributed_profit_to_assets",
    "cash_debt_both_high",
    "oth_rcv_to_assets",
    "acct_rcv_to_rev",
    # 3. Profit notice & annual report timing (4)
    "annual_pred_apr_day",
    "annual_pred_postpone_cnt",
    "notice_min_np_to_equity",
    "notice_hit_combo",
    # 4. Regulatory illegality & CSRC investigation (6)
    "illeg_company_days_2y",
    "days_since_lian_diaocha",
    "illeg_cnt_2y",
    "illeg_audit_beh_2y",
    "illeg_fraud_2y",
    "severe_disposal_cnt_2y",
    # 5. Governance, market tail, ST history & rule summary (8)
    "pledge_ratio",
    "top1_holder_pct",
    "analyst_cov_num",
    "dist_to_mv_thresh",
    "dist_to_1yuan",
    "rel_ret_120d",
    "ever_st_before",
    "rule_hit_count",
]


def get_rev_threshold(board: str | None, asof_date: pd.Timestamp, force_latest: bool = False) -> float:
    """Return regulatory operating revenue floor (RMB yuan) for financial combo ST/*ST."""
    b = (board or "").strip()
    if "北" in b:
        return 0.5e8
    if force_latest or pd.Timestamp(asof_date) >= NEW_RULES_DATE:
        if "创业" in b or "科创" in b:
            return 1.0e8
        return 3.0e8
    return 1.0e8


def get_mv_threshold_wan(board: str | None, asof_date: pd.Timestamp, force_latest: bool = False) -> float:
    """Return market-cap delisting floor (10k RMB / 万元, matching ASHAREEODDERIVATIVEINDICATOR.S_VAL_MV)."""
    b = (board or "").strip()
    if force_latest or pd.Timestamp(asof_date) >= NEW_RULES_DATE:
        if "创业" in b or "科创" in b or "北" in b:
            return 30000.0
        return 50000.0
    return 30000.0


def encode_board(board: str | None) -> int:
    """Encode listing board into integer category."""
    b = (board or "").strip()
    if "创业" in b:
        return 1
    if "科创" in b:
        return 2
    if "北" in b:
        return 3
    return 0


@dataclass(frozen=True)
class HorizonConfig:
    """Switchable configuration for 12m (baseline), 6m, and 3m ST warning models."""

    name: str
    horizon_days: int
    embargo_days: int
    use_calendar_feature: bool
    feature_cols: tuple[str, ...]
    trigger_mode: str
    prob_threshold: float | None
    model_version: str
    tag: str


HORIZON_PRESETS: dict[str, HorizonConfig] = {
    "12m": HorizonConfig(
        name="12m",
        horizon_days=HORIZON_DAYS,
        embargo_days=EMBARGO_DAYS,
        use_calendar_feature=False,
        feature_cols=tuple(FINAL_FEATURES),
        trigger_mode="rank_top5",
        prob_threshold=None,
        model_version=MODEL_VERSION,
        tag="final_v1",
    ),
    "6m": HorizonConfig(
        name="6m",
        horizon_days=180,
        embargo_days=181,
        use_calendar_feature=True,
        feature_cols=tuple(FINAL_FEATURES + ["days_to_apr30"]),
        trigger_mode="prob_threshold",
        prob_threshold=0.05,
        model_version="20261202_st_risk_final_6m_v1",
        tag="final_6m_v1",
    ),
    "3m": HorizonConfig(
        name="3m",
        horizon_days=90,
        embargo_days=91,
        use_calendar_feature=True,
        feature_cols=tuple(FINAL_FEATURES + ["days_to_apr30"]),
        trigger_mode="prob_threshold",
        prob_threshold=0.03,
        model_version="20261202_st_risk_final_3m_v1",
        tag="final_3m_v1",
    ),
}


def get_horizon_config(horizon: str = "12m") -> HorizonConfig:
    """Return validated HorizonConfig for '12m', '6m', or '3m'."""
    key = horizon.strip().lower()
    if key not in HORIZON_PRESETS:
        raise ValueError(f"Unsupported horizon '{horizon}'. Expected one of {list(HORIZON_PRESETS)}")
    return HORIZON_PRESETS[key]
