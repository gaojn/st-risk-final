"""Fast single-date production ST risk scoring script with drift thermometer & daily diff."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from st_risk.config import DAILY_DIR, PRED_DIR, get_horizon_config  # noqa: E402
from st_risk.data_loader import load_local_raw, update_raw_data_incremental  # noqa: E402
from st_risk.feature_builder import build_single_date_features, prepare_feature_context  # noqa: E402
from st_risk.label_builder import get_normal_universe_at_date  # noqa: E402
from st_risk.model import load_bundle  # noqa: E402
from st_risk.simple_score import compute_simple_st_score  # noqa: E402

logger = logging.getLogger(__name__)


def _attach_industry_single(df: pd.DataFrame, citics_ind: pd.DataFrame, asof_ts: pd.Timestamp) -> pd.DataFrame:
    cit = citics_ind.copy()
    cit["START_DATE"] = pd.to_datetime(cit["START_DATE"])
    cit["END_DATE"] = pd.to_datetime(cit["END_DATE"])
    cit_day = cit[(cit["START_DATE"] <= asof_ts) & (cit["END_DATE"] >= asof_ts)].drop_duplicates("S_INFO_WINDCODE")
    out = df.merge(
        cit_day[["S_INFO_WINDCODE", "CITICS_IND_NAME_L1"]].rename(columns={"CITICS_IND_NAME_L1": "industry_l1"}),
        on="S_INFO_WINDCODE",
        how="left",
    )
    out["industry_l1"] = out["industry_l1"].fillna("未知")
    return out


DIFF_COLS = [
    "prev_date", "asof_date", "S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME",
    "industry_l1", "diff_type", "prev_prob", "cur_prob", "prob_delta", "top_risk_reasons",
]


def _compute_daily_diff(cur_df: pd.DataFrame, asof_str: str, daily_dir: Path, tag: str = "final_v1") -> pd.DataFrame:
    prior_files = sorted(
        p for p in daily_dir.glob(f"*_st_risk_{tag}.parquet")
        if p.name[:8].isdigit() and p.name[:8] < asof_str
    )
    if not prior_files:
        return pd.DataFrame(columns=DIFF_COLS)
    prev_path = prior_files[-1]
    prev_df = pd.read_parquet(prev_path)
    prev_date = prev_path.name[:8]

    merged = cur_df.merge(
        prev_df[["S_INFO_WINDCODE", "prob_st_12m", "is_blacklist", "rule_flags"]].rename(
            columns={"prob_st_12m": "prev_prob", "is_blacklist": "prev_bl", "rule_flags": "prev_rule_flags"}
        ),
        on="S_INFO_WINDCODE",
        how="left",
    )
    merged["prob_delta"] = merged["prob_st_12m"] - merged["prev_prob"]
    events = []
    for _, r in merged.iterrows():
        flags = []
        if r.get("is_blacklist", 0) == 1 and r.get("prev_bl", 0) == 0:
            flags.append("NEW_BLACKLIST")
        if r.get("is_blacklist", 0) == 0 and r.get("prev_bl", 0) == 1:
            flags.append("EXIT_BLACKLIST")
        if pd.notna(r["prob_delta"]) and r["prob_delta"] >= 0.05:
            flags.append("PROB_JUMP")
        if "R4_LIAN_DIAOCHA" in str(r.get("rule_flags", "")) and "R4_LIAN_DIAOCHA" not in str(r.get("prev_rule_flags", "")):
            flags.append("NEW_LIAN")
        if flags:
            events.append(
                {
                    "prev_date": prev_date,
                    "asof_date": asof_str,
                    "S_INFO_WINDCODE": r["S_INFO_WINDCODE"],
                    "S_INFO_NAME": r["S_INFO_NAME"],
                    "S_INFO_LISTBOARDNAME": r["S_INFO_LISTBOARDNAME"],
                    "industry_l1": r["industry_l1"],
                    "diff_type": "|".join(flags),
                    "prev_prob": round(float(r["prev_prob"]), 4) if pd.notna(r["prev_prob"]) else None,
                    "cur_prob": round(float(r["prob_st_12m"]), 4),
                    "prob_delta": round(float(r["prob_delta"]), 4) if pd.notna(r["prob_delta"]) else None,
                    "top_risk_reasons": r["top_risk_reasons"],
                }
            )
    diff_df = pd.DataFrame(events, columns=DIFF_COLS)
    if not diff_df.empty:
        diff_df = diff_df.sort_values(["diff_type", "cur_prob"], ascending=[True, False]).reset_index(drop=True)
    return diff_df


def score_single_day(
    target_date: str | None = None,
    incremental_ck: bool = False,
    allow_ck_deriv: bool = False,
    horizon: str = "12m",
    model_name: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    t0 = time.time()
    hcfg = get_horizon_config(horizon)
    eff_model_name = model_name or hcfg.model_version
    tgt_ts = pd.Timestamp(target_date) if target_date else None

    if incremental_ck:
        raw = update_raw_data_incremental(target_date=tgt_ts)
        px_dts = pd.to_datetime(raw["eod_prices"]["TRADE_DT"])
        asof_ts = tgt_ts if tgt_ts is not None else px_dts.max()
    else:
        raw, asof_ts = load_local_raw(target_date=tgt_ts, allow_ck_deriv=allow_ck_deriv)

    bundle = load_bundle(eff_model_name)
    cs_base = get_normal_universe_at_date(asof_ts, raw)
    if cs_base.empty:
        raise RuntimeError(f"Empty normal A-share universe on {asof_ts.strftime('%Y-%m-%d')}")

    ctx = prepare_feature_context(raw, [asof_ts], lookback_px_days=240)
    feat_df = build_single_date_features(asof_ts, cs_base, ctx)
    feat_df = _attach_industry_single(feat_df, raw["citics_ind"], asof_ts)

    scored = bundle.score_cross_section(feat_df)
    scored = compute_simple_st_score(scored)

    # Drift thermometer: Top-5% overlap with zero-ML 5-indicator baseline
    n_top5 = int(scored["is_top5"].sum())
    n_ml_trig = int(scored["is_ml_trigger"].sum())
    overlap_top5 = int(((scored["is_top5"] == 1) & (scored["simple_is_top5"] == 1)).sum())
    overlap_pct = overlap_top5 / max(n_top5, 1) * 100.0

    out_cols = [
        "asof_date", "horizon", "S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME", "industry_l1",
        "is_suspended", "prob_st_12m", "prob_lgb", "prob_logreg", "risk_rank_pct",
        "is_top5", "is_ml_trigger", "is_top10_warning", "is_blacklist", "is_div_warning", "risk_tier",
        "rule_hit_count", "rule_flags", "top_risk_reasons",
        "simple_risk_score", "simple_rank_pct",
    ]
    out_df = scored[out_cols].sort_values("prob_st_12m", ascending=False).reset_index(drop=True)

    ymd = asof_ts.strftime("%Y%m%d")
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    pq_path = DAILY_DIR / f"{ymd}_st_risk_{hcfg.tag}.parquet"
    csv_path = DAILY_DIR / f"{ymd}_st_risk_{hcfg.tag}.csv"
    out_df.to_parquet(pq_path, index=False)
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    max_px = pd.to_datetime(raw["eod_prices"]["TRADE_DT"]).max()
    if asof_ts >= max_px:
        out_df.to_parquet(PRED_DIR / f"{eff_model_name}.parquet", index=False)
        out_df.to_csv(PRED_DIR / f"{eff_model_name}.csv", index=False, encoding="utf-8-sig")

    diff_df = _compute_daily_diff(out_df, ymd, DAILY_DIR, tag=hcfg.tag)
    diff_df.to_csv(DAILY_DIR / f"{ymd}_diff_{hcfg.tag}.csv", index=False, encoding="utf-8-sig")

    stats = {
        "asof_date": asof_ts.strftime("%Y-%m-%d"),
        "horizon": hcfg.name,
        "trigger_mode": hcfg.trigger_mode,
        "prob_threshold": hcfg.prob_threshold,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_stocks": int(len(out_df)),
        "n_nan_probs": int(out_df["prob_st_12m"].isna().sum()),
        "n_top5": n_top5,
        "n_ml_trigger": n_ml_trig,
        "n_blacklist": int(out_df["is_blacklist"].sum()),
        "n_div_warning": int(out_df["is_div_warning"].sum()),
        "drift_top5_overlap_cnt": overlap_top5,
        "drift_top5_overlap_pct": round(overlap_pct, 1),
        "diff_events": int(len(diff_df)),
        "out_csv": str(csv_path),
    }
    logger.info("Daily score finished: %s", stats)
    return out_df, diff_df, stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Daily ST risk scoring production script (switchable 12m/6m/3m)")
    parser.add_argument("--date", default=None, help="Target date YYYY-MM-DD (default: latest eod_prices date)")
    parser.add_argument("--horizon", choices=["12m", "6m", "3m"], default="12m", help="Horizon preset (default: 12m)")
    parser.add_argument("--incremental-ck", action="store_true", help="Incrementally refresh ClickHouse raw cache")
    parser.add_argument("--allow-ck-deriv", action="store_true", help="Fetch missing single-date eod_deriv from ClickHouse")
    parser.add_argument("--model-name", default=None, help="Override bundle filename without .joblib")
    args = parser.parse_args()

    out_df, _, stats = score_single_day(
        target_date=args.date,
        incremental_ck=args.incremental_ck,
        allow_ck_deriv=args.allow_ck_deriv,
        horizon=args.horizon,
        model_name=args.model_name,
    )
    print(f"\n=== Daily ST Risk Summary ({stats['asof_date']}, horizon={stats['horizon']}, {stats['elapsed_sec']}s) ===")
    print(
        f"Stocks={stats['n_stocks']} | NaN={stats['n_nan_probs']} | Top5%={stats['n_top5']} | "
        f"ML_Trigger({stats['trigger_mode']})={stats['n_ml_trigger']} | "
        f"Blacklist={stats['n_blacklist']} | DivWarn(R6)={stats['n_div_warning']} | "
        f"Drift Thermometer(vs simple Top5% overlap)={stats['drift_top5_overlap_cnt']}/{stats['n_top5']} ({stats['drift_top5_overlap_pct']}%)"
    )
    print("\nTop-10 highest risk stocks:")
    print(
        out_df[["S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME", "prob_st_12m", "rule_flags", "top_risk_reasons"]]
        .head(10)
        .to_string(index=False)
    )
