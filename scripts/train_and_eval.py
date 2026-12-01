"""Train & evaluate converged st_risk_final (35 features, 2-model ensemble) with strict embargo OOS."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from st_risk.config import FINAL_FEATURES, METRIC_DIR, OUTPUT_DIR, PRED_DIR, get_horizon_config  # noqa: E402
from st_risk.data_loader import load_local_raw  # noqa: E402
from st_risk.evaluator import (  # noqa: E402
    decile_calibration_table,
    evaluate_predictions,
    stock_cluster_bootstrap_metrics,
    track_recall_diagnostics,
)
from st_risk.feature_builder import (  # noqa: E402
    build_feature_matrix,
    build_single_date_features,
    compute_days_to_apr30,
    prepare_feature_context,
)
from st_risk.label_builder import build_monthly_panel_labels  # noqa: E402
from st_risk.model import (  # noqa: E402
    HORIZON_FOLDS,
    assert_fold_embargo,
    save_bundle,
    train_final_bundle,
)
from st_risk.simple_score import compute_simple_st_score  # noqa: E402

logger = logging.getLogger(__name__)
PANEL_PATH = OUTPUT_DIR / "panel_final_v1.parquet"


def _attach_industry(df: pd.DataFrame, citics_ind: pd.DataFrame) -> pd.DataFrame:
    cit = citics_ind.copy()
    cit["START_DATE"] = pd.to_datetime(cit["START_DATE"])
    cit["END_DATE"] = pd.to_datetime(cit["END_DATE"])
    out_parts = []
    for dt, grp in df.groupby("asof_date", sort=True):
        ts = pd.Timestamp(dt)
        cday = cit[(cit["START_DATE"] <= ts) & (cit["END_DATE"] >= ts)].drop_duplicates("S_INFO_WINDCODE")
        m = grp.merge(
            cday[["S_INFO_WINDCODE", "CITICS_IND_NAME_L1"]].rename(columns={"CITICS_IND_NAME_L1": "industry_l1"}),
            on="S_INFO_WINDCODE",
            how="left",
        )
        m["industry_l1"] = m["industry_l1"].fillna("未知")
        out_parts.append(m)
    return pd.concat(out_parts, ignore_index=True)


def _verify_train_inference_parity(panel: pd.DataFrame, raw: dict[str, pd.DataFrame]) -> dict:
    """Assert 100% numeric parity between batch build_feature_matrix and single-date inference path."""
    target_ts = pd.Timestamp(panel["asof_date"].max())
    sub_lbl = panel[panel["asof_date"] == target_ts][
        ["asof_date", "S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME", "S_INFO_LISTDATE", "S_INFO_DELISTDATE", "is_suspended"]
    ].copy()
    batch_df = build_feature_matrix(sub_lbl, raw).sort_values("S_INFO_WINDCODE").reset_index(drop=True)
    ctx = prepare_feature_context(raw, [target_ts], lookback_px_days=240)
    single_df = build_single_date_features(target_ts, sub_lbl, ctx).sort_values("S_INFO_WINDCODE").reset_index(drop=True)

    check_cols = (
        FINAL_FEATURES
        + ["days_to_apr30", "R1_FIN_COMBO", "R2_NEG_EQUITY", "R3_CONSEC_3Y_LOSS", "R4_LIAN_DIAOCHA", "R5_PRICE_MV_REDLINE", "R6_DIVIDEND_RISK"]
    )
    if "days_to_apr30" not in batch_df.columns:
        check_cols = [c for c in check_cols if c != "days_to_apr30"]
    max_diff = 0.0
    max_col = ""
    for c in check_cols:
        a = pd.to_numeric(batch_df[c], errors="coerce").to_numpy(dtype="float64")
        b = pd.to_numeric(single_df[c], errors="coerce").to_numpy(dtype="float64")
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN pattern mismatch on {c}"
        both = np.isfinite(a)
        d = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        if d > max_diff:
            max_diff = d
            max_col = c
    assert max_diff < 1e-9, f"Train/inference parity drift on {max_col}: {max_diff}"
    res = {
        "asof_date": target_ts.strftime("%Y-%m-%d"),
        "n_stocks": int(len(batch_df)),
        "checked_cols": len(check_cols),
        "max_abs_diff": max_diff,
        "max_diff_col": max_col,
    }
    logger.info("Parity self-check PASSED: %s", res)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate st_risk_final model.")
    parser.add_argument("--horizon", choices=["12m", "6m", "3m"], default="12m", help="Prediction horizon preset (default: 12m).")
    parser.add_argument("--rebuild-panel", action="store_true", help="Rebuild panel_final_v1.parquet from raw tables.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Stock-cluster bootstrap replications.")
    args = parser.parse_args()

    hcfg = get_horizon_config(args.horizon)
    feat_cols = list(hcfg.feature_cols)
    folds = HORIZON_FOLDS[hcfg.name]

    t0 = time.time()
    raw, _ = load_local_raw(allow_ck_deriv=False)

    if PANEL_PATH.exists() and not args.rebuild_panel:
        panel = pd.read_parquet(PANEL_PATH)
        panel["asof_date"] = pd.to_datetime(panel["asof_date"])
        panel["label_end_date"] = pd.to_datetime(panel["label_end_date"])
        logger.info("Loaded cached panel: %s (%d rows x %d cols)", PANEL_PATH, len(panel), panel.shape[1])
    else:
        lbl = build_monthly_panel_labels(
            eod_deriv=raw["eod_deriv"],
            eod_prices=raw["eod_prices"],
            ashare_desc=raw["ashare_desc"],
            ashare_st=raw["ashare_st"],
        )
        panel = build_feature_matrix(lbl, raw)
        panel = _attach_industry(panel, raw["citics_ind"])
        panel.to_parquet(PANEL_PATH, index=False)
        logger.info("Saved panel -> %s (%d rows x %d cols)", PANEL_PATH, len(panel), panel.shape[1])

    if hcfg.use_calendar_feature and "days_to_apr30" not in panel.columns:
        panel["days_to_apr30"] = pd.to_datetime(panel["asof_date"]).map(compute_days_to_apr30)

    if hcfg.name != "12m":
        max_obs_dt = pd.to_datetime(raw["eod_prices"]["TRADE_DT"]).max()
        panel = panel.copy()
        panel["first_event_dt"] = pd.to_datetime(panel["first_event_dt"], errors="coerce")
        days_to_ev = (panel["first_event_dt"] - panel["asof_date"]).dt.days
        panel["y_any"] = (days_to_ev.notna() & (days_to_ev >= 1) & (days_to_ev <= hcfg.horizon_days)).astype("int8")
        panel["label_end_date"] = panel["asof_date"] + pd.Timedelta(days=hcfg.horizon_days)
        panel["label_complete"] = panel["label_end_date"] <= max_obs_dt

    parity_res = _verify_train_inference_parity(panel, raw)

    # Walk-forward strict embargo OOS evaluation
    oos_parts = []
    fold_metrics = []
    for fold in folds:
        tr_mask = (panel["asof_date"] <= pd.Timestamp(fold.train_end)) & (panel["label_complete"])
        te_mask = (panel["asof_date"] >= pd.Timestamp(fold.test_start)) & (panel["asof_date"] <= pd.Timestamp(fold.test_end))
        if fold.require_complete:
            te_mask = te_mask & (panel["label_complete"])
        train_df = panel[tr_mask].copy()
        test_df = panel[te_mask].copy()
        assert_fold_embargo(train_df, test_df, fold.name, embargo_days=hcfg.embargo_days)

        bundle = train_final_bundle(
            train_df,
            feature_cols=feat_cols,
            model_version=hcfg.model_version,
            horizon=hcfg.name,
            horizon_days=hcfg.horizon_days,
            trigger_mode=hcfg.trigger_mode,
            prob_threshold=hcfg.prob_threshold,
        )
        scored = bundle.score_cross_section(test_df)
        scored["fold"] = fold.name
        oos_parts.append(scored)

        for cname, scol in [(hcfg.tag, "prob_st_12m"), ("lgb_unified", "prob_lgb"), ("logreg_l2", "prob_logreg")]:
            m = evaluate_predictions(scored, scol, target_col="y_any")
            m["model"] = cname
            m["fold"] = fold.name
            fold_metrics.append(m)

    oos_all = pd.concat(oos_parts, ignore_index=True).sort_values(["asof_date", "S_INFO_WINDCODE"]).reset_index(drop=True)
    oos_all = compute_simple_st_score(oos_all)

    # Pooled Fold1+2 metrics
    f12 = oos_all[oos_all["fold"].isin(["Fold1_2024_OOS", "Fold2_2025_OOS"])]
    for cname, scol in [(hcfg.tag, "prob_st_12m"), ("lgb_unified", "prob_lgb"), ("logreg_l2", "prob_logreg"), ("simple_5dim", "simple_risk_score")]:
        m = evaluate_predictions(f12, scol, target_col="y_any")
        m["model"] = cname
        m["fold"] = "Fold1_plus_2"
        fold_metrics.append(m)

    # Optional comparison against legacy v4 99-feature OOS scores if present
    legacy_v4_path = ROOT.parent / "股票风险建模" / "outputs" / "predictions" / "oos_monthly_scores_v4.parquet"
    compare_cols = ["prob_st_12m", "simple_risk_score"]
    pairs = [("prob_st_12m", "simple_risk_score")]
    eval_df = oos_all.copy()
    if hcfg.name == "12m" and legacy_v4_path.exists():
        v4 = pd.read_parquet(legacy_v4_path)[["asof_date", "S_INFO_WINDCODE", "prob_st_12m"]].rename(
            columns={"prob_st_12m": "prob_legacy_v4"}
        )
        v4["asof_date"] = pd.to_datetime(v4["asof_date"])
        eval_df = eval_df.merge(v4, on=["asof_date", "S_INFO_WINDCODE"], how="inner")
        compare_cols.append("prob_legacy_v4")
        pairs.append(("prob_st_12m", "prob_legacy_v4"))

    boot_res = {}
    for fname, sub in [
        ("Fold1_2024_OOS", eval_df[eval_df["fold"] == "Fold1_2024_OOS"]),
        ("Fold2_2025_OOS", eval_df[eval_df["fold"] == "Fold2_2025_OOS"]),
        ("Fold1_plus_2", eval_df[eval_df["fold"].isin(["Fold1_2024_OOS", "Fold2_2025_OOS"])]),
        ("Fold3_2026_H1_YTD", eval_df[eval_df["fold"] == "Fold3_2026_H1_YTD"]),
    ]:
        boot_res[fname] = stock_cluster_bootstrap_metrics(
            sub, compare_cols, target_col="y_any", n_boot=args.n_boot, seed=42, pairs=pairs
        )

    cal_df = decile_calibration_table(f12, "prob_st_12m", target_col="y_any")
    diag_df = track_recall_diagnostics(f12, "prob_st_12m", target_col="y_any")

    # Export OOS scores & tables
    oos_cols = [
        "asof_date", "fold", "horizon", "S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME", "industry_l1",
        "is_suspended", "prob_st_12m", "prob_lgb", "prob_logreg", "risk_rank_pct",
        "is_top5", "is_ml_trigger", "is_top10_warning", "is_blacklist", "is_div_warning", "rule_hit_count", "rule_flags", "top_risk_reasons",
        "simple_risk_score", "simple_rank_pct", "y_any", "y_fin_audit", "y_compliance", "label_complete",
        "first_event_dt", "first_event_type", "first_event_tags",
    ]
    oos_path = PRED_DIR / f"oos_monthly_scores_{hcfg.tag}.parquet"
    oos_all[oos_cols].to_parquet(oos_path, index=False)
    cal_df.to_csv(METRIC_DIR / f"{hcfg.tag}_decile_calibration.csv", index=False)
    diag_df.to_csv(METRIC_DIR / f"{hcfg.tag}_track_diagnostics.csv", index=False)

    # Train final production bundle on all label_complete samples
    prod_train = panel[panel["label_complete"]].copy()
    prod_bundle = train_final_bundle(
        prod_train,
        feature_cols=feat_cols,
        model_version=hcfg.model_version,
        horizon=hcfg.name,
        horizon_days=hcfg.horizon_days,
        trigger_mode=hcfg.trigger_mode,
        prob_threshold=hcfg.prob_threshold,
    )
    model_path = save_bundle(prod_bundle, hcfg.model_version)

    # Feature gain summary from final production LGBM
    gains = prod_bundle.lgb_unified.model_.booster_.feature_importance(importance_type="gain")
    gain_pct = gains / np.maximum(gains.sum(), 1e-12) * 100.0
    feat_imp = [
        {"feature": f, "gain_pct": round(float(g), 2)}
        for f, g in sorted(zip(feat_cols, gain_pct), key=lambda x: x[1], reverse=True)
    ]

    payload = {
        "model_version": hcfg.model_version,
        "horizon": hcfg.name,
        "horizon_days": hcfg.horizon_days,
        "embargo_days": hcfg.embargo_days,
        "trigger_mode": hcfg.trigger_mode,
        "prob_threshold": hcfg.prob_threshold,
        "feature_count": len(feat_cols),
        "features": feat_cols,
        "prod_train_rows": int(len(prod_train)),
        "prod_train_pos": int(prod_train["y_any"].sum()),
        "prod_train_start": prod_train["asof_date"].min().strftime("%Y-%m-%d"),
        "prod_train_end": prod_train["asof_date"].max().strftime("%Y-%m-%d"),
        "parity_check": parity_res,
        "fold_metrics": fold_metrics,
        "oos_cluster_bootstrap": boot_res,
        "decile_calibration_f12": cal_df.round(4).to_dict("records"),
        "track_diagnostics_f12": diag_df.round(4).to_dict("records"),
        "feature_importance_gain_pct": feat_imp,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    eval_path = METRIC_DIR / f"{hcfg.tag}_oos_eval.json"
    eval_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== Fold OOS Metrics ({hcfg.model_version}, horizon={hcfg.name}) ===")
    mdf = pd.DataFrame(fold_metrics)
    print(mdf[["fold", "model", "n", "pos", "recall_5pct_cs_mean", "recall_10pct_cs_mean", "pr_auc", "roc_auc", "brier"]].round(4).to_string(index=False))
    print("\n=== Fold1+2 Stock-Cluster Bootstrap ===")
    for k, v in boot_res["Fold1_plus_2"]["models"].items():
        print(f"  {k:18s}: Rec@5%={v['recall_5pct']['point']*100:.2f}% [{v['recall_5pct']['ci_low']*100:.2f}%, {v['recall_5pct']['ci_high']*100:.2f}%] | PR={v['pr_auc']['point']:.4f} | AUC={v['roc_auc']['point']:.4f}")
    for pk, pv in boot_res["Fold1_plus_2"]["paired_diffs"].items():
        print(f"  DIFF {pk}: dRec@5%={pv['recall_5pct']['point']*100:+.2f}pp p={pv['recall_5pct']['p_val']:.4f} | dPR={pv['pr_auc']['point']:+.4f} p={pv['pr_auc']['p_val']:.4f}")
    print(f"\nSaved model -> {model_path}")
    print(f"Saved OOS eval -> {eval_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
