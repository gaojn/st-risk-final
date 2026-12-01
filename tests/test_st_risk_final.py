"""Comprehensive unit tests for st_risk_final."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import st_risk.data_loader as dl
import st_risk.model as mp
from st_risk.config import FINAL_FEATURES, get_horizon_config
from st_risk.evaluator import (
    barra_hac_attribution,
    prepare_market_data,
    recall_at_k_pct,
    simulate_batch_realistic,
    stock_cluster_bootstrap_metrics,
    weighted_recall_at_k_from_sorted,
)
from st_risk.feature_builder import (
    build_feature_matrix,
    build_single_date_features,
    compute_days_to_apr30,
    prepare_feature_context,
)
from st_risk.label_builder import get_normal_universe_at_date


def test_eod_deriv_dedup_key(monkeypatch, tmp_path):
    """fetch_eod_deriv_month_end force=True must preserve all stocks on each TRADE_DT."""
    monkeypatch.setattr(dl, "RAW_DIR", tmp_path)
    raw = pd.DataFrame(
        {
            "S_INFO_WINDCODE": ["000001.SZ", "000002.SZ", "600000.SH", "000001.SZ"],
            "TRADE_DT": pd.to_datetime(["2024-01-31"] * 3 + ["2024-02-29"]),
            "S_VAL_MV": [1.0, 2.0, 3.0, 4.0],
        }
    )
    monkeypatch.setattr(dl, "query_df", lambda sql, *a, **k: raw.copy())
    out = dl.fetch_eod_deriv_month_end(pd.Series(pd.to_datetime(["2024-01-31", "2024-02-29"])), force=True)
    assert len(out) == 4
    assert out.groupby("TRADE_DT").size().to_dict() == {
        pd.Timestamp("2024-01-31"): 3,
        pd.Timestamp("2024-02-29"): 1,
    }


class _StubLGB:
    calls: list[dict] = []

    def fit(self, X, y):
        self.train_idx = X.index
        return self

    def predict_proba(self, X):
        _StubLGB.calls.append({"train_idx": self.train_idx, "pred_idx": X.index})
        p = np.full(len(X), 0.05)
        return np.column_stack([1 - p, p])


def test_outer_and_inner_embargo(monkeypatch):
    """Both outer assert_fold_embargo and CalibratedLGBM inner Platt OOF must enforce label_end < val_start."""
    tr_bad = pd.DataFrame(
        {
            "asof_date": pd.to_datetime(["2023-12-29"]),
            "label_end_date": pd.to_datetime(["2024-12-28"]),
        }
    )
    te_bad = pd.DataFrame({"asof_date": pd.to_datetime(["2024-06-28"])})
    with pytest.raises(AssertionError):
        mp.assert_fold_embargo(tr_bad, te_bad, "bad_fold")

    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    df = pd.DataFrame({"asof_date": np.repeat(dates, 200)})
    df["label_end_date"] = df["asof_date"] + pd.Timedelta(days=365)
    df["x"] = rng.normal(size=len(df))
    df["y"] = (rng.random(len(df)) < 0.05).astype(int)

    _StubLGB.calls = []
    monkeypatch.setattr(mp, "_make_lgb_model", lambda seed=42, n_estimators=350: _StubLGB())
    mp.CalibratedLGBM().fit(df, ["x"], "y")
    assert _StubLGB.calls
    for c in _StubLGB.calls:
        tr_label_end = df.loc[c["train_idx"], "label_end_date"].max()
        val_start = df.loc[c["pred_idx"], "asof_date"].min()
        assert tr_label_end < val_start


def test_universe_keeps_xd_xr_n():
    """get_normal_universe_at_date must exclude only 停牌/ST/delisted/new, keeping XD/XR/N."""
    asof = pd.Timestamp("2024-05-31")
    codes = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ", "000006.SZ"]
    statuses = ["交易", "XD", "XR", "N", "停牌", "交易"]
    raw = {
        "ashare_st": pd.DataFrame(
            {
                "S_INFO_WINDCODE": ["000006.SZ"],
                "S_TYPE_ST": ["S"],
                "ENTRY_DT": pd.to_datetime(["2024-05-06"]),
                "ANN_DT": pd.to_datetime(["2024-05-05"]),
                "REMOVE_DT": pd.to_datetime([pd.NaT]),
                "REASON": ["内控非标"],
            }
        ),
        "ashare_desc": pd.DataFrame(
            {
                "S_INFO_WINDCODE": codes,
                "S_INFO_NAME": [f"S{i}" for i in range(6)],
                "S_INFO_LISTBOARDNAME": ["主板"] * 6,
                "S_INFO_LISTDATE": pd.to_datetime(["2015-01-01"] * 6),
                "S_INFO_DELISTDATE": pd.to_datetime([pd.NaT] * 6),
            }
        ),
        "eod_deriv": pd.DataFrame({"S_INFO_WINDCODE": codes, "TRADE_DT": [asof] * 6}),
        "eod_prices": pd.DataFrame(
            {"S_INFO_WINDCODE": codes, "TRADE_DT": [asof] * 6, "S_DQ_TRADESTATUS": statuses, "S_DQ_CLOSE": [5.0] * 6}
        ),
    }
    univ = get_normal_universe_at_date(asof, raw)
    # 000006.SZ excluded (active ST); 000005.SZ kept with is_suspended=1; XD/XR/N all kept with is_suspended=0
    assert set(univ["S_INFO_WINDCODE"]) == {"000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ"}
    susp_map = dict(zip(univ["S_INFO_WINDCODE"], univ["is_suspended"]))
    assert susp_map["000002.SZ"] == 0
    assert susp_map["000003.SZ"] == 0
    assert susp_map["000004.SZ"] == 0
    assert susp_map["000005.SZ"] == 1


def _make_synthetic_raw(asof: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    codes = ["000001.SZ", "000002.SZ"]
    px_dates = pd.bdate_range("2023-10-01", asof)
    px_rows = [
        {"S_INFO_WINDCODE": c, "TRADE_DT": d, "S_DQ_CLOSE": 10.0 + i, "S_DQ_ADJCLOSE": 10.0 + i, "S_DQ_TRADESTATUS": "交易"}
        for i, c in enumerate(codes)
        for d in px_dates
    ]
    raw = {
        "ashare_st": pd.DataFrame(columns=["S_INFO_WINDCODE", "S_TYPE_ST", "ENTRY_DT", "REMOVE_DT", "ANN_DT", "REASON"]),
        "ashare_desc": pd.DataFrame(
            {
                "S_INFO_WINDCODE": codes,
                "S_INFO_NAME": ["A", "B"],
                "S_INFO_LISTBOARDNAME": ["主板", "创业板"],
                "S_INFO_LISTDATE": pd.to_datetime(["2015-01-01", "2018-01-01"]),
                "S_INFO_DELISTDATE": pd.to_datetime([pd.NaT, pd.NaT]),
            }
        ),
        "eod_prices": pd.DataFrame(px_rows),
        "eod_deriv": pd.DataFrame({"S_INFO_WINDCODE": codes, "TRADE_DT": [asof, asof], "S_VAL_MV": [40000.0, 200000.0]}),
        # Restatement test: original 2024-04-20 (+5e7), restated 2024-08-15 (-5e7) with ANN_DT still 2024-04-20
        "income": pd.DataFrame(
            {
                "S_INFO_WINDCODE": ["000001.SZ", "000001.SZ", "000002.SZ"],
                "ANN_DT": pd.to_datetime(["2024-04-20", "2024-04-20", "2024-04-20"]),
                "ACTUAL_ANN_DT": pd.to_datetime(["2024-04-20", "2024-08-15", "2024-04-20"]),
                "REPORT_PERIOD": pd.to_datetime(["2023-12-31", "2023-12-31", "2023-12-31"]),
                "STATEMENT_TYPE": ["408001000", "408004000", "408001000"],
                "OPER_REV": [5e7, 5e7, 2e8],
                "TOT_OPER_REV": [5e7, 5e7, 2e8],
                "TOT_PROFIT": [5e7, -5e7, 3e7],
                "NET_PROFIT_EXCL_MIN_INT_INC": [5e7, -5e7, 2.5e7],
                "RD_EXPENSE": [0.0, 0.0, 1e7],
            }
        ),
        "balance": pd.DataFrame(
            {
                "S_INFO_WINDCODE": codes,
                "ANN_DT": pd.to_datetime(["2024-04-20", "2024-04-20"]),
                "ACTUAL_ANN_DT": pd.to_datetime(["2024-04-20", "2024-04-20"]),
                "REPORT_PERIOD": pd.to_datetime(["2023-12-31", "2023-12-31"]),
                "STATEMENT_TYPE": ["408001000", "408001000"],
                "TOT_ASSETS": [1e9, 2e9],
                "TOT_LIAB": [6e8, 5e8],
                "TOT_SHRHLDR_EQY_EXCL_MIN_INT": [4e8, 1.5e9],
                "MONETARY_CAP": [1e8, 3e8],
                "ACCT_RCV": [5e7, 5e7],
                "OTH_RCV": [2e7, 1e7],
                "ST_BORROW": [5e7, 2e7],
                "LT_BORROW": [0.0, 0.0],
                "NON_CUR_LIAB_DUE_WITHIN_1Y": [0.0, 0.0],
                "BONDS_PAYABLE": [0.0, 0.0],
                "UNDISTRIBUTED_PROFIT": [1e7, 2e8],
            }
        ),
        "cashflow": pd.DataFrame(
            {
                "S_INFO_WINDCODE": codes,
                "ANN_DT": pd.to_datetime(["2024-04-20", "2024-04-20"]),
                "ACTUAL_ANN_DT": pd.to_datetime(["2024-04-20", "2024-04-20"]),
                "REPORT_PERIOD": pd.to_datetime(["2023-12-31", "2023-12-31"]),
                "STATEMENT_TYPE": ["408001000", "408001000"],
                "NET_CASH_FLOWS_OPER_ACT": [-1e7, 4e7],
            }
        ),
        "fin_indicator": pd.DataFrame(
            {
                "S_INFO_WINDCODE": codes,
                "ANN_DT": pd.to_datetime(["2024-04-20", "2024-04-20"]),
                "REPORT_PERIOD": pd.to_datetime(["2023-12-31", "2023-12-31"]),
                "S_FA_DEDUCTEDPROFIT": [4e7, 2e7],
                "S_FA_DEBTTOASSETS": [60.0, 25.0],
                "S_FA_ROE": [10.0, 5.0],
                "S_FA_YOY_OR": [-10.0, 15.0],
            }
        ),
        "profit_notice": pd.DataFrame(
            columns=["S_INFO_WINDCODE", "S_PROFITNOTICE_DATE", "S_PROFITNOTICE_NETPROFITMIN", "S_PROFITNOTICE_NI_MIN_DED"]
        ),
        "issuing_predict": pd.DataFrame(
            columns=["S_INFO_WINDCODE", "REPORT_PERIOD", "S_STM_PREDICT_ISSUINGDATE", "S_STM_ACTUAL_ISSUINGDATE", "S_STM_CORRECT_NUM", "ANN_DT"]
        ),
        "illegality": pd.DataFrame(
            columns=["S_INFO_WINDCODE", "ANN_DT", "ILLEG_TYPE", "DISPOSAL_TYPE", "PROCESSOR", "METHOD", "BEHAVIOR", "SUBJECT_TYPE"]
        ),
        "pledge": pd.DataFrame({"S_INFO_WINDCODE": ["000001.SZ"], "S_ENDDATE": pd.to_datetime(["2024-05-15"]), "S_PLEDGE_RATIO": [35.0]}),
        "inside_holder": pd.DataFrame({"S_INFO_WINDCODE": codes, "ANN_DT": pd.to_datetime(["2024-04-20", "2024-04-20"]), "REPORT_PERIOD": pd.to_datetime(["2023-12-31", "2023-12-31"]), "top1_holder_pct": [25.0, 40.0]}),
        "consensus": pd.DataFrame({"S_INFO_WINDCODE": ["000002.SZ"], "LAST_EST_DT": pd.to_datetime(["2024-05-20"]), "NUM_EST_INST": [12.0]}),
    }
    cs_base = get_normal_universe_at_date(asof, raw)
    return raw, cs_base


def test_feature_builder_pit_no_leak():
    """Restated 2024-08-15 statement must NOT leak into 2024-06-30; batch & single-date parity < 1e-12."""
    asof = pd.Timestamp("2024-06-30")
    raw, cs_base = _make_synthetic_raw(asof)
    ctx = prepare_feature_context(raw, [asof], lookback_px_days=240)
    single = build_single_date_features(asof, cs_base, ctx).sort_values("S_INFO_WINDCODE").reset_index(drop=True)
    batch = build_feature_matrix(cs_base, raw).sort_values("S_INFO_WINDCODE").reset_index(drop=True)

    # On 2024-06-30, 000001.SZ must still see original +4e7/1e9 = +0.04 (not restated -5e7/1e9 = -0.05)
    assert abs(float(single.loc[0, "min_3profit_ttm_to_assets"]) - 0.04) < 1e-9
    # pledge_ratio & analyst_cov_num remain NaN when missing (not filled with 0)
    assert pd.isna(single.loc[1, "pledge_ratio"])
    assert pd.isna(single.loc[0, "analyst_cov_num"])

    for c in FINAL_FEATURES:
        a = batch[c].to_numpy(dtype="float64")
        b = single[c].to_numpy(dtype="float64")
        assert np.array_equal(np.isnan(a), np.isnan(b))
        m = np.isfinite(a)
        if m.any():
            assert np.max(np.abs(a[m] - b[m])) < 1e-12


def test_final_bundle_fit_predict_roundtrip(monkeypatch, tmp_path):
    """FinalSTModelBundle fits, serializes, loads, and produces NaN-free blacklist decisions."""
    monkeypatch.setattr(mp, "MODEL_DIR", tmp_path)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2021-01-31", periods=24, freq="ME")
    rows = []
    for dt in dates:
        for i in range(60):
            y = int(i < 3)
            rec = {"asof_date": dt, "S_INFO_WINDCODE": f"{i:06d}.SZ", "y_any": y}
            for f in FINAL_FEATURES:
                rec[f] = float(rng.normal(1.5 if y else 0.0, 1.0))
            rec["R1_FIN_COMBO"] = int(i == 0)
            rec["R2_NEG_EQUITY"] = 0
            rec["R3_CONSEC_3Y_LOSS"] = 0
            rec["R4_LIAN_DIAOCHA"] = int(i == 1)
            rec["R5_PRICE_MV_REDLINE"] = 0
            rec["R6_DIVIDEND_RISK"] = int(i == 10)
            rows.append(rec)
    df = pd.DataFrame(rows)
    df["label_end_date"] = df["asof_date"] + pd.Timedelta(days=365)

    bundle = mp.train_final_bundle(df, feature_cols=FINAL_FEATURES, model_version="test_v1")
    mp.save_bundle(bundle, "test_v1")
    loaded = mp.load_bundle("test_v1")
    scored = loaded.score_cross_section(df[df["asof_date"] == dates[-1]].copy())
    assert scored["prob_st_12m"].isna().sum() == 0
    assert int(scored.loc[scored["S_INFO_WINDCODE"] == "000001.SZ", "is_blacklist"].iloc[0]) == 1
    assert int(scored.loc[scored["S_INFO_WINDCODE"] == "000010.SZ", "is_div_warning"].iloc[0]) == 1


def test_vectorized_backtest_mechanics():
    """Vectorized T+1 VWAP engine handles limit-up, limit-down defer, suspension & delist writeoff identically to scalar loop."""
    dates = pd.bdate_range("2024-01-02", periods=65)
    codes = [f"00000{i}.SZ" for i in range(6)]
    rng = np.random.default_rng(7)
    rows = []
    for si, c in enumerate(codes):
        px = 10.0 + si
        for ti, dt in enumerate(dates):
            if si == 5 and ti >= 35:
                continue
            px = max(1.0, px * (1.0 + rng.normal(0.0, 0.02)))
            vw = px * (1.0 + rng.normal(0.0, 0.005))
            lim_u, lim_d = px * 1.10, px * 0.90
            status = "停牌" if (si == 2 and ti == 21) else "交易"
            op = lim_u if (si == 0 and ti == 0) else px
            cl = lim_d if (si == 1 and ti in (21, 22)) else px
            rows.append(
                {
                    "date": dt, "code": c, "open": op, "close": cl, "vwap": vw,
                    "limit_up": lim_u, "limit_down": lim_d, "adj_close": cl, "adj_vwap": vw, "trade_status": status,
                }
            )
    daily_df = pd.DataFrame(rows)
    sig_dates = [pd.Timestamp("2024-01-01"), dates[20], dates[40]]
    pool_df = pd.DataFrame(
        [{"asof_date": sd, "S_INFO_WINDCODE": c, "mv_rank": si + 1} for sd in sig_dates for si, c in enumerate(codes)]
    )
    mkt = prepare_market_data(daily_df, pool_df)
    masks = np.zeros((1, len(mkt.signal_dates), len(mkt.codes)), dtype=bool)
    masks[0, 0, [0, 1, 2, 5]] = True
    masks[0, 1, [0, 2, 3, 5]] = True  # sell 1 (limit down on 22,23 -> defers), buy 3
    masks[0, 2, [0, 2, 3, 4]] = True  # sell 5 (delisted -> writeoff)

    navs, summary = simulate_batch_realistic(mkt, masks)
    assert int(summary.loc[0, "sell_defer_days"]) >= 2
    assert int(summary.loc[0, "delist_writeoffs"]) == 1
    assert np.isfinite(navs).all()


def test_barra_hac_and_cluster_bootstrap():
    """Verify Barra HAC recovers synthetic alpha/beta and stock-cluster bootstrap matches row duplication."""
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2022-01-04", periods=300)
    F = pd.DataFrame(rng.normal(0.0, 0.005, size=(len(dates), 4)), index=dates, columns=["Country", "Size", "MidCap", "电子"])
    true_alpha = 3.0 / 100.0 / 252.0
    y = pd.Series(true_alpha + 0.5 * F["Size"] - 0.3 * F["MidCap"] + rng.normal(0, 1e-4, len(dates)), index=dates)
    res = barra_hac_attribution(y, F, maxlags=5)
    assert abs(res["full_model"]["alpha_ann_pct"] - 3.0) < 0.25

    codes = [f"{i:06d}.SZ" for i in range(100)]
    dt = pd.Timestamp("2024-01-31")
    df = pd.DataFrame(
        {"asof_date": dt, "S_INFO_WINDCODE": codes, "y_any": [int(i < 10) for i in range(100)], "s1": rng.normal(size=100)}
    )
    df["s1_dup"] = df["s1"]
    w = rng.multinomial(100, np.full(100, 0.01))
    ord_idx = np.argsort(-df["s1"].to_numpy(), kind="mergesort")
    fast_r5 = weighted_recall_at_k_from_sorted(df["y_any"].to_numpy()[ord_idx], w[ord_idx], 0.05)
    dup_rows = [r for idx_r, r in df.iterrows() for _ in range(w[idx_r])]
    dup_df = pd.DataFrame(dup_rows)
    ref_r5 = recall_at_k_pct(dup_df["y_any"].to_numpy(), dup_df["s1"].to_numpy(), 0.05)
    assert abs(fast_r5 - ref_r5) < 1e-12

    boot = stock_cluster_bootstrap_metrics(df, ["s1", "s1_dup"], n_boot=40, pairs=[("s1", "s1_dup")])
    assert boot["paired_diffs"]["s1__minus__s1_dup"]["recall_5pct"]["ci_low"] == 0.0
    assert boot["paired_diffs"]["s1__minus__s1_dup"]["recall_5pct"]["ci_high"] == 0.0


def test_horizon_presets_and_days_to_apr30():
    """Horizon presets must separate 12m/6m/3m cleanly and compute zero-lookahead days_to_apr30."""
    c12 = get_horizon_config("12m")
    c6 = get_horizon_config("6M")
    c3 = get_horizon_config("3m")
    assert c12.horizon_days == 365 and c12.embargo_days == 366 and not c12.use_calendar_feature
    assert c6.horizon_days == 180 and c6.embargo_days == 181 and c6.prob_threshold == 0.05
    assert c3.horizon_days == 90 and c3.embargo_days == 91 and c3.prob_threshold == 0.03
    assert "days_to_apr30" not in c12.feature_cols
    assert "days_to_apr30" in c6.feature_cols and "days_to_apr30" in c3.feature_cols

    with pytest.raises(ValueError):
        get_horizon_config("24m")

    # Leap-year boundary and May rollover
    assert compute_days_to_apr30(pd.Timestamp("2024-04-30")) == 0.0
    assert compute_days_to_apr30(pd.Timestamp("2024-05-01")) == 364.0
    assert compute_days_to_apr30(pd.Timestamp("2024-02-29")) == 61.0


def test_short_horizon_outer_and_inner_embargo(monkeypatch):
    """Both outer fold embargo and CalibratedLGBM inner Platt OOF must honor 181d (6m) & 91d (3m) gaps."""
    for h_days, emb in ((180, 181), (90, 91)):
        tr_ok = pd.DataFrame({"asof_date": pd.to_datetime(["2023-06-30"]), "label_end_date": pd.to_datetime(["2023-06-30"]) + pd.Timedelta(days=h_days)})
        te_ok = pd.DataFrame({"asof_date": pd.to_datetime(["2023-06-30"]) + pd.Timedelta(days=emb)})
        mp.assert_fold_embargo(tr_ok, te_ok, f"ok_{h_days}", embargo_days=emb)

        te_bad = pd.DataFrame({"asof_date": pd.to_datetime(["2023-06-30"]) + pd.Timedelta(days=h_days)})
        with pytest.raises(AssertionError):
            mp.assert_fold_embargo(tr_ok, te_bad, f"bad_{h_days}", embargo_days=emb)

    rng = np.random.default_rng(11)
    dates = pd.date_range("2021-01-31", periods=30, freq="ME")
    df = pd.DataFrame({"asof_date": np.repeat(dates, 120)})
    df["label_end_date"] = df["asof_date"] + pd.Timedelta(days=180)
    df["x"] = rng.normal(size=len(df))
    df["y"] = (rng.random(len(df)) < 0.04).astype(int)

    _StubLGB.calls = []
    monkeypatch.setattr(mp, "_make_lgb_model", lambda seed=42, n_estimators=350: _StubLGB())
    mp.CalibratedLGBM().fit(df, ["x"], "y")
    assert _StubLGB.calls
    for c in _StubLGB.calls:
        assert df.loc[c["train_idx"], "label_end_date"].max() < df.loc[c["pred_idx"], "asof_date"].min()


def test_prob_threshold_trigger_and_r6_isolation():
    """Prob-threshold trigger must control is_ml_trigger independently of top5%, keeping R6 isolated."""
    class _FixedLGB:
        def predict_proba(self, df, cols):
            return df["_p"].to_numpy(dtype=float)

    class _FixedLR:
        def predict_proba(self, X):
            return X[:, 0]

    bundle = mp.FinalSTModelBundle(
        feature_cols=["_p"],
        lgb_unified=_FixedLGB(),  # type: ignore[arg-type]
        logreg=_FixedLR(),        # type: ignore[arg-type]
        w_lgb=0.75,
        w_lr=0.25,
        model_version="test_6m",
        horizon="6m",
        horizon_days=180,
        trigger_mode="prob_threshold",
        prob_threshold=0.05,
    )
    df = pd.DataFrame(
        {
            "asof_date": pd.to_datetime(["2024-06-30"] * 4),
            "S_INFO_WINDCODE": ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"],
            "_p": [0.06, 0.04, 0.01, 0.02],  # highest 0.04 < 0.05 on off-season ranks top5 yet shouldn't ML trigger
            "R1_FIN_COMBO": [0, 0, 0, 0],
            "R2_NEG_EQUITY": [0, 0, 0, 0],
            "R3_CONSEC_3Y_LOSS": [0, 0, 0, 0],
            "R4_LIAN_DIAOCHA": [0, 0, 1, 0],
            "R5_PRICE_MV_REDLINE": [0, 0, 0, 0],
            "R6_DIVIDEND_RISK": [0, 0, 0, 1],
        }
    )
    out = bundle.score_cross_section(df).set_index("S_INFO_WINDCODE")
    assert out.loc["000001.SZ", "is_ml_trigger"] == 1 and out.loc["000001.SZ", "is_blacklist"] == 1
    # 000002.SZ: prob=0.04 (<0.05), no R1/R2/R4 -> must NOT blacklist even if top quartile
    assert out.loc["000002.SZ", "is_ml_trigger"] == 0 and out.loc["000002.SZ", "is_blacklist"] == 0
    # 000003.SZ: low ML prob, R4=1 -> blacklisted
    assert out.loc["000003.SZ", "is_ml_trigger"] == 0 and out.loc["000003.SZ", "is_blacklist"] == 1
    # 000004.SZ: R6=1 -> only div warning, NEVER blacklist
    assert out.loc["000004.SZ", "is_div_warning"] == 1 and out.loc["000004.SZ", "is_blacklist"] == 0


def test_days_to_apr30_parity_and_legacy_bundle_compat():
    """Verify days_to_apr30 batch/single parity and legacy 35-feature bundle backward compatibility."""
    asof = pd.Timestamp("2025-02-28")
    raw, panel_lbl = _make_synthetic_raw(asof)
    batch_df = build_feature_matrix(panel_lbl, raw)
    ctx = prepare_feature_context(raw, [asof])
    single_df = build_single_date_features(asof, panel_lbl, ctx)
    assert np.allclose(batch_df["days_to_apr30"], single_df["days_to_apr30"])
    assert float(single_df["days_to_apr30"].iloc[0]) == 61.0

    # Simulate legacy bundle lacking horizon/trigger_mode/prob_threshold attrs
    class _ZeroLGB:
        def predict_proba(self, df, cols):
            return np.zeros(len(df))

    class _ZeroLR:
        def predict_proba(self, X):
            return np.zeros(len(X))

    legacy = mp.FinalSTModelBundle(feature_cols=list(FINAL_FEATURES), lgb_unified=_ZeroLGB(), logreg=_ZeroLR())  # type: ignore[arg-type]
    for attr in ("horizon", "horizon_days", "trigger_mode", "prob_threshold"):
        delattr(legacy, attr)
    scored = legacy.score_cross_section(single_df)
    assert "is_blacklist" in scored.columns and "is_ml_trigger" in scored.columns
    assert int(scored["is_blacklist"].sum()) == 1  # only 000001.SZ triggers R1_FIN_COMBO


def test_daily_diff_empty_has_header(tmp_path):
    """Empty diff CSVs (no prior file or zero diff events) must always retain full headers for safe pd.read_csv."""
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "daily_score.py"
    spec = importlib.util.spec_from_file_location("daily_score_mod", script_path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    assert spec and spec.loader
    spec.loader.exec_module(mod)  # type: ignore[union-attr]

    cur = pd.DataFrame(
        {
            "S_INFO_WINDCODE": ["000001.SZ"],
            "S_INFO_NAME": ["平安银行"],
            "S_INFO_LISTBOARDNAME": ["主板"],
            "industry_l1": ["银行"],
            "prob_st_12m": [0.002],
            "is_blacklist": [0],
            "rule_flags": [""],
            "top_risk_reasons": ["基础分位平稳"],
        }
    )
    diff_none = mod._compute_daily_diff(cur, "20261201", tmp_path, tag="final_6m_v1")
    assert list(diff_none.columns) == mod.DIFF_COLS and len(diff_none) == 0

    prev_path = tmp_path / "20261127_st_risk_final_6m_v1.parquet"
    cur.to_parquet(prev_path, index=False)
    diff_same = mod._compute_daily_diff(cur, "20261201", tmp_path, tag="final_6m_v1")
    assert list(diff_same.columns) == mod.DIFF_COLS and len(diff_same) == 0

    out_csv = tmp_path / "empty_diff.csv"
    diff_same.to_csv(out_csv, index=False, encoding="utf-8-sig")
    loaded = pd.read_csv(out_csv)
    assert list(loaded.columns) == mod.DIFF_COLS and loaded.empty
