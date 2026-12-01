"""ST/*ST event normalization, reason taxonomy, and strict PIT monthly panel labels."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from st_risk.config import HORIZON_DAYS, MIN_LISTED_DAYS, PANEL_START_DATE

logger = logging.getLogger(__name__)

FIN_AUDIT_TAGS = {
    "财务:亏损+低营收(*ST)",
    "财务:净资产为负(*ST)",
    "财务:旧规连亏两年(*ST)",
    "连亏+持续经营不确定(ST)",
    "财报审计非标(*ST)",
    "内控非标/未披露(ST)",
    "未按期披露财报(*ST)",
    "交易类直接退市(T)",
}

COMPLIANCE_TAGS = {
    "财务造假/信披违规(ST/*ST)",
    "资金占用/违规担保(ST)",
    "内控非标/未披露(ST)",
    "经营停滞/账户冻结(ST)",
    "破产重整(*ST)",
}


def extract_reason_tags(reason: str) -> list[str]:
    """Parse Wind REASON text into standardized multi-label risk tags."""
    if not isinstance(reason, str) or not reason.strip():
        return ["其他异常"]
    segs: list[str] = []
    for part in reason.split(" | "):
        segs.extend(part.split(","))
    tags: set[str] = set()
    for seg in segs:
        s = seg.strip()
        if not s or s == "最近一个会计年度经审计":
            continue
        if "内部控制" in s or "内控" in s:
            tags.add("内控非标/未披露(ST)")
        elif "行政处罚" in s or "虚假记载" in s or "重大会计差错" in s or "欺诈发行" in s or "重大违法" in s:
            tags.add("财务造假/信披违规(ST/*ST)")
        elif "占用资金" in s or "违规担保" in s or "对外提供担保" in s or "提供资金" in s:
            tags.add("资金占用/违规担保(ST)")
        elif (
            "持续经营能力存在不确定性" in s
            or ("三个会计年度" in s and "扣除非经常性损益" in s)
            or "最近三年连续亏损" in s
            or "最近三个会计年度的审计结果显示的净利润均为负" in s
            or "四年连续亏损" in s
        ):
            tags.add("连亏+持续经营不确定(ST)")
        elif "营业收入低于" in s or "扣除后的营业收入" in s or "经审计的净利润为负值或者经更正的净利润为负值" in s:
            tags.add("财务:亏损+低营收(*ST)")
        elif "净资产为负" in s or "每股净资产低于股票面值" in s or "股东权益为负" in s or "股东权益低于" in s:
            tags.add("财务:净资产为负(*ST)")
        elif "两个会计年度" in s or "两年连续亏损" in s:
            tags.add("财务:旧规连亏两年(*ST)")
        elif "无法表示意见" in s or "否定意见" in s or "审计报告" in s:
            tags.add("财报审计非标(*ST)")
        elif "重整" in s or "破产" in s or "和解" in s:
            tags.add("破产重整(*ST)")
        elif "银行账" in s or "冻结" in s or "生产经营活动受到严重影响" in s or "董事会无法正常召开" in s:
            tags.add("经营停滞/账户冻结(ST)")
        elif "未在法定期限内披露" in s or "未依法披露定期报告" in s:
            tags.add("未按期披露财报(*ST)")
        elif "分红" in s or "现金分红" in s:
            tags.add("分红不达标(ST)")
        elif "低于股票面值" in s or "低于人民币1元" in s or "市值均低于" in s:
            tags.add("交易类直接退市(T)")
        else:
            tags.add("其他异常")
    return sorted(tags) if tags else ["其他异常"]


def build_st_events(ashare_st: pd.DataFrame, ashare_desc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean ASHAREST into collapsed S/Y cap events plus active intervals for PIT ST status."""
    st = ashare_st.copy()
    st["REASON"] = st["REASON"].fillna("").astype(str)
    st["ENTRY_DT"] = pd.to_datetime(st["ENTRY_DT"], errors="coerce")
    st["REMOVE_DT"] = pd.to_datetime(st["REMOVE_DT"], errors="coerce")
    st["ANN_DT"] = pd.to_datetime(st["ANN_DT"], errors="coerce")

    st = st.sort_values(
        ["S_INFO_WINDCODE", "ENTRY_DT", "S_TYPE_ST", "REASON"],
        ascending=[True, True, True, False],
    )
    st = st.drop_duplicates(subset=["S_INFO_WINDCODE", "S_TYPE_ST", "ENTRY_DT"], keep="first").copy()

    valid_ann = st["ANN_DT"].notna() & (st["ANN_DT"] > pd.Timestamp("1990-01-01"))
    st["EVENT_DT"] = np.where(valid_ann, np.minimum(st["ANN_DT"], st["ENTRY_DT"]), st["ENTRY_DT"])
    st["EVENT_DT"] = pd.to_datetime(st["EVENT_DT"])

    sy = st[st["S_TYPE_ST"].isin(["S", "Y"])].copy()
    desc_sub = ashare_desc[
        ["S_INFO_WINDCODE", "S_INFO_LISTBOARDNAME", "S_INFO_LISTDATE", "S_INFO_DELISTDATE"]
    ].drop_duplicates("S_INFO_WINDCODE")
    sy = sy.merge(desc_sub, on="S_INFO_WINDCODE", how="left")

    def _agg_day(g: pd.DataFrame) -> pd.Series:
        types = sorted(g["S_TYPE_ST"].unique())
        eff_type = "Y+S" if len(types) == 2 else types[0]
        rem = pd.NaT if g["REMOVE_DT"].isna().any() else g["REMOVE_DT"].max()
        reason = " | ".join([r for r in g["REASON"].unique() if r])
        return pd.Series(
            {
                "EFF_TYPE": eff_type,
                "EVENT_DT": g["EVENT_DT"].min(),
                "REMOVE_DT": rem,
                "ANN_DT": g["ANN_DT"].min(),
                "REASON": reason,
                "S_INFO_LISTBOARDNAME": g["S_INFO_LISTBOARDNAME"].iloc[0],
                "S_INFO_LISTDATE": g["S_INFO_LISTDATE"].iloc[0],
                "S_INFO_DELISTDATE": g["S_INFO_DELISTDATE"].iloc[0],
            }
        )

    if sy.empty:
        ev = pd.DataFrame(
            columns=[
                "S_INFO_WINDCODE", "ENTRY_DT", "EFF_TYPE", "EVENT_DT", "REMOVE_DT", "ANN_DT",
                "REASON", "S_INFO_LISTBOARDNAME", "S_INFO_LISTDATE", "S_INFO_DELISTDATE",
            ]
        )
    else:
        ev = (
            sy.groupby(["S_INFO_WINDCODE", "ENTRY_DT"], as_index=False)
            .apply(_agg_day, include_groups=False)
            .reset_index(drop=True)
        )
    ev = ev.sort_values(["S_INFO_WINDCODE", "ENTRY_DT"]).reset_index(drop=True)

    prev_status: list[str] = []
    for _, grp in ev.groupby("S_INFO_WINDCODE", sort=False):
        rows = grp.to_dict("records")
        for i, r in enumerate(rows):
            cur_dt = r["ENTRY_DT"]
            ps = "Normal"
            for j in range(i):
                pr = rows[j]
                rem = pr["REMOVE_DT"]
                if pd.isna(rem) or (cur_dt - rem).days <= 5:
                    ps = "Already_" + pr["EFF_TYPE"]
            prev_status.append(ps)

    ev["PREV_STATUS"] = prev_status
    ev["IS_NEW_CAP"] = ev["PREV_STATUS"] == "Normal"
    ev["ENTRY_DT"] = pd.to_datetime(ev["ENTRY_DT"], errors="coerce")
    ev["YEAR"] = ev["ENTRY_DT"].dt.year
    ev["MONTH"] = ev["ENTRY_DT"].dt.month
    ev["TAGS"] = ev["REASON"].apply(extract_reason_tags)

    t_df = st[st["S_TYPE_ST"] == "T"].merge(desc_sub, on="S_INFO_WINDCODE", how="left")
    first_sy_dt = sy.groupby("S_INFO_WINDCODE")["ENTRY_DT"].min().to_dict()
    invol_mask = ~t_df["REASON"].str.contains("主动撤回|吸收合并|新设合并|主动终止", na=False)
    t_df = t_df[invol_mask].copy()
    t_df["HAD_ST_BEFORE"] = t_df.apply(
        lambda r: (r["S_INFO_WINDCODE"] in first_sy_dt) and (first_sy_dt[r["S_INFO_WINDCODE"]] < r["ENTRY_DT"]),
        axis=1,
    )
    direct_t = t_df[~t_df["HAD_ST_BEFORE"]].copy()
    if not direct_t.empty:
        direct_t["EFF_TYPE"] = "T_DIRECT"
        direct_t["PREV_STATUS"] = "Normal"
        direct_t["IS_NEW_CAP"] = True
        direct_t["YEAR"] = direct_t["ENTRY_DT"].dt.year
        direct_t["MONTH"] = direct_t["ENTRY_DT"].dt.month
        direct_t["TAGS"] = direct_t["REASON"].apply(extract_reason_tags)
        cols = [
            "S_INFO_WINDCODE",
            "ENTRY_DT",
            "EFF_TYPE",
            "EVENT_DT",
            "REMOVE_DT",
            "ANN_DT",
            "REASON",
            "S_INFO_LISTBOARDNAME",
            "S_INFO_LISTDATE",
            "S_INFO_DELISTDATE",
            "PREV_STATUS",
            "IS_NEW_CAP",
            "YEAR",
            "MONTH",
            "TAGS",
        ]
        ev = pd.concat([ev[cols], direct_t[cols]], ignore_index=True)

    ev["IS_FIN_AUDIT"] = ev["TAGS"].apply(lambda ts: any(t in FIN_AUDIT_TAGS for t in ts))
    ev["IS_COMPLIANCE"] = ev["TAGS"].apply(lambda ts: any(t in COMPLIANCE_TAGS for t in ts))
    neither = (~ev["IS_FIN_AUDIT"]) & (~ev["IS_COMPLIANCE"])
    ev.loc[neither & ev["EFF_TYPE"].isin(["Y", "Y+S", "T_DIRECT"]), "IS_FIN_AUDIT"] = True
    ev.loc[neither & (ev["EFF_TYPE"] == "S"), "IS_COMPLIANCE"] = True

    return ev.sort_values(["S_INFO_WINDCODE", "ENTRY_DT"]).reset_index(drop=True), sy


def build_monthly_panel_labels(
    eod_deriv: pd.DataFrame,
    eod_prices: pd.DataFrame,
    ashare_desc: pd.DataFrame,
    ashare_st: pd.DataFrame,
    start_date: str = PANEL_START_DATE,
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Construct normal-stock monthly cross-sectional panel with strict future-12M ST labels."""
    events, sy_intervals = build_st_events(ashare_st, ashare_desc)
    max_st_dt = pd.Timestamp(ashare_st["ANN_DT"].max())
    if pd.isna(max_st_dt):
        max_st_dt = pd.Timestamp(ashare_st["ENTRY_DT"].max())
    logger.info("Max ST observation date for label completeness: %s", max_st_dt.strftime("%Y-%m-%d"))

    sy_map: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for code, grp in sy_intervals.groupby("S_INFO_WINDCODE"):
        sy_map[code] = [
            (r["EVENT_DT"], r["REMOVE_DT"] if pd.notna(r["REMOVE_DT"]) else pd.Timestamp("2099-12-31"))
            for _, r in grp.iterrows()
        ]

    new_ev = events[events["IS_NEW_CAP"]].sort_values(["S_INFO_WINDCODE", "EVENT_DT"])
    ev_map = {code: grp.to_dict("records") for code, grp in new_ev.groupby("S_INFO_WINDCODE")}

    desc = ashare_desc[
        ["S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME", "S_INFO_LISTDATE", "S_INFO_DELISTDATE"]
    ].drop_duplicates("S_INFO_WINDCODE").copy()
    desc["S_INFO_LISTDATE"] = pd.to_datetime(desc["S_INFO_LISTDATE"], errors="coerce")
    desc["S_INFO_DELISTDATE"] = pd.to_datetime(desc["S_INFO_DELISTDATE"], errors="coerce")

    deriv = eod_deriv.copy()
    deriv["TRADE_DT"] = pd.to_datetime(deriv["TRADE_DT"])
    asof_dates = sorted(deriv.loc[deriv["TRADE_DT"] >= pd.Timestamp(start_date), "TRADE_DT"].unique())

    px = eod_prices.copy()
    px["TRADE_DT"] = pd.to_datetime(px["TRADE_DT"])
    px_me = (
        px[px["TRADE_DT"].isin(asof_dates)][["S_INFO_WINDCODE", "TRADE_DT", "S_DQ_TRADESTATUS", "S_DQ_CLOSE"]]
        .drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last")
        .copy()
    )

    panel_parts = []
    for asof in asof_dates:
        asof_ts = pd.Timestamp(asof)
        horizon_end = asof_ts + pd.Timedelta(days=horizon_days)
        label_complete = horizon_end <= max_st_dt

        cs = deriv[deriv["TRADE_DT"] == asof_ts][["S_INFO_WINDCODE"]].drop_duplicates().copy()
        cs = cs.merge(desc, on="S_INFO_WINDCODE", how="left")
        cs = cs.merge(px_me[px_me["TRADE_DT"] == asof_ts], on="S_INFO_WINDCODE", how="left")
        cs["asof_date"] = asof_ts

        listed_ok = cs["S_INFO_LISTDATE"].notna() & ((asof_ts - cs["S_INFO_LISTDATE"]).dt.days >= MIN_LISTED_DAYS)
        not_delisted = cs["S_INFO_DELISTDATE"].isna() | (cs["S_INFO_DELISTDATE"] > asof_ts)
        # Strict A-share rule: never filter by == '交易' (keeps XD/XR/N)
        cs["is_suspended"] = (cs["S_DQ_TRADESTATUS"] == "停牌").fillna(False).astype("int8")

        is_cur_st = [
            any(s_dt <= asof_ts < e_dt for s_dt, e_dt in sy_map.get(code, ()))
            for code in cs["S_INFO_WINDCODE"]
        ]
        cs = cs[listed_ok & not_delisted & (~pd.Series(is_cur_st, index=cs.index))].copy()

        y_any = np.zeros(len(cs), dtype="int8")
        y_fin = np.zeros(len(cs), dtype="int8")
        y_comp = np.zeros(len(cs), dtype="int8")
        first_ev_dt = [pd.NaT] * len(cs)
        first_ev_type = [""] * len(cs)
        first_ev_tags = [""] * len(cs)

        for idx_pos, code in enumerate(cs["S_INFO_WINDCODE"]):
            evs = ev_map.get(code)
            if not evs:
                continue
            hits = [e for e in evs if asof_ts < e["EVENT_DT"] <= horizon_end]
            if hits:
                hits.sort(key=lambda x: x["EVENT_DT"])
                h0 = hits[0]
                y_any[idx_pos] = 1
                first_ev_dt[idx_pos] = h0["EVENT_DT"]
                first_ev_type[idx_pos] = h0["EFF_TYPE"]
                first_ev_tags[idx_pos] = "|".join(h0["TAGS"])
                if any(h["IS_FIN_AUDIT"] for h in hits):
                    y_fin[idx_pos] = 1
                if any(h["IS_COMPLIANCE"] for h in hits):
                    y_comp[idx_pos] = 1

        cs["y_any"] = y_any
        cs["y_fin_audit"] = y_fin
        cs["y_compliance"] = y_comp
        cs["label_complete"] = label_complete
        cs["label_end_date"] = horizon_end
        cs["first_event_dt"] = pd.to_datetime(first_ev_dt)
        cs["first_event_type"] = first_ev_type
        cs["first_event_tags"] = first_ev_tags
        panel_parts.append(
            cs[
                [
                    "asof_date",
                    "S_INFO_WINDCODE",
                    "S_INFO_NAME",
                    "S_INFO_LISTBOARDNAME",
                    "S_INFO_LISTDATE",
                    "S_INFO_DELISTDATE",
                    "is_suspended",
                    "y_any",
                    "y_fin_audit",
                    "y_compliance",
                    "label_complete",
                    "label_end_date",
                    "first_event_dt",
                    "first_event_type",
                    "first_event_tags",
                ]
            ]
        )

    panel = pd.concat(panel_parts, ignore_index=True)
    return panel.sort_values(["asof_date", "S_INFO_WINDCODE"]).reset_index(drop=True)


def get_normal_universe_at_date(
    asof_ts: pd.Timestamp,
    raw: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build single-date non-ST, listed >= MIN_LISTED_DAYS, non-delisted normal A-share cross-section."""
    asof_ts = pd.Timestamp(asof_ts)
    _, sy_intervals = build_st_events(raw["ashare_st"], raw["ashare_desc"])
    sy_map: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for code, grp in sy_intervals.groupby("S_INFO_WINDCODE"):
        sy_map[code] = [
            (r["EVENT_DT"], r["REMOVE_DT"] if pd.notna(r["REMOVE_DT"]) else pd.Timestamp("2099-12-31"))
            for _, r in grp.iterrows()
        ]

    desc = raw["ashare_desc"][
        ["S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME", "S_INFO_LISTDATE", "S_INFO_DELISTDATE"]
    ].drop_duplicates("S_INFO_WINDCODE").copy()
    desc["S_INFO_LISTDATE"] = pd.to_datetime(desc["S_INFO_LISTDATE"], errors="coerce")
    desc["S_INFO_DELISTDATE"] = pd.to_datetime(desc["S_INFO_DELISTDATE"], errors="coerce")

    deriv = raw["eod_deriv"].copy()
    deriv["TRADE_DT"] = pd.to_datetime(deriv["TRADE_DT"])
    deriv_dt = deriv[deriv["TRADE_DT"] == asof_ts][["S_INFO_WINDCODE"]].drop_duplicates()

    px = raw["eod_prices"].copy()
    px["TRADE_DT"] = pd.to_datetime(px["TRADE_DT"])
    px_day = px[px["TRADE_DT"] == asof_ts][["S_INFO_WINDCODE", "S_DQ_TRADESTATUS", "S_DQ_CLOSE"]].drop_duplicates(
        "S_INFO_WINDCODE", keep="last"
    )

    cs = deriv_dt if not deriv_dt.empty else px_day[["S_INFO_WINDCODE"]].drop_duplicates().copy()
    cs = cs.merge(desc, on="S_INFO_WINDCODE", how="left")
    cs = cs.merge(px_day, on="S_INFO_WINDCODE", how="left")
    cs["asof_date"] = asof_ts

    listed_ok = cs["S_INFO_LISTDATE"].notna() & ((asof_ts - cs["S_INFO_LISTDATE"]).dt.days >= MIN_LISTED_DAYS)
    not_delisted = cs["S_INFO_DELISTDATE"].isna() | (cs["S_INFO_DELISTDATE"] > asof_ts)
    cs["is_suspended"] = (cs["S_DQ_TRADESTATUS"] == "停牌").fillna(False).astype("int8")

    is_cur_st = [
        any(s_dt <= asof_ts < e_dt for s_dt, e_dt in sy_map.get(code, ()))
        for code in cs["S_INFO_WINDCODE"]
    ]
    cs = cs[listed_ok & not_delisted & (~pd.Series(is_cur_st, index=cs.index))].copy()
    return cs[
        ["asof_date", "S_INFO_WINDCODE", "S_INFO_NAME", "S_INFO_LISTBOARDNAME", "S_INFO_LISTDATE", "S_INFO_DELISTDATE", "is_suspended"]
    ].reset_index(drop=True)
