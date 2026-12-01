"""ClickHouse data extraction, deduplication, and local parquet caching for st_risk_final."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import pandas as pd

from st_risk.config import RAW_DIR
from st_risk.db import query_df

logger = logging.getLogger(__name__)


def _normalize_df(df: pd.DataFrame, date_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """Convert ClickHouse Decimal objects to float64 and date columns to datetime64[ns]."""
    if df.empty:
        return df
    df = df.copy()
    for col in df.columns:
        if col in date_cols:
            df[col] = pd.to_datetime(df[col], errors="coerce")
        elif df[col].dtype == object:
            non_null = df[col].dropna()
            if len(non_null) > 0 and hasattr(non_null.iloc[0], "as_tuple"):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def _save_or_load(name: str, fetcher: Callable[[], pd.DataFrame], force: bool = False) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.parquet"
    if path.exists() and not force:
        logger.debug("Using cached %s", path)
        return pd.read_parquet(path)
    logger.info("Fetching %s from ClickHouse...", name)
    df = fetcher()
    df.to_parquet(path, index=False)
    logger.info("Saved %s (%d rows, %.1f MB)", path, len(df), path.stat().st_size / 1e6)
    return df


def fetch_ashare_st(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT OBJECT_ID, S_INFO_WINDCODE, S_TYPE_ST, ENTRY_DT, REMOVE_DT, ANN_DT, REASON, OPMODE
        FROM wind_db.ASHAREST
        """
        return _normalize_df(query_df(sql), date_cols=("ENTRY_DT", "REMOVE_DT", "ANN_DT"))

    return _save_or_load("ashare_st", _fetch, force=force)


def fetch_ashare_desc(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, S_INFO_CODE, S_INFO_NAME, S_INFO_EXCHMARKET,
               S_INFO_LISTBOARD, S_INFO_LISTBOARDNAME, S_INFO_LISTDATE,
               S_INFO_DELISTDATE, IS_DELISTED, IS_PROFITLISTING, S_INFO_COMPCODE
        FROM wind_db.ASHAREDESCRIPTION
        WHERE S_INFO_WINDCODE IS NOT NULL AND S_INFO_WINDCODE != ''
        """
        df = _normalize_df(query_df(sql), date_cols=("S_INFO_LISTDATE", "S_INFO_DELISTDATE"))
        return df.drop_duplicates(subset=["S_INFO_WINDCODE"], keep="last")

    return _save_or_load("ashare_desc", _fetch, force=force)


def fetch_citics_ind(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, START_DATE, END_DATE, CITICS_IND_CODE_L1, CITICS_IND_NAME_L1
        FROM wind_db.VIEW_CITICS_INDUSTRY
        """
        return _normalize_df(query_df(sql), date_cols=("START_DATE", "END_DATE"))

    return _save_or_load("citics_ind", _fetch, force=force)


def fetch_calendar(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT DISTINCT TRADE_DT
        FROM wind_db.ASHAREEODPRICES
        WHERE TRADE_DT >= toDate('2018-01-01')
        ORDER BY TRADE_DT
        """
        df = _normalize_df(query_df(sql), date_cols=("TRADE_DT",))
        return df.drop_duplicates(subset=["TRADE_DT"], keep="last").sort_values("TRADE_DT").reset_index(drop=True)

    return _save_or_load("calendar", _fetch, force=force)


def fetch_eod_prices(force: bool = False) -> pd.DataFrame:
    def _fetch():
        dfs = []
        max_yr = pd.Timestamp.now().year + 1
        for yr in range(2019, max_yr):
            sql = f"""
            SELECT S_INFO_WINDCODE, TRADE_DT,
                   toFloat64OrNull(toString(S_DQ_CLOSE)) AS S_DQ_CLOSE,
                   toFloat64OrNull(toString(S_DQ_ADJCLOSE)) AS S_DQ_ADJCLOSE,
                   toFloat64OrNull(toString(S_DQ_PCTCHANGE)) AS S_DQ_PCTCHANGE,
                   toFloat64OrNull(toString(S_DQ_AMOUNT)) AS S_DQ_AMOUNT,
                   S_DQ_TRADESTATUS,
                   toFloat64OrNull(toString(S_DQ_STOPPING)) AS S_DQ_STOPPING
            FROM wind_db.ASHAREEODPRICES
            WHERE TRADE_DT >= toDate('{yr}-01-01') AND TRADE_DT <= toDate('{yr}-12-31')
            """
            part = _normalize_df(query_df(sql), date_cols=("TRADE_DT",))
            if not part.empty:
                dfs.append(part)
        out = pd.concat(dfs, ignore_index=True)
        out = out.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last").reset_index(drop=True)
        for c in ("S_DQ_CLOSE", "S_DQ_ADJCLOSE", "S_DQ_PCTCHANGE", "S_DQ_AMOUNT", "S_DQ_STOPPING"):
            out[c] = out[c].astype("float32")
        return out

    return _save_or_load("eod_prices", _fetch, force=force)


def fetch_eod_deriv_month_end(month_ends: pd.Series, force: bool = False) -> pd.DataFrame:
    def _fetch():
        dt_list = ", ".join(f"toDate('{pd.Timestamp(d).strftime('%Y-%m-%d')}')" for d in sorted(month_ends.unique()))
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
        return (
            df.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last")
            .sort_values(["TRADE_DT", "S_INFO_WINDCODE"])
            .reset_index(drop=True)
        )

    return _save_or_load("eod_deriv_month_end", _fetch, force=force)


def fetch_income(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, ANN_DT, ACTUAL_ANN_DT, REPORT_PERIOD, STATEMENT_TYPE,
               toFloat64OrNull(toString(OPER_REV)) AS OPER_REV,
               toFloat64OrNull(toString(TOT_OPER_REV)) AS TOT_OPER_REV,
               toFloat64OrNull(toString(TOT_PROFIT)) AS TOT_PROFIT,
               toFloat64OrNull(toString(NET_PROFIT_EXCL_MIN_INT_INC)) AS NET_PROFIT_EXCL_MIN_INT_INC,
               toFloat64OrNull(toString(RD_EXPENSE)) AS RD_EXPENSE
        FROM wind_db.ASHAREINCOME
        WHERE REPORT_PERIOD >= toDate('2016-12-31')
          AND STATEMENT_TYPE IN ('408001000', '408004000', '408005000')
        """
        return _normalize_df(query_df(sql), date_cols=("ANN_DT", "ACTUAL_ANN_DT", "REPORT_PERIOD"))

    return _save_or_load("income", _fetch, force=force)


def fetch_balance(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, ANN_DT, ACTUAL_ANN_DT, REPORT_PERIOD, STATEMENT_TYPE,
               toFloat64OrNull(toString(TOT_ASSETS)) AS TOT_ASSETS,
               toFloat64OrNull(toString(TOT_LIAB)) AS TOT_LIAB,
               toFloat64OrNull(toString(TOT_SHRHLDR_EQY_EXCL_MIN_INT)) AS TOT_SHRHLDR_EQY_EXCL_MIN_INT,
               toFloat64OrNull(toString(MONETARY_CAP)) AS MONETARY_CAP,
               toFloat64OrNull(toString(ACCT_RCV)) AS ACCT_RCV,
               toFloat64OrNull(toString(OTH_RCV)) AS OTH_RCV,
               toFloat64OrNull(toString(INVENTORIES)) AS INVENTORIES,
               toFloat64OrNull(toString(GOODWILL)) AS GOODWILL,
               toFloat64OrNull(toString(ST_BORROW)) AS ST_BORROW,
               toFloat64OrNull(toString(LT_BORROW)) AS LT_BORROW,
               toFloat64OrNull(toString(NON_CUR_LIAB_DUE_WITHIN_1Y)) AS NON_CUR_LIAB_DUE_WITHIN_1Y,
               toFloat64OrNull(toString(BONDS_PAYABLE)) AS BONDS_PAYABLE,
               toFloat64OrNull(toString(UNDISTRIBUTED_PROFIT)) AS UNDISTRIBUTED_PROFIT
        FROM wind_db.ASHAREBALANCESHEET
        WHERE REPORT_PERIOD >= toDate('2016-12-31')
          AND STATEMENT_TYPE IN ('408001000', '408004000', '408005000')
        """
        return _normalize_df(query_df(sql), date_cols=("ANN_DT", "ACTUAL_ANN_DT", "REPORT_PERIOD"))

    return _save_or_load("balance", _fetch, force=force)


def fetch_cashflow(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, ANN_DT, ACTUAL_ANN_DT, REPORT_PERIOD, STATEMENT_TYPE,
               toFloat64OrNull(toString(NET_CASH_FLOWS_OPER_ACT)) AS NET_CASH_FLOWS_OPER_ACT
        FROM wind_db.ASHARECASHFLOW
        WHERE REPORT_PERIOD >= toDate('2016-12-31')
          AND STATEMENT_TYPE IN ('408001000', '408004000', '408005000')
        """
        return _normalize_df(query_df(sql), date_cols=("ANN_DT", "ACTUAL_ANN_DT", "REPORT_PERIOD"))

    return _save_or_load("cashflow", _fetch, force=force)


def fetch_fin_indicator(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, ANN_DT, REPORT_PERIOD,
               toFloat64OrNull(toString(S_FA_DEDUCTEDPROFIT)) AS S_FA_DEDUCTEDPROFIT,
               toFloat64OrNull(toString(S_FA_DEBTTOASSETS)) AS S_FA_DEBTTOASSETS,
               toFloat64OrNull(toString(S_FA_ROE)) AS S_FA_ROE,
               toFloat64OrNull(toString(S_FA_YOY_OR)) AS S_FA_YOY_OR
        FROM wind_db.ASHAREFINANCIALINDICATOR
        WHERE REPORT_PERIOD >= toDate('2016-12-31')
        """
        return _normalize_df(query_df(sql), date_cols=("ANN_DT", "REPORT_PERIOD"))

    return _save_or_load("fin_indicator", _fetch, force=force)


def fetch_profit_notice(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, S_PROFITNOTICE_DATE, S_PROFITNOTICE_PERIOD,
               S_PROFITNOTICE_STYLE, S_PROFITNOTICE_SIGNCHANGE,
               toFloat64OrNull(toString(S_PROFITNOTICE_NETPROFITMIN)) AS S_PROFITNOTICE_NETPROFITMIN,
               toFloat64OrNull(toString(S_PROFITNOTICE_NI_MIN_DED)) AS S_PROFITNOTICE_NI_MIN_DED
        FROM wind_db.ASHAREPROFITNOTICE
        WHERE S_PROFITNOTICE_DATE >= toDate('2019-01-01')
        """
        return _normalize_df(query_df(sql), date_cols=("S_PROFITNOTICE_DATE", "S_PROFITNOTICE_PERIOD"))

    return _save_or_load("profit_notice", _fetch, force=force)


def fetch_issuing_predict(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, REPORT_PERIOD, S_STM_PREDICT_ISSUINGDATE,
               S_STM_ACTUAL_ISSUINGDATE, S_STM_CORRECT_NUM, S_STM_CORRECT_ISSUINGDATE, ANN_DT
        FROM wind_db.ASHAREISSUINGDATEPREDICT
        WHERE REPORT_PERIOD >= toDate('2018-12-31')
        """
        return _normalize_df(query_df(sql), date_cols=("REPORT_PERIOD", "S_STM_ACTUAL_ISSUINGDATE", "ANN_DT"))

    return _save_or_load("issuing_predict", _fetch, force=force)


def fetch_illegality(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, ANN_DT, ILLEG_TYPE, DISPOSAL_TYPE, PROCESSOR,
               substringUTF8(ifNull(METHOD, ''), 1, 160) AS METHOD,
               toString(SUBJECT_TYPE) AS SUBJECT_TYPE,
               substringUTF8(ifNull(BEHAVIOR, ''), 1, 400) AS BEHAVIOR,
               toFloat64OrNull(toString(BAN_YEAR)) AS BAN_YEAR,
               toFloat64OrNull(toString(AMOUNT)) AS AMOUNT
        FROM wind_db.ASHAREILLEGALITY
        WHERE ANN_DT >= toDate('2018-01-01')
          AND S_INFO_WINDCODE IS NOT NULL AND S_INFO_WINDCODE != ''
        """
        return _normalize_df(query_df(sql), date_cols=("ANN_DT",))

    return _save_or_load("illegality", _fetch, force=force)


def fetch_pledge(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, S_ENDDATE,
               toFloat64OrNull(toString(S_PLEDGE_RATIO)) AS S_PLEDGE_RATIO
        FROM wind_db.ASHAREPLEDGEPROPORTION
        WHERE S_ENDDATE >= toDate('2019-01-01')
          AND S_INFO_WINDCODE IS NOT NULL AND S_INFO_WINDCODE != ''
        """
        return _normalize_df(query_df(sql), date_cols=("S_ENDDATE",))

    return _save_or_load("pledge", _fetch, force=force)


def fetch_inside_holder(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE,
               REPORT_PERIOD,
               max(ANN_DT) AS EFF_ANN_DT,
               max(toFloat64OrNull(toString(S_HOLDER_PCT))) AS top1_holder_pct
        FROM wind_db.ASHAREINSIDEHOLDER
        WHERE REPORT_PERIOD >= toDate('2019-01-01')
          AND ANN_DT IS NOT NULL
        GROUP BY S_INFO_WINDCODE, REPORT_PERIOD
        """
        df = _normalize_df(query_df(sql), date_cols=("REPORT_PERIOD", "EFF_ANN_DT"))
        return df.rename(columns={"EFF_ANN_DT": "ANN_DT"})

    return _save_or_load("inside_holder", _fetch, force=force)


def fetch_consensus_month_end(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE,
               toStartOfMonth(EST_DT) AS EST_MONTH,
               argMax(EST_DT, EST_DT) AS LAST_EST_DT,
               argMax(toFloat64OrNull(toString(NUM_EST_INST)), EST_DT) AS NUM_EST_INST
        FROM wind_db.ASHARECONSENSUSDATA
        WHERE EST_DT >= toDate('2019-01-01')
          AND toYear(EST_REPORT_DT) = toYear(EST_DT)
        GROUP BY S_INFO_WINDCODE, EST_MONTH
        """
        return _normalize_df(query_df(sql), date_cols=("EST_MONTH", "LAST_EST_DT"))

    return _save_or_load("consensus_monthly", _fetch, force=force)


def fetch_profit_express(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, ANN_DT, ACTUAL_ANN_DT, REPORT_PERIOD,
               toFloat64OrNull(toString(OPER_REV)) AS OPER_REV,
               toFloat64OrNull(toString(TOT_PROFIT)) AS TOT_PROFIT,
               toFloat64OrNull(toString(NET_PROFIT_EXCL_MIN_INT_INC)) AS NET_PROFIT_EXCL_MIN_INT_INC,
               toFloat64OrNull(toString(PERFORMEXP_NPDEDTOSHAREHOLDER)) AS PERFORMEXP_NPDEDTOSHAREHOLDER,
               toFloat64OrNull(toString(TOT_SHRHLDR_EQY_EXCL_MIN_INT)) AS TOT_SHRHLDR_EQY_EXCL_MIN_INT
        FROM wind_db.ASHAREPROFITEXPRESS
        WHERE ANN_DT >= toDate('2019-01-01')
        """
        return _normalize_df(query_df(sql), date_cols=("ANN_DT", "ACTUAL_ANN_DT", "REPORT_PERIOD"))

    return _save_or_load("profit_express", _fetch, force=force)


def fetch_dividend(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, ANN_DT, REPORT_PERIOD,
               toFloat64OrNull(toString(TOT_CASH_DVD)) AS TOT_CASH_DVD,
               toFloat64OrNull(toString(OTHER_TOT_CASH_DVD)) AS OTHER_TOT_CASH_DVD
        FROM wind_db.ASHAREDIVIDEND
        WHERE REPORT_PERIOD >= toDate('2017-12-31')
        """
        return _normalize_df(query_df(sql), date_cols=("ANN_DT", "REPORT_PERIOD"))

    return _save_or_load("dividend", _fetch, force=force)


def fetch_stock_repo(force: bool = False) -> pd.DataFrame:
    def _fetch():
        sql = """
        SELECT S_INFO_WINDCODE, ANN_DT,
               toFloat64OrNull(toString(AMT)) AS AMT
        FROM wind_db.ASHARESTOCKREPO
        WHERE ANN_DT >= toDate('2018-01-01')
          AND S_INFO_WINDCODE IS NOT NULL AND S_INFO_WINDCODE != ''
        """
        return _normalize_df(query_df(sql), date_cols=("ANN_DT",))

    return _save_or_load("stock_repo", _fetch, force=force)


def fetch_barra_factor_return_l(start_date: str = "2020-01-01", force: bool = False) -> pd.DataFrame:
    """Fetch Barra CNE6 production factor_return_L FINAL from ClickHouse and cache locally."""

    def _fetch() -> pd.DataFrame:
        sql = f"""
        SELECT trade_date, factor_name, toFloat64(ret) AS ret
        FROM barra_cne6.factor_return_L FINAL
        WHERE trade_date >= toDate('{start_date}')
          AND factor_name != ''
        ORDER BY trade_date, factor_name
        """
        df = _normalize_df(query_df(sql, database="barra_cne6", retries=5), date_cols=("trade_date",))
        return df.drop_duplicates(subset=["trade_date", "factor_name"], keep="last").reset_index(drop=True)

    return _save_or_load("barra_factor_return_L", _fetch, force=force)


def compute_month_end_dates(cal_df: pd.DataFrame, start_date: str = "2019-12-31") -> pd.Series:
    """Return last trading day of each month plus the latest trading day in calendar."""
    dt = pd.to_datetime(cal_df["TRADE_DT"]).sort_values().drop_duplicates()
    dt = dt[dt >= pd.Timestamp(start_date)]
    ym = dt.dt.to_period("M")
    return dt.groupby(ym).max().reset_index(drop=True)


def fetch_eod_deriv_for_dates(dates: list[pd.Timestamp]) -> pd.DataFrame:
    """Fetch ASHAREEODDERIVATIVEINDICATOR for specific dates and merge into local cache."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / "eod_deriv_month_end.parquet"
    existing = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame()
    if not existing.empty:
        existing["TRADE_DT"] = pd.to_datetime(existing["TRADE_DT"])
        existing_dts = set(existing["TRADE_DT"].unique())
    else:
        existing_dts = set()

    missing = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) not in existing_dts]
    if missing:
        dt_list = ", ".join(f"toDate('{d.strftime('%Y-%m-%d')}')" for d in sorted(set(missing)))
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
        new_df = _normalize_df(query_df(sql), date_cols=("TRADE_DT",))
        if not new_df.empty:
            combined = pd.concat([existing, new_df], ignore_index=True) if not existing.empty else new_df
            combined = (
                combined.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last")
                .sort_values(["TRADE_DT", "S_INFO_WINDCODE"])
                .reset_index(drop=True)
            )
            combined.to_parquet(cache_path, index=False)
            logger.info("Appended %d deriv rows for %d dates", len(new_df), len(missing))
            return combined
    return existing


def load_local_raw(
    target_date: pd.Timestamp | None = None,
    allow_ck_deriv: bool = False,
) -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
    """Load cached local raw tables cleanly without touching ClickHouse unless allow_ck_deriv=True."""
    cal = pd.read_parquet(RAW_DIR / "calendar.parquet")
    cal["TRADE_DT"] = pd.to_datetime(cal["TRADE_DT"])
    px = pd.read_parquet(RAW_DIR / "eod_prices.parquet")
    px["TRADE_DT"] = pd.to_datetime(px["TRADE_DT"])
    max_px_dt = px["TRADE_DT"].max()
    asof_ts = pd.Timestamp(target_date) if target_date is not None else max_px_dt

    if allow_ck_deriv:
        deriv = fetch_eod_deriv_for_dates([asof_ts])
    else:
        deriv = pd.read_parquet(RAW_DIR / "eod_deriv_month_end.parquet")
        deriv["TRADE_DT"] = pd.to_datetime(deriv["TRADE_DT"])

    raw: dict[str, pd.DataFrame] = {
        "ashare_st": pd.read_parquet(RAW_DIR / "ashare_st.parquet"),
        "ashare_desc": pd.read_parquet(RAW_DIR / "ashare_desc.parquet"),
        "citics_ind": pd.read_parquet(RAW_DIR / "citics_ind.parquet"),
        "calendar": cal,
        "month_ends": pd.DataFrame({"TRADE_DT": compute_month_end_dates(cal, start_date="2019-12-31")}),
        "eod_prices": px,
        "eod_deriv": deriv,
        "income": pd.read_parquet(RAW_DIR / "income.parquet"),
        "balance": pd.read_parquet(RAW_DIR / "balance.parquet"),
        "cashflow": pd.read_parquet(RAW_DIR / "cashflow.parquet"),
        "fin_indicator": pd.read_parquet(RAW_DIR / "fin_indicator.parquet"),
        "profit_notice": pd.read_parquet(RAW_DIR / "profit_notice.parquet"),
        "issuing_predict": pd.read_parquet(RAW_DIR / "issuing_predict.parquet"),
        "illegality": pd.read_parquet(RAW_DIR / "illegality.parquet"),
        "pledge": pd.read_parquet(RAW_DIR / "pledge.parquet"),
        "inside_holder": pd.read_parquet(RAW_DIR / "inside_holder.parquet"),
        "consensus": pd.read_parquet(RAW_DIR / "consensus_monthly.parquet"),
    }
    # Optional rule-layer tables (absent -> rules degrade gracefully)
    for key, fname in (
        ("profit_express", "profit_express.parquet"),
        ("dividend", "dividend.parquet"),
        ("stock_repo", "stock_repo.parquet"),
    ):
        p = RAW_DIR / fname
        if p.exists():
            raw[key] = pd.read_parquet(p)

    return raw, asof_ts


def update_raw_data_incremental(target_date: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    """Fast incremental update of local raw parquet caches from ClickHouse (core 12 + rule tables)."""
    cal = fetch_calendar(force=True)
    cal["TRADE_DT"] = pd.to_datetime(cal["TRADE_DT"])
    max_cal = cal["TRADE_DT"].max()
    tgt = pd.Timestamp(target_date) if target_date is not None else max_cal

    px_path = RAW_DIR / "eod_prices.parquet"
    if px_path.exists():
        px = pd.read_parquet(px_path)
        px["TRADE_DT"] = pd.to_datetime(px["TRADE_DT"])
        max_px = px["TRADE_DT"].max()
        if max_px < tgt:
            sql = f"""
            SELECT S_INFO_WINDCODE, TRADE_DT,
                   toFloat64OrNull(toString(S_DQ_CLOSE)) AS S_DQ_CLOSE,
                   toFloat64OrNull(toString(S_DQ_ADJCLOSE)) AS S_DQ_ADJCLOSE,
                   toFloat64OrNull(toString(S_DQ_PCTCHANGE)) AS S_DQ_PCTCHANGE,
                   toFloat64OrNull(toString(S_DQ_AMOUNT)) AS S_DQ_AMOUNT,
                   S_DQ_TRADESTATUS,
                   toFloat64OrNull(toString(S_DQ_STOPPING)) AS S_DQ_STOPPING
            FROM wind_db.ASHAREEODPRICES
            WHERE TRADE_DT > toDate('{max_px.strftime('%Y-%m-%d')}')
            """
            new_px = _normalize_df(query_df(sql), date_cols=("TRADE_DT",))
            if not new_px.empty:
                for c in ("S_DQ_CLOSE", "S_DQ_ADJCLOSE", "S_DQ_PCTCHANGE", "S_DQ_AMOUNT", "S_DQ_STOPPING"):
                    new_px[c] = new_px[c].astype("float32")
                px = pd.concat([px, new_px], ignore_index=True)
                px = px.drop_duplicates(subset=["S_INFO_WINDCODE", "TRADE_DT"], keep="last").reset_index(drop=True)
                px.to_parquet(px_path, index=False)
                logger.info("Incrementally appended %d eod_prices rows", len(new_px))
    else:
        px = fetch_eod_prices(force=True)

    eod_deriv = fetch_eod_deriv_for_dates([tgt])
    ashare_st = fetch_ashare_st(force=True)
    ashare_desc = fetch_ashare_desc(force=True)
    citics_ind = fetch_citics_ind(force=True)
    profit_notice = fetch_profit_notice(force=True)
    profit_express = fetch_profit_express(force=True)
    issuing_predict = fetch_issuing_predict(force=True)
    illegality = fetch_illegality(force=True)
    stock_repo = fetch_stock_repo(force=True)

    def _inc_update(
        name: str,
        sql_tpl: str,
        dt_col: str,
        date_cols: tuple[str, ...],
        dedup_cols: list[str],
        full_fetcher: Callable[[], pd.DataFrame],
    ) -> pd.DataFrame:
        p = RAW_DIR / f"{name}.parquet"
        if not p.exists():
            return full_fetcher()
        old = pd.read_parquet(p)
        for c in date_cols:
            if c in old.columns:
                old[c] = pd.to_datetime(old[c], errors="coerce")
        mx = old[dt_col].max()
        since = (pd.Timestamp(mx) - pd.Timedelta(days=5)).strftime("%Y-%m-%d") if pd.notna(mx) else "2020-01-01"
        new = _normalize_df(query_df(sql_tpl.format(since=since)), date_cols=date_cols)
        if not new.empty:
            comb = pd.concat([old, new], ignore_index=True).drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
            comb.to_parquet(p, index=False)
            return comb
        return old

    income = _inc_update(
        "income",
        """SELECT S_INFO_WINDCODE, ANN_DT, ACTUAL_ANN_DT, REPORT_PERIOD, STATEMENT_TYPE,
                  toFloat64OrNull(toString(OPER_REV)) AS OPER_REV,
                  toFloat64OrNull(toString(TOT_OPER_REV)) AS TOT_OPER_REV,
                  toFloat64OrNull(toString(TOT_PROFIT)) AS TOT_PROFIT,
                  toFloat64OrNull(toString(NET_PROFIT_EXCL_MIN_INT_INC)) AS NET_PROFIT_EXCL_MIN_INT_INC,
                  toFloat64OrNull(toString(RD_EXPENSE)) AS RD_EXPENSE
           FROM wind_db.ASHAREINCOME
           WHERE REPORT_PERIOD >= toDate('2016-12-31')
             AND STATEMENT_TYPE IN ('408001000','408004000','408005000')
             AND (ANN_DT >= toDate('{since}') OR ACTUAL_ANN_DT >= toDate('{since}'))""",
        "ANN_DT",
        ("ANN_DT", "ACTUAL_ANN_DT", "REPORT_PERIOD"),
        ["S_INFO_WINDCODE", "REPORT_PERIOD", "STATEMENT_TYPE", "ANN_DT", "ACTUAL_ANN_DT"],
        lambda: fetch_income(force=True),
    )
    balance = _inc_update(
        "balance",
        """SELECT S_INFO_WINDCODE, ANN_DT, ACTUAL_ANN_DT, REPORT_PERIOD, STATEMENT_TYPE,
                  toFloat64OrNull(toString(TOT_ASSETS)) AS TOT_ASSETS,
                  toFloat64OrNull(toString(TOT_LIAB)) AS TOT_LIAB,
                  toFloat64OrNull(toString(TOT_SHRHLDR_EQY_EXCL_MIN_INT)) AS TOT_SHRHLDR_EQY_EXCL_MIN_INT,
                  toFloat64OrNull(toString(MONETARY_CAP)) AS MONETARY_CAP,
                  toFloat64OrNull(toString(ACCT_RCV)) AS ACCT_RCV,
                  toFloat64OrNull(toString(OTH_RCV)) AS OTH_RCV,
                  toFloat64OrNull(toString(INVENTORIES)) AS INVENTORIES,
                  toFloat64OrNull(toString(GOODWILL)) AS GOODWILL,
                  toFloat64OrNull(toString(ST_BORROW)) AS ST_BORROW,
                  toFloat64OrNull(toString(LT_BORROW)) AS LT_BORROW,
                  toFloat64OrNull(toString(NON_CUR_LIAB_DUE_WITHIN_1Y)) AS NON_CUR_LIAB_DUE_WITHIN_1Y,
                  toFloat64OrNull(toString(BONDS_PAYABLE)) AS BONDS_PAYABLE,
                  toFloat64OrNull(toString(UNDISTRIBUTED_PROFIT)) AS UNDISTRIBUTED_PROFIT
           FROM wind_db.ASHAREBALANCESHEET
           WHERE REPORT_PERIOD >= toDate('2016-12-31')
             AND STATEMENT_TYPE IN ('408001000','408004000','408005000')
             AND (ANN_DT >= toDate('{since}') OR ACTUAL_ANN_DT >= toDate('{since}'))""",
        "ANN_DT",
        ("ANN_DT", "ACTUAL_ANN_DT", "REPORT_PERIOD"),
        ["S_INFO_WINDCODE", "REPORT_PERIOD", "STATEMENT_TYPE", "ANN_DT", "ACTUAL_ANN_DT"],
        lambda: fetch_balance(force=True),
    )
    cashflow = _inc_update(
        "cashflow",
        """SELECT S_INFO_WINDCODE, ANN_DT, ACTUAL_ANN_DT, REPORT_PERIOD, STATEMENT_TYPE,
                  toFloat64OrNull(toString(NET_CASH_FLOWS_OPER_ACT)) AS NET_CASH_FLOWS_OPER_ACT
           FROM wind_db.ASHARECASHFLOW
           WHERE REPORT_PERIOD >= toDate('2016-12-31')
             AND STATEMENT_TYPE IN ('408001000','408004000','408005000')
             AND (ANN_DT >= toDate('{since}') OR ACTUAL_ANN_DT >= toDate('{since}'))""",
        "ANN_DT",
        ("ANN_DT", "ACTUAL_ANN_DT", "REPORT_PERIOD"),
        ["S_INFO_WINDCODE", "REPORT_PERIOD", "STATEMENT_TYPE", "ANN_DT", "ACTUAL_ANN_DT"],
        lambda: fetch_cashflow(force=True),
    )
    fin_indicator = _inc_update(
        "fin_indicator",
        """SELECT S_INFO_WINDCODE, ANN_DT, REPORT_PERIOD,
                  toFloat64OrNull(toString(S_FA_DEDUCTEDPROFIT)) AS S_FA_DEDUCTEDPROFIT,
                  toFloat64OrNull(toString(S_FA_DEBTTOASSETS)) AS S_FA_DEBTTOASSETS,
                  toFloat64OrNull(toString(S_FA_ROE)) AS S_FA_ROE,
                  toFloat64OrNull(toString(S_FA_YOY_OR)) AS S_FA_YOY_OR
           FROM wind_db.ASHAREFINANCIALINDICATOR
           WHERE REPORT_PERIOD >= toDate('2016-12-31') AND ANN_DT >= toDate('{since}')""",
        "ANN_DT",
        ("ANN_DT", "REPORT_PERIOD"),
        ["S_INFO_WINDCODE", "REPORT_PERIOD", "ANN_DT"],
        lambda: fetch_fin_indicator(force=True),
    )
    pledge = _inc_update(
        "pledge",
        """SELECT S_INFO_WINDCODE, S_ENDDATE, toFloat64OrNull(toString(S_PLEDGE_RATIO)) AS S_PLEDGE_RATIO
           FROM wind_db.ASHAREPLEDGEPROPORTION
           WHERE S_ENDDATE >= toDate('{since}') AND S_INFO_WINDCODE IS NOT NULL AND S_INFO_WINDCODE != ''""",
        "S_ENDDATE",
        ("S_ENDDATE",),
        ["S_INFO_WINDCODE", "S_ENDDATE"],
        lambda: fetch_pledge(force=True),
    )

    return {
        "ashare_st": ashare_st,
        "ashare_desc": ashare_desc,
        "citics_ind": citics_ind,
        "calendar": cal,
        "month_ends": pd.DataFrame({"TRADE_DT": compute_month_end_dates(cal, start_date="2019-12-31")}),
        "eod_prices": px,
        "eod_deriv": eod_deriv,
        "income": income,
        "balance": balance,
        "cashflow": cashflow,
        "fin_indicator": fin_indicator,
        "profit_notice": profit_notice,
        "profit_express": profit_express,
        "issuing_predict": issuing_predict,
        "illegality": illegality,
        "pledge": pledge,
        "dividend": fetch_dividend(force=False),
        "stock_repo": stock_repo,
        "inside_holder": fetch_inside_holder(force=False),
        "consensus": fetch_consensus_month_end(force=False),
    }
