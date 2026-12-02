"""
Order value forecasting pipeline (v3).

One file, used by both the notebook (forecast.ipynb) and the Streamlit app (app.py),
so the code shown in the app is exactly the code that produced the numbers.

Data (US Indirect, Whale customers, all material groups)
  ORDERS_DAILY_REF      day x material group x tier       -> order value, list, discount, cost, margin
  ORDER_QUOTE_OPTY      day x opportunity x material group -> orders linked to their opportunity
  UNIVERSE_QUOTE_OPTY   quote version x order date         -> every opportunity and quote (converted or not)

Steps
  1. load_data            read the three tables
  2. build_features       one row per month, every feature known at the start of that month
  3. design_matrix        turn features into (X, y) for a given forecast horizon h
  4. select_features      pick the top-K correlated features, using training months only
  5. run_backtest         rolling origin: for every chosen test month, refit on data up to the origin
  6. score_table          compare models: train vs test, per approach (H1, H3, H6), ranked by MAPE
  7. final_forecast       forecast the next 6 months with the best model per approach

Run `python forecast_pipeline.py` to rebuild everything into ./outputs/
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import kpss
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent
FILES = {
    "odr": "ORDERS_DAILY_REF_sample.csv",
    "oqo": "ORDER_QUOTE_OPTY_sample.csv",
    "uni": "UNIVERSE_QUOTE_OPTY_sample.csv",
}
OUT_DIR = Path(__file__).with_name("outputs")

# ======================= YOUR INPUT ====================================================
# Run settings_report() on the real tables and change any value it marks "Check".

APPROACHES = {"H1": 1, "H3": 3, "H6": 6}   # approach name -> number of months ahead

# Backtest: which months to forecast and score. For each test month M and each h, the model is trained
# on ALL data up to the origin M - h (features included) and forecasts M. Nothing after the origin is used.
BACKTEST_MONTHS = None       # None = the last N_BACKTEST_MONTHS complete months, or a list e.g. ["2026-01", "2026-02"]
N_BACKTEST_MONTHS = 6
FORECAST_ORIGIN = None       # last month of actuals the final forecast starts from. None = last complete month.
                             # e.g. "2026-03" -> forecasts Apr-Sep 2026 using data up to March only
DATA_END = None              # cut ALL three tables at this month (e.g. "2026-06") BEFORE any calculation
                             # (fence, conversion lag, level, add-back, features). None = use all complete months.
TRAIN_START = None           # first target month a model may learn from. None = as early as the features allow.

# Outliers (instead of a fixed "large order" threshold). An order = opportunity x order day.
OUTLIER_K = 1.5              # an order is an outlier if log(value) > Q3 + K x IQR of log(order value)
                             # (fence is estimated strictly before the first test month: no look-ahead)
OUTLIER_ACTION = "cap"       # "tag"     = keep the value, only flag it
                             # "cap"     = cut each outlier order down to the fence value
                             # "exclude" = drop the outlier order from the target
ADD_BACK_OUTLIERS = True     # True  = add back expected removed amount (excess above fence for "cap", full outlier value
                             #         for "exclude") as a trailing mean <= origin T -> produces Total forecast
                             # False = forecast only the capped/excluded base series (no add-back)
OUTLIER_WINDOW = 12          # trailing months (<= origin T) averaged for the expected outlier add-back
ONE_OFF_ORDERS = []          # list of (opportunity_id_on_header, order_create_date) pairs REMOVED IN FULL from the series
                             # (target_value, order_value_clean, and the add-back). Fence and K unchanged. Fill in real one-off orders here.
MONTH_TARGET = "sum"         # "sum" = monthly total of capped/excluded orders (with optional add-back)
                             # "p90" = 90th percentile of each month's individual order values (turns off add-back)

# Conversion: quotes that do not convert are closed quickly, so every quote is counted and a quote
# counts as converted once it has an order.
CONVERSION_LAG = "auto"      # months a quote is given to convert before it enters the conversion rate.
                             # "auto" = the lag by which CONVERSION_SHARE of converted quotes had ordered
CONVERSION_SHARE = 0.90
USE_OPP_VALUE = True         # use total_opportunity_value_close_dt_usd in features. Set False if that value is
                             # updated at close (it would then leak the outcome into earlier months)

USE_AI_EVENT = True          # add the ai_era flag (1 from AI_EVENT on) as a candidate feature
AI_EVENT = pd.Timestamp("2024-12-01")   # business event: step-up in opportunity volume and value (confirm the date)

# Machine-learning target scaling: lets tree models extrapolate during level shifts.
TARGET_MODE = "ratio"        # "raw"   = ML models forecast target_value ($) directly
                             # "ratio" = ML models forecast target_value / recent level at origin T, then multiply back
                             #           (dollar features are divided by the same origin level)
LEVEL_WINDOW = 3             # plain rolling mean length in months at origin T (3 = one fiscal quarter, or 6)
RECENCY_HALFLIFE = None      # exponential decay half-life in months for ML sample weights (e.g. 12 or 18); None = off

# Machine-learning features: chosen automatically at every origin from the training months only.
TOP_K_FEATURES = 12          # how many of the most correlated features a model uses (10-13 suggested)
MAX_FEATURE_CORR = 0.95      # skip a feature this correlated with one already picked (1.0 = off)
SARIMAX_K = 3                # SARIMAX: number of features (exogenous variables), chosen like the ML features
SARIMAX_NO_ORDER_FEATURES = True   # SARIMAX may not use features built only from past order value / order counts
MAX_NULL_SHARE = 0.5         # a feature blank in more than half of the training months is not a candidate
MIN_TRAIN_ROWS = 12          # an ML model needs at least this many complete months to be fitted
OVERFIT_FACTOR = 2.0         # gap (test / train MAPE) this many times the baseline's gap = overfitting
# =======================================================================================

# Columns that hold one value on every row (grain filters and audit columns): dropped on load
AUDIT_COLS = ["is_active", "is_deleted", "is_indexed", "create_date", "update_date", "create_user", "update_user"]
GRAIN_COLS = ["rtm_cleaned", "transaction_country", "business_pch_level_3", "country_code", "go_to_mkt_rt_nm"]


# --------------------------------------------------------------------------------------
# 1. Load
# --------------------------------------------------------------------------------------
def load_data(data_dir: str | Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Read the three tables. Returns {"odr": ..., "oqo": ..., "uni": ...}."""
    data_dir = Path(data_dir)
    dates = {"odr": ["order_create_date"],
             "oqo": ["order_create_date", "cl_2_dt"],
             "uni": ["crt_4_dt", "cl_2_dt", "creation_dt", "order_create_date"]}
    ids = {"opportunity_id_on_header": "string", "hpe_opty_i_nm": "string", "quote_id_version": "string",
           "global_entity_id": "string"}
    out = {}
    for key, name in FILES.items():
        d = pd.read_csv(data_dir / name, parse_dates=dates[key], dtype=ids)
        out[key] = d.drop(columns=[c for c in AUDIT_COLS + GRAIN_COLS if c in d.columns])
    # cl_2_dt (close date) is read but never used: it may be overwritten with the actual close date.
    return out


def last_complete_month(dates: pd.Series) -> pd.Timestamp:
    """Month start of the last COMPLETE month. Data ending on 24 Oct -> September."""
    last_day = dates.max()
    month = last_day.to_period("M").to_timestamp()
    return month if (last_day + pd.Timedelta(days=1)).month != last_day.month else month - pd.DateOffset(months=1)


def month_start(s: pd.Series) -> pd.Series:
    return s.dt.to_period("M").dt.to_timestamp()


def months_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)


def to_month(x) -> pd.Timestamp:
    return pd.Timestamp(x).to_period("M").to_timestamp()


def fiscal_calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """HPE fiscal year runs Nov-Oct. Fiscal quarters end in Jan, Apr, Jul and Oct."""
    fm = (idx.month - 11) % 12 + 1                     # Nov = 1 ... Oct = 12
    cal = pd.DataFrame(index=idx)
    cal["calendar_month"] = idx.month
    cal["fiscal_year"] = idx.year + (idx.month >= 11)
    cal["fiscal_month"] = fm
    cal["fiscal_quarter"] = (fm - 1) // 3 + 1
    cal["month_in_fqtr"] = (fm - 1) % 3 + 1            # 3 = quarter-end month
    cal["is_fq_end"] = (cal["month_in_fqtr"] == 3).astype(int)
    cal["is_fy_end"] = (idx.month == 10).astype(int)
    if USE_AI_EVENT:
        cal["ai_era"] = (idx >= AI_EVENT).astype(int)
    return cal


CALENDAR_COLS = ["calendar_month", "fiscal_year", "fiscal_month", "fiscal_quarter", "month_in_fqtr",
                 "is_fq_end", "is_fy_end", "ai_era", "trend"]


def order_events(oqo: pd.DataFrame) -> pd.DataFrame:
    """
    One row per order event = opportunity x order day (material-group lines added up).
    ORDER_QUOTE_OPTY has no order number, and its order_count is counted per material group,
    so it cannot be added up across groups. An opportunity rarely orders twice on the same day.
    """
    ev = (oqo.groupby(["order_create_date", "opportunity_id_on_header"], as_index=False)
          .agg(order_value=("net_amount_usd", "sum"), list_price=("list_price", "sum")))
    ev["order_month"] = month_start(ev["order_create_date"])
    return ev


def outlier_fence(ev: pd.DataFrame, k: float | None = None) -> float:
    """
    Upper fence for one order: exp(Q3 + k x IQR) on log(order value).
    Log scale because order sizes are skewed (whale customers place large orders routinely):
    only orders far above the usual size are flagged.
    """
    k = OUTLIER_K if k is None else k
    lv = np.log(ev.loc[ev["order_value"] > 0, "order_value"])
    q1, q3 = lv.quantile([0.25, 0.75])
    return float(np.exp(q3 + k * (q3 - q1)))


def tag_outliers(ev: pd.DataFrame, fence: float) -> pd.DataFrame:
    ev = ev.copy()
    ev["is_outlier"] = ev["order_value"] > fence
    ev["excess_value"] = (ev["order_value"] - fence).clip(lower=0)      # amount above the fence
    return ev


def _use_addback() -> bool:
    """True when outlier add-back is active (MONTH_TARGET == 'sum', ADD_BACK_OUTLIERS is True, and OUTLIER_ACTION != 'tag')."""
    if MONTH_TARGET not in ("sum", "p90"):
        raise ValueError(f"MONTH_TARGET must be 'sum' or 'p90', got {MONTH_TARGET!r}")
    return MONTH_TARGET == "sum" and ADD_BACK_OUTLIERS and OUTLIER_ACTION != "tag"


def _one_off_mask(ev: pd.DataFrame) -> pd.Series:
    """Boolean mask on order_events `ev` for (opportunity_id_on_header, order_create_date) pairs in ONE_OFF_ORDERS."""
    if not ONE_OFF_ORDERS or len(ev) == 0:
        return pd.Series(False, index=ev.index, dtype=bool)
    keys = {(str(opp).strip(), pd.Timestamp(dt).normalize()) for opp, dt in ONE_OFF_ORDERS}
    ev_opp = ev["opportunity_id_on_header"].astype(str).str.strip()
    ev_dt = ev["order_create_date"].dt.normalize()
    return pd.Series([(o, d) in keys for o, d in zip(ev_opp, ev_dt)], index=ev.index, dtype=bool)


def quote_table(uni: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """
    One row per quote version. UNIVERSE repeats the opportunity/quote columns on every order row,
    so de-duplicate first. Orders on or after `cutoff` are treated as not happened yet.
    """
    u = uni[uni["creation_dt"] < cutoff].copy()
    u.loc[u["order_create_date"] >= cutoff, ["order_create_date", "net_amount_usd"]] = np.nan
    q = (u.groupby("quote_id_version", as_index=False)
         .agg(opp=("hpe_opty_i_nm", "first"), opp_created=("crt_4_dt", "first"),
              opp_value=("total_opportunity_value_close_dt_usd", "first"), created=("creation_dt", "first"),
              quote_net=("quote_net_amount", "first"), first_order=("order_create_date", "min")))
    q["quote_month"] = month_start(q["created"])
    q["days_to_order"] = (q["first_order"] - q["created"]).dt.days
    q["months_to_order"] = months_between(month_start(q["first_order"]), q["quote_month"])
    return q


def opportunity_table(q: pd.DataFrame) -> pd.DataFrame:
    """One row per opportunity, from its quote versions: created date, value, number of versions, first order."""
    o = (q.groupby("opp", as_index=False)
         .agg(created=("opp_created", "first"), opp_value=("opp_value", "first"),
              n_versions=("quote_id_version", "size"), first_quote=("created", "min"), first_order=("first_order", "min")))
    o["opp_month"] = month_start(o["created"])
    o["days_to_order"] = (o["first_order"] - o["created"]).dt.days
    o["months_to_order"] = months_between(month_start(o["first_order"]), o["opp_month"])
    o["days_to_first_quote"] = (o["first_quote"] - o["created"]).dt.days
    return o


def quote_orders(uni: pd.DataFrame, q: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Order rows of converted quotes (UNIVERSE), with the quote's net amount, before `cutoff`."""
    o = uni.loc[uni["order_create_date"].notna() & (uni["order_create_date"] < cutoff),
                ["quote_id_version", "order_create_date", "net_amount_usd"]]
    o = o.merge(q[["quote_id_version", "quote_net"]], on="quote_id_version", how="left")
    o["order_month"] = month_start(o["order_create_date"])
    return o


def conversion_lag(q: pd.DataFrame, before: pd.Timestamp, share: float | None = None) -> int:
    """
    Months a quote (or opportunity) needs before it counts in the conversion rate: the smallest L such that
    `share` of converted rows (first order before `before`) ordered within L months of their creation month.
    Works on any table with `first_order` and `months_to_order` (quote_table or opportunity_table).
    Uses only orders before `before`, so the backtest never sees the test months.
    """
    if CONVERSION_LAG != "auto":
        return int(CONVERSION_LAG)
    share = CONVERSION_SHARE if share is None else share
    m = q.loc[q["first_order"] < before, "months_to_order"]
    return int(np.ceil(m.quantile(share))) if len(m) else 1


# --------------------------------------------------------------------------------------
# 2. Features
# --------------------------------------------------------------------------------------
def _ratio(num, den):
    return num / den if den > 0 else np.nan


def _in_window(dates, month, start_back, end_back=0):
    """dates in [month - start_back months, month - end_back months)"""
    return (dates >= month - pd.DateOffset(months=start_back)) & (dates < month - pd.DateOffset(months=end_back))


TARGET_COLS = ["order_value", "order_value_clean", "target_value", "n_orders", "outlier_value", "outlier_n", "addback_removed"]


def clip_data(data: dict[str, pd.DataFrame], data_end) -> dict[str, pd.DataFrame]:
    """
    Cut all three tables strictly before the month after `data_end` (e.g. data_end="2026-06" keeps data <= 30 Jun 2026).
    Applied BEFORE any calculation (outlier fence, conversion lags, level, add-back, features) for a clean blind holdout.
    """
    if data_end is None:
        return data
    end_cutoff = to_month(data_end) + pd.DateOffset(months=1)
    odr = data["odr"][data["odr"]["order_create_date"] < end_cutoff].copy()
    oqo = data["oqo"][data["oqo"]["order_create_date"] < end_cutoff].copy()
    uni = data["uni"][(data["uni"]["creation_dt"] < end_cutoff) & (data["uni"]["crt_4_dt"] < end_cutoff)].copy()
    uni.loc[uni["order_create_date"] >= end_cutoff, ["order_create_date", "net_amount_usd"]] = np.nan
    return {"odr": odr, "oqo": oqo, "uni": uni}


def build_features(data: dict[str, pd.DataFrame], extra_months: int = 6, test_months=None, data_end=None) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Build the monthly feature table. Row M only uses information available at the START of month M.
    Actuals end at the last COMPLETE month (or `data_end` / DATA_END if set); anything dated after it is ignored.
    The outlier fence and conversion lags are estimated strictly BEFORE the first test month (no look-ahead).
    Returns (features, last_actual_month). Settings used are kept in feat.attrs.
    """
    if MONTH_TARGET not in ("sum", "p90"):
        raise ValueError(f"MONTH_TARGET must be 'sum' or 'p90', got {MONTH_TARGET!r}")
    end_cfg = data_end if data_end is not None else DATA_END
    full_last = last_complete_month(data["odr"]["order_create_date"])
    clipped = clip_data(data, end_cfg)
    odr, oqo, uni = clipped["odr"], clipped["oqo"], clipped["uni"]
    last_actual = min(to_month(end_cfg), full_last) if end_cfg is not None else full_last
    cutoff = last_actual + pd.DateOffset(months=1)                 # first day that is NOT an actual
    test_start = backtest_months(last_actual, test_months)[0]      # first test month: no look-ahead past this
    odr = odr[odr["order_create_date"] < cutoff].assign(month=lambda d: month_start(d["order_create_date"]))
    ev = order_events(oqo[oqo["order_create_date"] < cutoff])
    ev_pre = ev[ev["order_create_date"] < test_start]
    fence = outlier_fence(ev_pre if len(ev_pre) else ev)
    ev = tag_outliers(ev, fence)
    ev["is_one_off"] = _one_off_mask(ev)
    first = ev["order_month"].min()
    months = pd.date_range(first, last_actual + pd.DateOffset(months=extra_months), freq="MS")

    def monthly(frame, date_col, value_col):
        return frame.groupby(date_col)[value_col].sum().reindex(months, fill_value=0)

    feat = pd.DataFrame(index=months)
    feat.index.name = "month"

    # ---- targets ----
    feat["order_value"] = monthly(odr, "month", "net_amount_usd")            # total order value (ORDERS_DAILY_REF)
    feat["n_orders"] = ev.groupby("order_month").size().reindex(months, fill_value=0)
    out = ev[ev["is_outlier"]]
    out_nonone = ev[ev["is_outlier"] & ~ev["is_one_off"]]          # outliers handled by OUTLIER_ACTION (one-offs excluded)
    feat["outlier_n"] = out.groupby("order_month").size().reindex(months, fill_value=0)
    feat["outlier_value"] = monthly(out, "order_month", "order_value")
    one_off_full = monthly(ev[ev["is_one_off"]], "order_month", "order_value")   # ONE_OFF_ORDERS removed in full
    removed = {"tag": 0, "cap": monthly(out_nonone, "order_month", "excess_value"),
               "exclude": monthly(out_nonone, "order_month", "order_value")}[OUTLIER_ACTION]
    feat["order_value_clean"] = feat["order_value"] - one_off_full          # actual total on the same basis as the target
    if MONTH_TARGET == "sum":
        feat["target_value"] = feat["order_value"] - removed - one_off_full  # what every model forecasts
        feat["addback_removed"] = {
            "tag": pd.Series(0.0, index=months),
            "cap": monthly(out_nonone, "order_month", "excess_value"),
            "exclude": monthly(out_nonone, "order_month", "order_value"),
        }[OUTLIER_ACTION]
    else:
        # p90 of individual orders, one-off orders left out of the series
        feat["target_value"] = (ev[~ev["is_one_off"]].groupby("order_month")["order_value"].quantile(0.90)
                                .reindex(months, fill_value=0.0))
        feat["addback_removed"] = 0.0
    feat.loc[feat.index > last_actual, TARGET_COLS] = np.nan

    # ---- calendar (HPE fiscal year: Nov-Oct) ----
    feat = feat.join(fiscal_calendar(feat.index))
    feat["trend"] = np.arange(len(feat))

    # ---- past orders (shift(1) = only months before M) ----
    for col in ["target_value", "n_orders"]:
        for lag in [1, 2, 3, 12]:
            feat[f"{col}_lag{lag}"] = feat[col].shift(lag)
        past = feat[col].shift(1)
        for w in [3, 6, 12]:
            feat[f"{col}_roll_mean{w}"] = past.rolling(w, min_periods=w).mean()
        feat[f"{col}_roll_median12"] = past.rolling(12, min_periods=12).median()
    feat["target_value_same_mq_mean"] = feat.groupby("month_in_fqtr")["target_value"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=2).mean())
    feat["outlier_n_roll12"] = feat["outlier_n"].shift(1).rolling(12, min_periods=12).sum()

    # ---- quotes (every quote version counts) ----
    q = quote_table(uni, cutoff)
    qo = quote_orders(uni, q, cutoff)
    new_q = q.groupby("quote_month").agg(n=("quote_id_version", "size"), value=("quote_net", "sum")).reindex(months, fill_value=0)
    feat["quotes_n_lag1"] = new_q["n"].shift(1)
    feat["quotes_value_lag1"] = new_q["value"].shift(1)
    feat["quotes_n_roll_mean3"] = new_q["n"].shift(1).rolling(3, min_periods=3).mean()
    feat["quotes_value_roll_mean3"] = new_q["value"].shift(1).rolling(3, min_periods=3).mean()
    opps = q.drop_duplicates("opp").assign(opp_month=lambda d: month_start(d["opp_created"]))
    new_o = opps.groupby("opp_month").agg(n=("opp", "size"), value=("opp_value", "sum")).reindex(months, fill_value=0)
    feat["new_opps_n_lag1"] = new_o["n"].shift(1)
    if USE_OPP_VALUE:
        feat["new_opps_value_lag1"] = new_o["value"].shift(1)

    # ---- conversion, conversion time, realization ----
    # A conversion = one order (quote version x order day). A repeat order on the same quote/opportunity is a new conversion.
    o = opportunity_table(q)
    ce = (qo.drop_duplicates(["quote_id_version", "order_create_date"])
          .merge(q[["quote_id_version", "opp", "created", "quote_month"]], on="quote_id_version")
          .merge(o[["opp", "opp_month"]].assign(opp_created=o["created"]), on="opp"))
    ce["days"] = (ce["order_create_date"] - ce["created"]).dt.days
    ce["opp_days"] = (ce["order_create_date"] - ce["opp_created"]).dt.days
    L = conversion_lag(q, test_start)            # time to FIRST order, estimated before the first test month: no look-ahead
    rows = []
    for m in months:
        r = {}
        converted = q["first_order"] < m                                       # has at least one order before M
        known = ce[ce["order_create_date"] < m]                                # conversions known at the start of M
        for w in [3, 6, 12]:
            cohort = _in_window(q["quote_month"], m, L + w, L)                 # quotes that had >= L months to convert
            c = q[cohort]
            won = converted[cohort]
            r[f"conv_rate_n_{w}m"] = _ratio(_in_window(known["quote_month"], m, L + w, L).sum(), len(c))
            r[f"conv_rate_value_{w}m"] = _ratio(c.loc[won, "quote_net"].sum(), c["quote_net"].sum())
            cw = ce[_in_window(ce["order_create_date"], m, w)]                 # conversions in the window
            r[f"days_to_order_mean_{w}m"] = cw["days"].mean() if len(cw) else np.nan
            r[f"days_to_order_median_{w}m"] = cw["days"].median() if len(cw) else np.nan
            ow = qo[_in_window(qo["order_month"], m, w)]                       # order rows in the window
            r[f"realization_{w}m"] = _ratio(ow["net_amount_usd"].sum(),
                                            ow.drop_duplicates("quote_id_version")["quote_net"].sum())
        recent = q[_in_window(q["quote_month"], m, max(L, 1))]                # quotes still inside their conversion lag
        r["recent_quotes_value"] = recent["quote_net"].sum()
        rows.append(r)
    conv = pd.DataFrame(rows, index=months)
    conv["pipeline_implied_value"] = conv["recent_quotes_value"] * conv["conv_rate_value_12m"] * conv["realization_12m"]
    early = conv.index < first + pd.DateOffset(months=L + 12)                  # cohort window reaches before the first order
    conv.loc[early, [c for c in conv if c.startswith("conv_rate") or c == "pipeline_implied_value"]] = np.nan

    # ---- opportunities (one row per opportunity, from UNIVERSE) ----
    oo = qo.merge(q[["quote_id_version", "opp"]], on="quote_id_version").merge(o[["opp", "opp_value"]], on="opp")
    L_opp = conversion_lag(o, test_start)          # opportunities take longer than quotes: their own lag
    rows = []
    for m in months:
        r = {}
        converted = o["first_order"] < m
        known = ce[ce["order_create_date"] < m]
        for w in [3, 6, 12]:
            cohort = _in_window(o["opp_month"], m, L_opp + w, L_opp)
            c, won = o[cohort], converted[cohort]
            r[f"opp_conv_rate_n_{w}m"] = _ratio(_in_window(known["opp_month"], m, L_opp + w, L_opp).sum(), len(c))
            cw = ce[_in_window(ce["order_create_date"], m, w)]
            r[f"opp_days_to_order_mean_{w}m"] = cw["opp_days"].mean() if len(cw) else np.nan
            if USE_OPP_VALUE:
                r[f"opp_conv_rate_value_{w}m"] = _ratio(c.loc[won, "opp_value"].sum(), c["opp_value"].sum())
                ow = oo[_in_window(oo["order_month"], m, w)]
                r[f"opp_realization_{w}m"] = _ratio(ow["net_amount_usd"].sum(), ow.drop_duplicates("opp")["opp_value"].sum())
        o12 = o[_in_window(o["opp_month"], m, 12)]
        r["quotes_per_opp_12m"] = o12["n_versions"].mean() if len(o12) else np.nan
        r["opp_days_to_first_quote_12m"] = o12["days_to_first_quote"].mean() if len(o12) else np.nan
        open_opps = o[(o["created"] < m) & ~converted & _in_window(o["opp_month"], m, L_opp + 1)]   # still inside their lag
        r["open_opps_n"] = len(open_opps)
        if USE_OPP_VALUE:
            r["open_opps_value"] = open_opps["opp_value"].sum()
        # short-window quote/opportunity freshness & quoting velocity (strictly < m)
        q30 = (q["created"] >= m - pd.Timedelta(days=30)) & (q["created"] < m)
        q_opp90 = (q["opp_created"] >= m - pd.Timedelta(days=90)) & (q["opp_created"] < m)
        q_opp180 = q["opp_created"] <= m - pd.Timedelta(days=180)
        o90 = (o["created"] >= m - pd.Timedelta(days=90)) & (o["created"] < m)
        r["fresh_opp_recent_quote_value"] = q.loc[q30 & q_opp90, "quote_net"].sum()
        r["old_opp_recent_quote_value"] = q.loc[q30 & q_opp180, "quote_net"].sum()
        r["old_opp_recent_quote_n"] = int((q30 & q_opp180).sum())
        r["quotes_30d_per_opps_90d"] = _ratio(int(q30.sum()), int(o90.sum()))
        rows.append(r)
    opp = pd.DataFrame(rows, index=months)
    # repeat orders: an opportunity can order more than once
    evo = ev.sort_values("order_create_date")
    evo["is_repeat"] = evo.groupby("opportunity_id_on_header").cumcount() > 0
    rep = evo.groupby("order_month").agg(n=("is_repeat", "size"), rn=("is_repeat", "sum"),
                                         v=("order_value", "sum"),
                                         rv=("order_value", lambda x: x[evo.loc[x.index, "is_repeat"]].sum())).reindex(months, fill_value=0)
    r12 = rep.shift(1).rolling(12, min_periods=12).sum()
    opp["repeat_order_share_12m"] = r12["rn"] / r12["n"].replace(0, np.nan)
    opp["repeat_value_share_12m"] = r12["rv"] / r12["v"].replace(0, np.nan)
    opp["opps_n_roll_mean3"] = new_o["n"].shift(1).rolling(3, min_periods=3).mean()
    opp["opps_n_roll_mean6"] = new_o["n"].shift(1).rolling(6, min_periods=6).mean()
    opp["open_opps_n_lag3"] = opp["open_opps_n"].shift(2)
    opp["open_opps_n_lag6"] = opp["open_opps_n"].shift(5)
    if USE_OPP_VALUE:
        opp["opps_value_roll_mean3"] = new_o["value"].shift(1).rolling(3, min_periods=3).mean()
        opp["opps_value_roll_mean6"] = new_o["value"].shift(1).rolling(6, min_periods=6).mean()
        opp["open_opps_value_lag3"] = opp["open_opps_value"].shift(2)
        opp["open_opps_value_lag6"] = opp["open_opps_value"].shift(5)
        prev3 = opp["open_opps_value"].shift(3)
        opp["pipeline_momentum_3m"] = (opp["open_opps_value"] - prev3) / prev3.where(prev3 > 0)
        opp_med = o[o["opp_value"] > 0].groupby("opp_month")["opp_value"].median().reindex(months)
        opp["opp_value_median_lag3"] = opp_med.shift(3)
        opp["opp_value_median_lag6"] = opp_med.shift(6)
    early = opp.index < first + pd.DateOffset(months=L_opp + 12)
    opp.loc[early, [c for c in opp if c.startswith("opp_conv_rate")]] = np.nan

    # ---- discount, gross margin, pricing, mix ----
    rows = []
    for m in months:
        r = {}
        for w in [3, 6, 12]:
            dw = odr[_in_window(odr["month"], m, w)]
            r[f"discount_pct_{w}m"] = _ratio(-dw["discount_amount"].sum(), dw["list_price"].sum())
            r[f"gm_pct_{w}m"] = _ratio(dw["final_gross_margin"].sum(), dw["net_amount_usd"].sum())
        d12, e12, d1 = odr[_in_window(odr["month"], m, 12)], ev[_in_window(ev["order_month"], m, 12)], odr[_in_window(odr["month"], m, 1)]
        r["avg_order_size_12m"] = _ratio(e12["order_value"].sum(), len(e12))
        r["server_share_12m"] = _ratio(d12.loc[d12["mtrl_mstr_mtrl_grp_cd"] == "SERVER", "net_amount_usd"].sum(),
                                       d12["net_amount_usd"].sum())
        r["very_frequent_share_12m"] = _ratio(d12.loc[d12["entity_tier"].str.contains("Very Frequent"), "net_amount_usd"].sum(),
                                              d12["net_amount_usd"].sum())
        r["gm_value_lag1"] = d1["final_gross_margin"].sum()
        r["discount_value_lag1"] = -d1["discount_amount"].sum()
        r["gm_value_roll12"] = d12["final_gross_margin"].sum()
        rows.append(r)
    disc_df = pd.DataFrame(rows, index=months)
    # Unit pricing & discount momentum (lagged strictly before M; in design_matrix lagged >= h months)
    m_odr = odr.groupby("month").agg(net=("net_amount_usd", "sum"), qty=("quantity", "sum"),
                                     lst=("list_price", "sum"), cost=("final_total_cost", "sum"),
                                     disc=("discount_amount", "sum")).reindex(months)
    qty_pos = m_odr["qty"].where(m_odr["qty"] > 0)
    asp = m_odr["net"] / qty_pos
    disc_m = -m_odr["disc"] / m_odr["lst"].where(m_odr["lst"] > 0)
    disc_df["asp_lag1"] = asp.shift(1)
    disc_df["asp_mom_lag1"] = (asp.shift(1) - asp.shift(2)) / asp.shift(2).where(asp.shift(2) > 0)
    disc_df["discount_pct_mom_lag1"] = disc_m.shift(1) - disc_m.shift(2)
    disc_df["avg_list_price_lag1"] = (m_odr["lst"] / qty_pos).shift(1)
    disc_df["avg_cost_price_lag1"] = (m_odr["cost"] / qty_pos).shift(1)
    ratios = conv.join(opp).join(disc_df)
    feat = feat.join(ratios)

    # ---- gaps and empty features ----
    # Ratios are blank in months whose look-back window had no orders (or no quotes):
    # carry the last known value forward. Uses only earlier months, so nothing leaks.
    known = feat.index <= last_actual + pd.DateOffset(months=1)
    feat.loc[known, ratios.columns] = feat.loc[known, ratios.columns].ffill()
    # Drop features that are still blank in most months with actuals (e.g. an input column empty in the extract)
    null_share = feat.loc[:last_actual].drop(columns=TARGET_COLS).isna().mean()
    dropped = null_share[null_share > MAX_NULL_SHARE]
    feat = feat.drop(columns=dropped.index).astype("float64")    # one numeric type (counts can come back as Int64)

    # Months more than 1 step past the data depend on activity not seen yet -> unknown, not zero
    unseen = feat.index > last_actual + pd.DateOffset(months=1)
    feat.loc[unseen, [c for c in feat if c not in TARGET_COLS and c not in CALENDAR_COLS]] = np.nan
    feat.attrs.update(dropped_features=dropped.round(2).to_dict(), outlier_fence=fence, fence_before=test_start,
                      conversion_lag=L, opp_conversion_lag=L_opp, month_target=MONTH_TARGET,
                      one_off_matched=int(ev["is_one_off"].sum()),
                      one_off_outliers_matched=int((ev["is_outlier"] & ev["is_one_off"]).sum()),
                      outlier_orders=ev[ev["is_outlier"]].sort_values("order_value", ascending=False).to_dict("records"))
    return feat, last_actual


def expected_addback(feat: pd.DataFrame, origin: pd.Timestamp, window: int | None = None) -> float:
    """
    Expected monthly outlier add-back known at `origin`: trailing `window`-month (default OUTLIER_WINDOW)
    mean of monthly outlier amounts (excluding ONE_OFF_ORDERS) over months <= origin. Equals excess above
    the fence for "cap", full outlier value for "exclude", and 0 when ADD_BACK_OUTLIERS is False,
    OUTLIER_ACTION == "tag", or MONTH_TARGET == "p90".
    """
    if not _use_addback():
        return 0.0
    w = OUTLIER_WINDOW if window is None else int(window)
    src = feat["addback_removed"] if "addback_removed" in feat.columns else (feat["order_value"] - feat["target_value"])
    removed = src.loc[:origin].dropna()
    return float(removed.tail(w).mean()) if len(removed) else 0.0


def outlier_table(feat: pd.DataFrame) -> pd.DataFrame:
    """The outlier orders found by build_features (largest first)."""
    cols = ["order_create_date", "opportunity_id_on_header", "order_value", "excess_value", "order_month"]
    return pd.DataFrame(feat.attrs.get("outlier_orders", []), columns=cols)


# --------------------------------------------------------------------------------------
# Feature catalogue: how every feature is calculated (generated from the feature names)
# --------------------------------------------------------------------------------------
_Q = "quote versions (UNIVERSE_QUOTE_OPTY, one row per quote_id_version)"
FEATURE_RULES = [
    # (regex, group, calculation). {w} / {k} are filled from the name. M = the month being described.
    (r"calendar_month$", "Calendar", "Calendar month of M (1-12)."),
    (r"fiscal_year$", "Calendar", "HPE fiscal year of M: calendar year + 1 for Nov and Dec."),
    (r"fiscal_month$", "Calendar", "(calendar_month - 11) mod 12 + 1, so Nov = 1 ... Oct = 12."),
    (r"fiscal_quarter$", "Calendar", "(fiscal_month - 1) // 3 + 1."),
    (r"month_in_fqtr$", "Calendar", "(fiscal_month - 1) mod 3 + 1: 1, 2 or 3 (3 = quarter-end: Jan, Apr, Jul, Oct)."),
    (r"is_fq_end$", "Calendar", "1 if month_in_fqtr = 3, else 0."),
    (r"is_fy_end$", "Calendar", "1 if M is October, else 0."),
    (r"ai_era$", "Calendar", "1 if M >= AI_EVENT, else 0. Optional (USE_AI_EVENT)."),
    (r"trend$", "Calendar", "Month counter: 0 for the first month of data, +1 each month."),
    (r"seasonal_baseline$", "Target month", "Mean of target_value in the last 4 months with the same month_in_fqtr as M, among months <= origin."),
    (r"(\w+)_lag12_target$", "Target month", "{0} of month M - 12 (known because h <= 12)."),
    (r"target_value_lag(\d+)$", "Past orders", "target_value of month M - {0}."),
    (r"target_value_roll_mean(\d+)$", "Past orders", "Mean of target_value over months M-{0} ... M-1."),
    (r"target_value_roll_median12$", "Past orders", "Median of target_value over months M-12 ... M-1."),
    (r"target_value_same_mq_mean$", "Past orders", "Mean of target_value in M-3, M-6, M-9, M-12 (same position in the fiscal quarter; needs >= 2)."),
    (r"n_orders_lag(\d+)$", "Past orders", "Number of orders (opportunity x order day, ORDER_QUOTE_OPTY) in month M - {0}."),
    (r"n_orders_roll_mean(\d+)$", "Past orders", "Mean number of orders per month over M-{0} ... M-1."),
    (r"n_orders_roll_median12$", "Past orders", "Median number of orders per month over M-12 ... M-1."),
    (r"outlier_n_roll12$", "Past orders", "Number of outlier orders (value > outlier fence) in M-12 ... M-1."),
    (r"quotes_n_lag1$", "Quotes", "Count of " + _Q + " with creation_dt in M-1."),
    (r"quotes_value_lag1$", "Quotes", "Sum of quote_net_amount of quote versions created in M-1."),
    (r"quotes_n_roll_mean3$", "Quotes", "Mean monthly count of quote versions created in M-3 ... M-1."),
    (r"quotes_value_roll_mean3$", "Quotes", "Mean monthly quote_net_amount of quote versions created in M-3 ... M-1."),
    (r"new_opps_n_lag1$", "Opportunities", "Count of opportunities with crt_4_dt (opportunity created) in M-1."),
    (r"new_opps_value_lag1$", "Opportunities", "Sum of total_opportunity_value_close_dt_usd of opportunities created in M-1."),
    (r"conv_rate_n_(\d+)m$", "Conversion",
     "Conversions (orders = quote version x order day, dated before M; a repeat order counts again) of the quote versions created in "
     "M-L-{0} ... M-L-1, divided by the number of those quote versions. L = conversion lag (CONVERSION_LAG), so every quote counted "
     "had at least L months to convert. Can exceed 1 when quotes order repeatedly."),
    (r"conv_rate_value_(\d+)m$", "Conversion",
     "Same quotes as conv_rate_n_{0}m, by value: quote_net_amount of quotes with at least one order before M / quote_net_amount of all of them "
     "(a quote's value is counted once; repeat-order value is in realization)."),
    (r"days_to_order_mean_(\d+)m$", "Conversion time",
     "Mean days from quote creation_dt to the order date, over every conversion (repeat orders included) dated M-{0} ... M-1."),
    (r"days_to_order_median_(\d+)m$", "Conversion time", "Median of the same days as days_to_order_mean_{0}m."),
    (r"realization_(\d+)m$", "Realization",
     "Sum of net_amount_usd of orders in M-{0} ... M-1 / sum of quote_net_amount of the quote versions those orders came from."),
    (r"recent_quotes_value$", "Conversion", "Sum of quote_net_amount of quote versions created in M-max(L,1) ... M-1 (still inside their conversion lag)."),
    (r"pipeline_implied_value$", "Conversion", "recent_quotes_value x conv_rate_value_12m x realization_12m: order value the recent quotes should bring."),
    (r"opp_conv_rate_n_(\d+)m$", "Opportunities",
     "Conversions (orders dated before M, repeat orders included) of the opportunities created in M-L_opp-{0} ... M-L_opp-1, divided by "
     "the number of those opportunities. L_opp = opportunity conversion lag (same rule as L, on opportunity creation date crt_4_dt)."),
    (r"opp_conv_rate_value_(\d+)m$", "Opportunities",
     "Same opportunities as opp_conv_rate_n_{0}m, weighted by total_opportunity_value_close_dt_usd. Needs USE_OPP_VALUE."),
    (r"opp_realization_(\d+)m$", "Opportunities",
     "Sum of net_amount_usd of orders in M-{0} ... M-1 / sum of opportunity value of the opportunities those orders came from. Needs USE_OPP_VALUE."),
    (r"opp_days_to_order_mean_(\d+)m$", "Opportunities",
     "Mean days from opportunity creation (crt_4_dt) to the order date, over every conversion (repeat orders included) dated M-{0} ... M-1."),
    (r"quotes_per_opp_12m$", "Opportunities", "Mean number of quote versions per opportunity, opportunities created in M-12 ... M-1."),
    (r"opp_days_to_first_quote_12m$", "Opportunities", "Mean days from opportunity creation to its first quote, opportunities created in M-12 ... M-1."),
    (r"open_opps_n$", "Opportunities", "Opportunities created in M-L_opp-1 ... M-1 with no order before M (still inside their conversion lag)."),
    (r"open_opps_n_lag(\d+)$", "Opportunities", "open_opps_n measured {0} months before M (as of start of M-{0}+1, strictly before M)."),
    (r"open_opps_value$", "Opportunities", "Sum of opportunity value of those open opportunities. Needs USE_OPP_VALUE."),
    (r"open_opps_value_lag(\d+)$", "Opportunities", "open_opps_value measured {0} months before M (as of start of M-{0}+1). Needs USE_OPP_VALUE."),
    (r"pipeline_momentum_3m$", "Opportunities", "3-month relative change in open_opps_value: (open_opps_value(M) - open_opps_value(M-3)) / open_opps_value(M-3). Needs USE_OPP_VALUE."),
    (r"opp_value_median_lag(\d+)$", "Opportunities", "Median positive opportunity value (total_opportunity_value_close_dt_usd > 0) for opportunities created in month M-{0}. Needs USE_OPP_VALUE."),
    (r"fresh_opp_recent_quote_value$", "Quotes", "Sum of quote_net_amount for quote versions created 0-30 days before M on recent opportunities created 0-90 days before M."),
    (r"old_opp_recent_quote_value$", "Quotes", "Sum of quote_net_amount for quote versions created 0-30 days before M on old opportunities created 180+ days before M."),
    (r"old_opp_recent_quote_n$", "Quotes", "Count of quote versions created 0-30 days before M on old opportunities created 180+ days before M."),
    (r"quotes_30d_per_opps_90d$", "Quotes", "Count of quote versions created 0-30 days before M / count of opportunities created 0-90 days before M."),
    (r"repeat_order_share_12m$", "Opportunities",
     "Orders in M-12 ... M-1 from an opportunity that had already ordered before / all orders in M-12 ... M-1."),
    (r"repeat_value_share_12m$", "Opportunities", "Same as repeat_order_share_12m, weighted by order value."),
    (r"opps_n_roll_mean(\d+)$", "Opportunities", "Mean monthly count of opportunities created in M-{0} ... M-1."),
    (r"opps_value_roll_mean(\d+)$", "Opportunities", "Mean monthly opportunity value created in M-{0} ... M-1. Needs USE_OPP_VALUE."),
    (r"discount_pct_(\d+)m$", "Discount", "-sum(discount_amount) / sum(list_price), ORDERS_DAILY_REF rows in M-{0} ... M-1 (discounts are negative)."),
    (r"discount_pct_mom_lag1$", "Discount", "Month-on-month change in monthly discount % from M-2 to M-1: disc_pct(M-1) - disc_pct(M-2) (lagged >= h months in design_matrix)."),
    (r"discount_value_lag1$", "Discount", "-sum(discount_amount) of ORDERS_DAILY_REF rows in M-1."),
    (r"asp_lag1$", "Pricing", "Average selling price in M-1: sum(net_amount_usd) / sum(quantity) from ORDERS_DAILY_REF (lagged >= h months in design_matrix)."),
    (r"asp_mom_lag1$", "Pricing", "Month-on-month % change in ASP from M-2 to M-1: (asp(M-1) - asp(M-2)) / asp(M-2) (lagged >= h months in design_matrix)."),
    (r"avg_list_price_lag1$", "Pricing", "Average list price per unit in M-1: sum(list_price) / sum(quantity) from ORDERS_DAILY_REF."),
    (r"avg_cost_price_lag1$", "Pricing", "Average unit cost in M-1: sum(final_total_cost) / sum(quantity) from ORDERS_DAILY_REF."),
    (r"gm_pct_(\d+)m$", "Gross margin", "sum(final_gross_margin) / sum(net_amount_usd), ORDERS_DAILY_REF rows in M-{0} ... M-1."),
    (r"gm_value_lag1$", "Gross margin", "sum(final_gross_margin) of ORDERS_DAILY_REF rows in M-1."),
    (r"gm_value_roll12$", "Gross margin", "sum(final_gross_margin) of ORDERS_DAILY_REF rows in M-12 ... M-1."),
    (r"avg_order_size_12m$", "Mix", "Sum of order value / number of orders (opportunity x day) in M-12 ... M-1."),
    (r"server_share_12m$", "Mix", "net_amount_usd with mtrl_mstr_mtrl_grp_cd = SERVER / all net_amount_usd, M-12 ... M-1."),
    (r"very_frequent_share_12m$", "Mix", "net_amount_usd with entity_tier containing 'Very Frequent' / all net_amount_usd, M-12 ... M-1."),
    (r"order_value$", "Target", "Sum of net_amount_usd in ORDERS_DAILY_REF for month M (actual)."),
    (r"target_value$", "Target", "Monthly target forecasted by every model: when MONTH_TARGET = 'sum', order_value after OUTLIER_ACTION (tag = unchanged, cap = outlier orders cut to the fence, exclude = outlier orders removed); when MONTH_TARGET = 'p90', 90th percentile of each month's individual order values."),
    (r"n_orders$", "Target", "Number of orders (opportunity x order day) in month M."),
    (r"outlier_n$", "Target", "Number of outlier orders in month M."),
    (r"outlier_value$", "Target", "Value of outlier orders in month M."),
    (r"order_value_clean$", "Target", "order_value minus the ONE_OFF_ORDERS removed in full in month M. Used as the actual total in Total metrics."),
    (r"addback_removed$", "Target", "Monthly outlier amount eligible for expected_addback (excludes ONE_OFF_ORDERS; 0 when MONTH_TARGET = 'p90' or OUTLIER_ACTION = 'tag')."),
]


def feature_catalogue(columns) -> pd.DataFrame:
    """One row per feature: group and the exact calculation. M = the month the row describes."""
    rows = []
    for c in columns:
        for pat, group, calc in FEATURE_RULES:
            m = re.fullmatch(pat, c)
            if m:
                rows.append({"Feature": c, "Group": group, "Calculation": calc.format(*m.groups())})
                break
        else:
            rows.append({"Feature": c, "Group": "Other", "Calculation": ""})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 3. Design matrix for horizon h (direct forecasting)
# --------------------------------------------------------------------------------------
def seasonal_baseline(y: pd.Series, origin: pd.Timestamp, target: pd.Timestamp) -> float:
    """Average of the last 4 months in the same position of the (fiscal) quarter as `target`, known at `origin`."""
    k = [target - pd.DateOffset(months=3 * i) for i in range(1, 9)]
    known = [m for m in k if m <= origin and m in y.index and pd.notna(y.get(m))]
    return float(np.mean([y[m] for m in known[:4]])) if len(known) >= 2 else np.nan


META_COLS = ["origin", "h", "y", "order_value", "level"]

# Dollar-denominated features in the design matrix: divided by the origin level when TARGET_MODE == "ratio"
# (excludes dollar-weighted rates/shares such as conv_rate_value_*, opp_conv_rate_value_*, repeat_value_share_12m).
DOLLAR_PATTERN = re.compile(
    r"^(seasonal_baseline|target_value_.*|quotes_value_.*|new_opps_value_.*|recent_quotes_value|"
    r"pipeline_implied_value|open_opps_value.*|opps_value_.*|opp_value_median_.*|"
    r"fresh_opp_recent_quote_value|old_opp_recent_quote_value|avg_order_size_12m|(gm|discount)_value_.*)$"
)


def dollar_columns(columns) -> list[str]:
    """Dollar-denominated feature columns in the design matrix (scaled by the origin level in ratio mode)."""
    return [c for c in columns if c not in META_COLS and DOLLAR_PATTERN.fullmatch(c)]


def origin_columns(feat: pd.DataFrame) -> list[str]:
    """Features read from the origin: everything except targets and calendar (calendar is taken for the target month)."""
    return [c for c in feat.columns if c not in TARGET_COLS and c not in CALENDAR_COLS]


def design_matrix(feat: pd.DataFrame, h: int) -> pd.DataFrame:
    """
    One row per TARGET month M, forecast from ORIGIN T = M - h (the last month with actuals).
      - calendar features describe the target month M (always known)
      - lag-12 features come from M-12 (known because h <= 6 < 12)
      - every other feature comes from feature row T+1, which only uses data up to T
      - when TARGET_MODE == "ratio", y and all dollar-denominated features are divided by `level`,
        the plain LEVEL_WINDOW-month mean of target_value ending at origin T (uses only months <= T)
    """
    if TARGET_MODE not in ("raw", "ratio"):
        raise ValueError(f"TARGET_MODE must be 'raw' or 'ratio', got {TARGET_MODE!r}")
    y = feat["target_value"]
    lvl = y.rolling(LEVEL_WINDOW, min_periods=LEVEL_WINDOW).mean()
    lvl = lvl.where(lvl > 0)
    first = feat.index.min()
    cal = fiscal_calendar(feat.index)
    org = origin_columns(feat)
    rows = []
    for M in pd.date_range(first + pd.DateOffset(months=12), feat.index.max(), freq="MS"):
        T = M - pd.DateOffset(months=h)
        r = {"target_month": M, "origin": T, "h": h}
        r.update({c: cal.at[M, c] for c in cal.columns if c not in ("calendar_month", "fiscal_year")})
        r["trend"] = (M.year - first.year) * 12 + M.month - first.month
        r["seasonal_baseline"] = seasonal_baseline(y, T, M)
        r["target_value_lag12_target"] = y.get(M - pd.DateOffset(months=12), np.nan)
        r["n_orders_lag12_target"] = feat["n_orders"].get(M - pd.DateOffset(months=12), np.nan)
        row_T1 = T + pd.DateOffset(months=1)
        r.update({c: feat.at[row_T1, c] for c in org})
        r["level"] = lvl.get(T, np.nan)
        r["y"] = y.get(M, np.nan)
        r["order_value"] = feat["order_value"].get(M, np.nan)
        rows.append(r)
    X = pd.DataFrame(rows).set_index("target_month")
    num = X.columns.drop("origin")
    X[num] = X[num].astype(float)
    if TARGET_MODE == "ratio":
        dcols = dollar_columns(X.columns)
        X[dcols] = X[dcols].div(X["level"], axis=0)
        X["y"] = X["y"] / X["level"]
    return X


# --------------------------------------------------------------------------------------
# 4. Feature selection (per origin, training months only)
# --------------------------------------------------------------------------------------
def training_rows(X: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Rows a model may learn from at `origin`: target months up to the origin (their actuals are known)."""
    tr = X[(X.index <= origin) & X["y"].notna()]
    return tr[tr.index >= to_month(TRAIN_START)] if TRAIN_START else tr


def select_features(train: pd.DataFrame, k: int | None = None) -> tuple[list[str], pd.Series]:
    """
    Rank every candidate feature by |Spearman correlation| with y on the TRAINING rows only, then take the
    top k, skipping one that is more than MAX_FEATURE_CORR correlated with a feature already picked.
    Candidates are all features in the design matrix: each is known at the forecast origin, so none leaks.
    Returns (chosen features, |correlation| of every candidate).
    """
    k = TOP_K_FEATURES if k is None else k
    cands = [c for c in train.columns if c not in META_COLS]
    cands = [c for c in cands if train[c].notna().mean() >= 1 - MAX_NULL_SHARE
             and train[c].nunique() > 1 and not np.isclose(train[c].min(), train[c].max(), rtol=1e-9, atol=1e-12)]
    corr = train[cands].corrwith(train["y"], method="spearman").abs().dropna().sort_values(ascending=False)
    chosen = []
    for c in corr.index:
        if len(chosen) == k:
            break
        if chosen and train[chosen].corrwith(train[c], method="spearman").abs().max() > MAX_FEATURE_CORR:
            continue
        chosen.append(c)
    # keep enough complete rows: drop the emptiest chosen feature until MIN_TRAIN_ROWS rows are complete
    while chosen and len(train.dropna(subset=chosen)) < MIN_TRAIN_ROWS:
        chosen.remove(train[chosen].isna().sum().idxmax())
    return chosen, corr


def selected_features(designs: dict, origin: pd.Timestamp, h: int):
    """Cached selection for (origin, h). Returns (features, complete training rows, correlations)."""
    cache = designs.setdefault("_sel", {})
    if (origin, h) not in cache:
        train = training_rows(designs[h], origin)
        cols, corr = select_features(train)
        cache[(origin, h)] = (cols, train.dropna(subset=cols + ["y"]), corr)
    return cache[(origin, h)]


def make_designs(feat: pd.DataFrame) -> dict:
    return {h: design_matrix(feat, h) for h in range(1, max(APPROACHES.values()) + 1)}


def selection_log(designs: dict) -> pd.DataFrame:
    """Which features were chosen at every origin and horizon, with their rank and correlation."""
    rows = []
    for (T, h), (cols, train, corr) in designs.get("_sel", {}).items():
        for rank, c in enumerate(cols, start=1):
            rows.append(dict(model="ML", origin=T, h=h, rank=rank, feature=c, abs_spearman=corr[c], train_rows=len(train)))
    for T, (cols, corr, n) in designs.get("_sx", {}).items():          # SARIMAX: one choice for all horizons (h = 0)
        for rank, c in enumerate(cols, start=1):
            rows.append(dict(model="SARIMAX", origin=T, h=0, rank=rank, feature=c, abs_spearman=corr[c], train_rows=n))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 5. The models (12): baseline, 3 time-series, SARIMAX with features, 7 machine-learning
# --------------------------------------------------------------------------------------
# Each model answers: "given everything known at `origin`, what is target_value in months origin+1 ... origin+H?"
# Time-series models forecast all H months from one fit. ML models use one direct model per h.

def model_seasonal_baseline(feat, origin, H, **_):
    y = feat["target_value"]
    return [seasonal_baseline(y, origin, origin + pd.DateOffset(months=h)) for h in range(1, H + 1)]


def _diff_order(y_log: pd.Series, alpha: float = 0.05) -> int:
    """KPSS level-stationarity test on training history `y_log`: return d=1 if non-stationary (p < alpha), else d=0."""
    s = y_log.dropna()
    if len(s) < 12:
        return 0
    try:
        _, pval, _, _ = kpss(s, regression="c", nlags="auto")
        return 1 if pval < alpha else 0
    except Exception:
        return 0


def fit_arima(y_log):
    """Pick d in {0, 1} via KPSS, then pick the ARIMA(p,d,q) with the lowest AIC (p, q in 0..2). Own history only."""
    d = _diff_order(y_log)
    trend = "n" if d else "c"
    orders = [(p, d, q) for p in range(3) for q in range(3) if p + q + d > 0]
    best = None
    for order in orders:
        try:
            fit = ARIMA(y_log, order=order, trend=trend).fit()
        except Exception:
            continue
        if best is None or fit.aic < best.aic:
            best = fit
    return best


def _history(feat, origin):
    return np.log1p(feat.loc[:origin, "target_value"].dropna())


def model_arima(feat, origin, H, **_):
    return list(np.expm1(fit_arima(_history(feat, origin)).forecast(H).values))


def fit_ets(y_log):
    """Holt-Winters exponential smoothing on log values (3-month season): pick damped vs undamped trend by lowest AICc."""
    best = None
    for damped in (True, False):
        try:
            fit = ExponentialSmoothing(y_log, trend="add", damped_trend=damped,
                                       seasonal="add", seasonal_periods=3).fit()
        except Exception:
            continue
        score = getattr(fit, "aicc", fit.aic)
        if best is None or score < getattr(best, "aicc", best.aic):
            best = fit
    return best


def model_ets(feat, origin, H, **_):
    return list(np.expm1(fit_ets(_history(feat, origin)).forecast(H).values))


def fit_sarima(y_log):
    """Seasonal ARIMA(1,d,0)(1,0,0)[3] on log values, with d in {0, 1} chosen by KPSS test."""
    d = _diff_order(y_log)
    return SARIMAX(y_log, order=(1, d, 0), seasonal_order=(1, 0, 0, 3), trend="n" if d else "c").fit(disp=False)


def model_sarima(feat, origin, H, **_):
    return list(np.expm1(fit_sarima(_history(feat, origin)).forecast(H).values))


# ---- SARIMAX: SARIMA + a few features (exogenous variables) ----
# A feature must be supplied for every month forecast. Calendar flags are known ahead. Every other feature is
# known only for the month after the origin (row T+1, built from data up to T), so it is held at that value
# for the later months ("frozen at the origin").
SARIMAX_CALENDAR = ["is_fy_end", "ai_era"]     # calendar candidates (the 3-month season is already in the model)
# Short lags and 3-month features follow the quarter pattern: frozen at the origin they would repeat one month's
# level for 6 months (and the seasonal part of the model already covers them). Only slow-moving features are used.
SARIMAX_EXCLUDE = r".*(_lag\d+|_same_mq_mean|_roll_mean3|_3m|_30d.*|_recent_quote_.*)$"
# Features built only from past order value or order counts (SARIMAX already has the order history itself)
ORDER_ONLY = r"(target_value|n_orders|outlier_n)_.*|avg_order_size_12m"


def sarimax_inputs(feat, origin, designs=None):
    """y (log) and the SARIMAX_K features chosen on the months up to `origin` (|Spearman| with y, like select_features)."""
    y = _history(feat, origin)
    cands = [c for c in origin_columns(feat) if not re.fullmatch(SARIMAX_EXCLUDE, c)
             and not (SARIMAX_NO_ORDER_FEATURES and re.fullmatch(ORDER_ONLY, c))]
    cands += [c for c in SARIMAX_CALENDAR if c in feat.columns]
    train = feat.loc[y.index, cands].assign(y=y)
    if TRAIN_START:
        train = train[train.index >= to_month(TRAIN_START)]
    cols, corr = select_features(train, k=SARIMAX_K)
    X = feat.loc[train.index, cols]
    start = X.notna().all(axis=1).idxmax() if len(cols) else train.index[0]   # first month with every feature filled
    X, y = X.loc[start:].ffill(), y.loc[start:]
    if designs is not None:
        designs.setdefault("_sx", {})[origin] = (cols, corr, len(y))
    return y, X, cols


def fit_sarimax(y_log, X):
    """SARIMA(1,d,0)(1,0,0)[3] + standardized exogenous features, with d in {0, 1} chosen by KPSS test."""
    d = _diff_order(y_log)
    mu, sd = X.mean(), X.std().replace(0, 1).fillna(1)
    fit = SARIMAX(y_log, exog=(X - mu) / sd if len(X.columns) else None, order=(1, d, 0),
                  seasonal_order=(1, 0, 0, 3), trend="n" if d else "c").fit(disp=False)
    return fit, mu, sd


def model_sarimax(feat, origin, H, designs=None, **_):
    y, X, cols = sarimax_inputs(feat, origin, designs)
    try:
        fit, mu, sd = fit_sarimax(y, X)
    except Exception:
        return [np.nan] * H
    future = pd.date_range(origin + pd.DateOffset(months=1), periods=H, freq="MS")
    cal = fiscal_calendar(future)
    Xf = pd.DataFrame({c: cal[c] if c in cal.columns else feat.at[origin + pd.DateOffset(months=1), c] for c in cols},
                      index=future)
    Xf = Xf.fillna(X.iloc[-1]) if len(cols) else None
    return list(np.expm1(fit.forecast(H, exog=(Xf - mu) / sd if len(cols) else None).values))


# ---- machine-learning model makers (features chosen by select_features) ----
def make_linear():
    return make_pipeline(StandardScaler(), LinearRegression())


def make_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))


def make_forest():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5, random_state=0)


def make_boosting():
    return GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)


def make_xgboost():
    return XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=3, random_state=0, n_jobs=1, verbosity=0)


def make_lightgbm():
    # small data: few leaves, small minimum leaf size, otherwise LightGBM refuses to split
    return LGBMRegressor(n_estimators=200, num_leaves=4, max_depth=2, learning_rate=0.05, min_child_samples=5,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, n_jobs=1, verbose=-1)


def make_catboost():
    return CatBoostRegressor(iterations=300, depth=3, learning_rate=0.05, random_seed=0, verbose=0,
                             thread_count=1, allow_writing_files=False)


ML_MAKERS = {
    "Linear regression": make_linear,
    "Ridge": make_ridge,
    "Random forest": make_forest,
    "Gradient boosting": make_boosting,
    "XGBoost": make_xgboost,
    "LightGBM": make_lightgbm,
    "CatBoost": make_catboost,
}
TS_FITTERS = {"ARIMA": fit_arima, "ETS": fit_ets, "SARIMA": fit_sarima}   # univariate time-series models


def _sample_weights(index: pd.DatetimeIndex, origin: pd.Timestamp) -> np.ndarray | None:
    """Exponential recency weights with half-life RECENCY_HALFLIFE (months) relative to `origin`. None = equal weights."""
    if not RECENCY_HALFLIFE:
        return None
    age = np.maximum(0.0, np.asarray((origin.year - index.year) * 12 + (origin.month - index.month), dtype=float))
    return np.asarray(np.power(0.5, age / float(RECENCY_HALFLIFE)), dtype=float)


def _fit_ml(make_model, X: pd.DataFrame, y: pd.Series, weights: np.ndarray | None = None):
    model = make_model()
    if weights is None:
        return model.fit(X, y)
    if hasattr(model, "steps"):
        step = model.steps[-1][0]
        return model.fit(X, y, **{f"{step}__sample_weight": weights})
    return model.fit(X, y, sample_weight=weights)


def _ml_model(make_model):
    def predict(feat, origin, H, designs):
        preds = []
        for h in range(1, H + 1):
            cols, train, _ = selected_features(designs, origin, h)
            if len(train) < MIN_TRAIN_ROWS or not cols:
                preds.append(np.nan)           # not enough complete months yet: no forecast
                continue
            w = _sample_weights(train.index, origin)
            model = _fit_ml(make_model, train[cols], train["y"], w)
            target = origin + pd.DateOffset(months=h)
            pred = float(model.predict(designs[h].loc[[target], cols].fillna(train[cols].median()))[0])
            if TARGET_MODE == "ratio":
                lvl = designs[h].at[target, "level"]
                pred = pred * lvl if pd.notna(lvl) else np.nan
            preds.append(pred)
        return preds
    return predict


MODELS = {
    "Seasonal baseline": model_seasonal_baseline,
    "ARIMA": model_arima,
    "ETS": model_ets,
    "SARIMA": model_sarima,
    "SARIMAX": model_sarimax,
    **{name: _ml_model(maker) for name, maker in ML_MAKERS.items()},
}

MODEL_INFO = {
    "Seasonal baseline": ("Simple rule", "Average of the last 4 months in the same position of the fiscal quarter (quarter-end months Jan/Apr/Jul/Oct together). The benchmark every model must beat."),
    "ARIMA": ("Time series, own history only", "ARIMA(p,d,q) on log values: d in {0, 1} chosen by KPSS stationarity test at each origin, then (p, q) picked by lowest AIC. Own history only, no seasonality."),
    "ETS": ("Time series", "Holt-Winters exponential smoothing on log values with 3-month (fiscal quarter) season: chooses damped vs undamped additive trend by lowest AICc at each origin."),
    "SARIMA": ("Time series", "Seasonal ARIMA(1,d,0)(1,0,0)[3] on log values, with d in {0, 1} chosen by KPSS test at each origin so level shifts do not revert to older years."),
    "SARIMAX": ("Time series with features", "The KPSS-differenced SARIMA model plus up to SARIMAX_K (default 3) slow-moving features most correlated with order value (6- and 12-month windows, rates, shares; no features built only from past orders; chosen at each origin on training months only). Calendar flags are known ahead; other features are held at their value at the origin."),
    "Linear regression": ("Machine learning, linear", "Ordinary least squares on the selected features, with no penalty. Shows what happens without shrinkage."),
    "Ridge": ("Machine learning, linear", "Linear regression with a penalty that shrinks weak features (strength chosen by cross-validation)."),
    "Random forest": ("Machine learning, trees", "Average of 200 decision trees, each on a random sample of rows/features."),
    "Gradient boosting": ("Machine learning, trees", "scikit-learn: 200 shallow trees added one after another, each correcting the previous errors."),
    "XGBoost": ("Machine learning, trees", "Regularised gradient boosting (XGBoost library), depth-2 trees, row and column sampling."),
    "LightGBM": ("Machine learning, trees", "Fast leaf-wise gradient boosting (LightGBM library), limited to 4 leaves for small data."),
    "CatBoost": ("Machine learning, trees", "Gradient boosting with symmetric trees (CatBoost library), robust to overfitting on small data."),
}


# --------------------------------------------------------------------------------------
# 6. Backtest: rolling origin over the chosen test months
# --------------------------------------------------------------------------------------
def backtest_months(last_actual: pd.Timestamp, months=None) -> pd.DatetimeIndex:
    """The months to forecast and score. `months` (or BACKTEST_MONTHS) if given, else the last N_BACKTEST_MONTHS."""
    months = months if months is not None else BACKTEST_MONTHS
    if months:
        idx = pd.DatetimeIndex(sorted({to_month(m) for m in months}))
        return idx[idx <= last_actual]
    return pd.date_range(last_actual - pd.DateOffset(months=N_BACKTEST_MONTHS - 1), last_actual, freq="MS")


def run_backtest(feat: pd.DataFrame, last_actual: pd.Timestamp, months=None, progress=None) -> pd.DataFrame:
    """
    TEST : every test month M is forecast from every origin T = M - h (h = 1 ... 6). At each origin the model
           (and its feature selection) is refit on ALL data up to T, exactly as it would be in real use.
    TRAIN: at the first origin (the month before the first test month), each model's in-sample fit on the
           months it was trained on. Compared with TEST it shows overfitting.
    """
    if MONTH_TARGET not in ("sum", "p90"):
        raise ValueError(f"MONTH_TARGET must be 'sum' or 'p90', got {MONTH_TARGET!r}")
    actual_total_col = "order_value_clean" if MONTH_TARGET == "sum" else "target_value"
    S = backtest_months(last_actual, months)
    Hmax = max(APPROACHES.values())
    designs = make_designs(feat)
    origins = sorted({M - pd.DateOffset(months=h) for M in S for h in range(1, Hmax + 1)})
    out = []

    steps, done = len(MODELS) * len(origins), 0
    for name, fn in MODELS.items():
        for T in origins:
            hs = [h for h in range(1, Hmax + 1) if T + pd.DateOffset(months=h) in S]
            preds = fn(feat, T, max(hs), designs=designs)
            add = expected_addback(feat, T)
            for h in hs:
                M = T + pd.DateOffset(months=h)
                p = preds[h - 1]
                out.append(dict(model=name, set="test", origin=T, h=h, target_month=M, pred=p,
                                addback=add, pred_total=p + add,
                                actual=feat.at[M, "target_value"], actual_total=feat.at[M, actual_total_col]))
            done += 1
            if progress:
                progress(done / steps, f"{name}: origin {T:%b %Y}")

    T0 = S[0] - pd.DateOffset(months=1)           # train fit = the model as it stood before the first test month
    for name in MODELS:
        for h in range(1, Hmax + 1):
            if name in ML_MAKERS:
                cols, fit_rows, _ = selected_features(designs, T0, h)
                if len(fit_rows) < MIN_TRAIN_ROWS or not cols:
                    continue
                w = _sample_weights(fit_rows.index, T0)
                model = _fit_ml(ML_MAKERS[name], fit_rows[cols], fit_rows["y"], w)
                preds = pd.Series(model.predict(fit_rows[cols]), index=fit_rows.index)
                if TARGET_MODE == "ratio":
                    preds = preds * fit_rows["level"]
            elif name == "Seasonal baseline":
                tr = training_rows(designs[h], T0)
                preds = pd.Series({M: seasonal_baseline(feat["target_value"], M - pd.DateOffset(months=h), M)
                                   for M in tr.index}).dropna()
            elif name == "SARIMAX":
                tr = training_rows(designs[h], T0)
                y, X, _ = sarimax_inputs(feat, T0)
                fit, _, _ = fit_sarimax(y, X)
                d = fit.model.k_diff
                preds = np.expm1(fit.fittedvalues.iloc[d:]).reindex(tr.index).dropna()
            else:   # ARIMA / ETS / SARIMA: in-sample one-step fitted values
                tr = training_rows(designs[h], T0)
                fit = TS_FITTERS[name](_history(feat, T0))
                d = getattr(getattr(fit, "model", None), "k_diff", 0)
                preds = np.expm1(fit.fittedvalues.iloc[d:]).reindex(tr.index).dropna()
            for M, p in preds.items():
                orig = M - pd.DateOffset(months=h)
                add = expected_addback(feat, orig)
                out.append(dict(model=name, set="train", origin=orig, h=h, target_month=M,
                                pred=p, addback=add, pred_total=p + add,
                                actual=feat.at[M, "target_value"], actual_total=feat.at[M, actual_total_col]))
    bt = pd.DataFrame(out)
    bt.attrs["selection"] = selection_log(designs).to_dict("records")   # attrs hold plain data only
    return bt


# --------------------------------------------------------------------------------------
# 7. Scoring
# --------------------------------------------------------------------------------------
METRICS = ["MAE", "MAPE", "RMSE", "WAPE", "Bias", "R2"]


def _metrics(pred, actual):
    """
    MAE  : average absolute miss ($)
    MAPE : average of |miss| / actual (%). Months with tiny actuals blow this up, so read it with care.
    RMSE : square-root of the average squared miss ($). Punishes big misses more than MAE.
    WAPE : total |miss| / total actual (%). Like MAPE but weighted by size, so small months don't dominate.
    Bias : total (forecast - actual) / total actual (%). + = too high overall, - = too low.
    R2   : 1 - squared error / variance of actual. 1 = perfect, 0 = no better than the average, < 0 = worse.
    """
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    ok = ~(np.isnan(pred) | np.isnan(actual))      # skip months a model could not forecast
    pred, actual = pred[ok], actual[ok]
    if len(pred) == 0:
        return {k: np.nan for k in METRICS}
    err = pred - actual
    pos = actual > 0
    sst = ((actual - actual.mean()) ** 2).sum()
    return {
        "MAE": np.abs(err).mean(),
        "MAPE": (np.abs(err[pos]) / actual[pos]).mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "WAPE": np.abs(err).sum() / actual.sum(),
        "Bias": err.sum() / actual.sum(),
        "R2": 1 - (err ** 2).sum() / sst if sst > 0 else np.nan,
    }


def _approach_rows(bt: pd.DataFrame, approach: str):
    """Approach H = forecasts 1 ... H months ahead. Every model is scored on the same (test month, h) pairs."""
    d = bt[bt["h"] <= APPROACHES[approach]]
    return d[d["set"] == "train"].dropna(subset=["pred"]), d[d["set"] == "test"]


def metrics_table(bt: pd.DataFrame, approach: str) -> pd.DataFrame:
    """All six metrics for every model, on train and on test. Columns: (metric, set)."""
    train, test = _approach_rows(bt, approach)
    rows = {}
    for name in MODELS:
        tr, te = train[train["model"] == name], test[test["model"] == name]
        m_tr, m_te = _metrics(tr["pred"], tr["actual"]), _metrics(te["pred"], te["actual"])
        rows[name] = {**{(k, "Train"): v for k, v in m_tr.items()}, **{(k, "Test"): v for k, v in m_te.items()}}
    t = pd.DataFrame(rows).T
    t.columns = pd.MultiIndex.from_tuples(t.columns, names=["Metric", "Set"])
    return t[[(m, s) for m in METRICS for s in ("Train", "Test")]]


def score_table(bt: pd.DataFrame, approach: str) -> pd.DataFrame:
    """
    Comparison table for one approach, ranked by TEST MAPE on target_value (the base/capped series, so
    every model is judged fairly without random mega-deal timing skewing rankings). Also reports
    Total WAPE and Total bias (base + expected outlier add-back vs total order_value).
    """
    train, test = _approach_rows(bt, approach)
    has_total = "pred_total" in test.columns and _use_addback()
    rows = []
    for name in MODELS:
        tr, te = train[train["model"] == name], test[test["model"] == name]
        r_tr, r_te = _metrics(tr["pred"], tr["actual"]), _metrics(te["pred"], te["actual"])
        row = {
            "Model": name,
            "Train MAPE": r_tr["MAPE"],
            "Test MAPE": r_te["MAPE"],
            "Gap (test / train)": r_te["MAPE"] / r_tr["MAPE"],
            "Test MAE ($M)": r_te["MAE"] / 1e6,
            "Test RMSE ($M)": r_te["RMSE"] / 1e6,
            "Test WAPE": r_te["WAPE"],
            "Test bias": r_te["Bias"],
            "Train R2": r_tr["R2"],
            "Test R2": r_te["R2"],
            "Test forecasts": int(te["pred"].notna().sum()),
        }
        if has_total:
            r_tot = _metrics(te["pred_total"], te["actual_total"])
            row["Total WAPE"] = r_tot["WAPE"]
            row["Total bias"] = r_tot["Bias"]
        rows.append(row)
    t = pd.DataFrame(rows).set_index("Model")
    t["Rank"] = t["Test MAPE"].rank(method="first", na_option="bottom").astype(int)
    return t.sort_values("Rank")


def overfit_threshold(t: pd.DataFrame) -> float:
    """
    Gap (test / train MAPE) above which a model counts as overfitting.
    The test months can sit at a different level than the training months, which raises every model's gap.
    The seasonal baseline cannot memorise anything, so its gap measures that change; a model whose gap is
    OVERFIT_FACTOR x larger has memorised the training months.
    """
    return OVERFIT_FACTOR * max(1.0, t.loc["Seasonal baseline", "Gap (test / train)"])


def overfit_models(t: pd.DataFrame) -> list[str]:
    return t.index[t["Gap (test / train)"] > overfit_threshold(t)].tolist()


def summary_table(bt: pd.DataFrame) -> pd.DataFrame:
    """Test MAPE for every model x approach."""
    return pd.DataFrame({a: score_table(bt, a)["Test MAPE"] for a in APPROACHES}).loc[list(MODELS)]


# --------------------------------------------------------------------------------------
# 8. Final forecast
# --------------------------------------------------------------------------------------
def forecast_origin(last_actual: pd.Timestamp, origin=None) -> pd.Timestamp:
    o = origin if origin is not None else FORECAST_ORIGIN
    return min(to_month(o), last_actual) if o else last_actual


def final_forecast(feat: pd.DataFrame, last_actual: pd.Timestamp, bt: pd.DataFrame, origin=None) -> pd.DataFrame:
    """
    Forecast the months after `origin` (FORECAST_ORIGIN, default the last actual month) with the best model
    (lowest test MAPE) of each approach, using only data up to the origin.
    When ADD_BACK_OUTLIERS is True (and OUTLIER_ACTION != "tag"), `forecast = base_forecast + addback`
    gives the Total forecast (capped/base forecast + trailing OUTLIER_WINDOW-month expected excess/outlier
    amount known at origin T), and actuals/ranges are on the matching total scale.
    Intervals (`low`, `high`) are the 10th-90th percentiles of % test errors at the same h applied to `forecast`,
    and `forecast_adj = forecast * (1 + median % test error)` is the median-adjusted forecast (so `low <= forecast_adj <= high`
    always holds, with the raw `forecast` shown right next to it).
    If the origin is before the last actual month, the actuals are shown next to the forecast.
    """
    T = forecast_origin(last_actual, origin)
    designs = make_designs(feat)
    use_total = _use_addback()
    add = expected_addback(feat, T)
    out = []
    for approach, H in APPROACHES.items():
        best = score_table(bt, approach).index[0]
        preds = MODELS[best](feat, T, H, designs=designs)
        test = bt[(bt["model"] == best) & (bt["set"] == "test")]
        for h, p in enumerate(preds, start=1):
            M = T + pd.DateOffset(months=h)
            th = test[test["h"] == h]
            if use_total and "pred_total" in th.columns:
                p_out = p + add
                pct = ((th["actual_total"] - th["pred_total"]) / th["pred_total"]).dropna()
                act = feat["order_value_clean"].get(M, np.nan) if M <= last_actual else np.nan
            else:
                p_out = p
                pct = ((th["actual"] - th["pred"]) / th["pred"]).dropna()
                act = feat["target_value"].get(M, np.nan) if M <= last_actual else np.nan
            if len(pct):
                med = float(pct.median())
                low = max(0.0, p_out * (1 + float(pct.quantile(0.10))))
                adj = max(0.0, p_out * (1 + med))
                high = p_out * (1 + float(pct.quantile(0.90)))
            else:
                low = high = adj = np.nan
            out.append(dict(approach=approach, model=best, origin=T, h=h, month=M,
                            base_forecast=p, addback=add, forecast=p_out,
                            forecast_adj=adj, low=low, high=high,
                            actual=act,
                            actual_base=feat["target_value"].get(M, np.nan) if M <= last_actual else np.nan))
    for h in range(1, max(APPROACHES.values()) + 1):     # log the ML features at this origin even if no ML model won
        selected_features(designs, T, h)
    fc = pd.DataFrame(out)
    fc.attrs["selection"] = selection_log(designs).to_dict("records")
    return fc


# --------------------------------------------------------------------------------------
# 9. Diagnostics & comparisons (Items 4, 6, 7, 8)
# --------------------------------------------------------------------------------------
def backtest_detail_table(bt: pd.DataFrame, approach: str, h: int | None = None) -> pd.DataFrame:
    """
    Item 6: Forecast vs actual for every test month, one table per approach (using the approach's best model
    at horizon h = APPROACHES[approach] by default).
    Columns: target_month, origin, model, base_forecast, addback, total, adjusted, low, high,
             actual_total, actual_capped, error_pct, outside_range.
    Intervals use leave-one-out empirical 10th/50th/90th % errors at the same h (so low <= adjusted <= high).
    """
    h = APPROACHES[approach] if h is None else int(h)
    best = score_table(bt, approach).index[0]
    th = bt[(bt["set"] == "test") & (bt["model"] == best) & (bt["h"] == h)].sort_values("target_month")
    use_total = _use_addback() and "pred_total" in th.columns
    rows = []
    for _, r in th.iterrows():
        other = th[th["target_month"] != r["target_month"]]
        ref = other if len(other) >= 2 else th
        base = float(r["pred"])
        add = float(r["addback"]) if "addback" in r and pd.notna(r["addback"]) else 0.0
        tot = float(r["pred_total"]) if use_total else base
        act_tot = float(r["actual_total"])
        act_cap = float(r["actual"])
        if use_total:
            pct = ((ref["actual_total"] - ref["pred_total"]) / ref["pred_total"]).dropna()
            ref_actual = act_tot
        else:
            pct = ((ref["actual"] - ref["pred"]) / ref["pred"]).dropna()
            ref_actual = act_cap
        low = max(0.0, tot * (1 + float(pct.quantile(0.10)))) if len(pct) else np.nan
        adj = max(0.0, tot * (1 + float(pct.median()))) if len(pct) else np.nan
        high = tot * (1 + float(pct.quantile(0.90))) if len(pct) else np.nan
        err_pct = (tot - ref_actual) / ref_actual if ref_actual > 0 else np.nan
        outside = bool((ref_actual < low) or (ref_actual > high)) if pd.notna(low) and pd.notna(high) else False
        rows.append(dict(
            target_month=r["target_month"], origin=r["origin"], model=best,
            base_forecast=base, addback=add, total=tot, adjusted=adj,
            low=low, high=high, actual_total=act_tot, actual_capped=act_cap,
            error_pct=err_pct, outside_range=outside,
        ))
    return pd.DataFrame(rows)


def compare_addback_windows(feat: pd.DataFrame, bt: pd.DataFrame, windows=(12, 6)) -> pd.DataFrame:
    """
    Item 8: Compare trailing add-back windows (default 12m vs 6m) on Total MAPE / WAPE / Bias
    for the best model of each approach, using the existing backtest base predictions.
    """
    use_total = _use_addback()
    test = bt[bt["set"] == "test"].copy()
    last_actual = feat["target_value"].dropna().index.max()
    best_by_a = {a: score_table(bt, a).index[0] for a in APPROACHES}
    actual_col = "actual_total" if use_total else "actual"
    rows = []
    for w in windows:
        add_map = {T: expected_addback(feat, T, window=w) for T in test["origin"].unique()}
        tw = test.assign(pred_tot=test["pred"] + test["origin"].map(add_map))
        row = {"Window (months)": int(w), "Add-back at last actual ($M)": expected_addback(feat, last_actual, window=w) / 1e6}
        mapes = []
        for a, H in APPROACHES.items():
            sub = tw[(tw["model"] == best_by_a[a]) & (tw["h"] <= H)]
            m = _metrics(sub["pred_tot"], sub[actual_col])
            row[f"{a} Total MAPE"] = m["MAPE"]
            row[f"{a} Total Bias"] = m["Bias"]
            mapes.append(m["MAPE"])
        row["Mean Total MAPE"] = float(np.nanmean(mapes))
        rows.append(row)
    res = pd.DataFrame(rows)
    if len(res):
        if use_total:
            best_idx = res["Mean Total MAPE"].idxmin()
            res["Winner"] = ["Best" if i == best_idx else "" for i in res.index]
        else:
            res["Winner"] = "Add-back off"
    return res


def outlier_k_sensitivity(data: dict[str, pd.DataFrame], ks=(1.5, 2.0, 2.5), months=None, data_end=None,
                          existing: tuple[pd.DataFrame, pd.Timestamp, pd.DataFrame] | None = None,
                          progress=None) -> pd.DataFrame:
    """
    Item 4: Run OUTLIER_K sensitivity (default k = 1.5, 2.0, 2.5), reporting fence, orders capped,
    value capped (excess above fence), and best-model Test MAPE (capped & total) per approach.
    Optionally pass `existing=(feat, last_actual, bt)` to reuse the already-computed run for the current OUTLIER_K.
    """
    global OUTLIER_K
    orig_k = OUTLIER_K
    rows = []
    try:
        for idx_k, k in enumerate(ks):
            if existing is not None and np.isclose(float(k), float(orig_k)):
                feat_k, last_k, bt_k = existing
            else:
                OUTLIER_K = float(k)
                feat_k, last_k = build_features(data, test_months=months, data_end=data_end)
                bt_k = run_backtest(feat_k, last_k, months=months,
                                    progress=(lambda p, m, i=idx_k: progress((i + p) / len(ks), f"K={k}: {m}")) if progress else None)
            out_k = outlier_table(feat_k)
            hist_k = feat_k.loc[:last_k]
            exc_val = out_k["excess_value"].sum() if len(out_k) else 0.0
            out_val = out_k["order_value"].sum() if len(out_k) else 0.0
            row = {
                "OUTLIER_K": float(k),
                "Fence ($M)": feat_k.attrs["outlier_fence"] / 1e6,
                "Orders capped": len(out_k),
                "Value capped ($M)": exc_val / 1e6,
                "Outlier orders value ($M)": out_val / 1e6,
                "Capped % of value": exc_val / hist_k["order_value"].sum(),
            }
            use_total = _use_addback()
            for a in APPROACHES:
                st_a = score_table(bt_k, a)
                best = st_a.index[0]
                row[f"{a} Best"] = best
                row[f"{a} Test MAPE"] = st_a.loc[best, "Test MAPE"]
                sub = bt_k[(bt_k["set"] == "test") & (bt_k["model"] == best) & (bt_k["h"] <= APPROACHES[a])]
                row[f"{a} Total MAPE"] = _metrics(
                    sub["pred_total"] if use_total else sub["pred"],
                    sub["actual_total"] if use_total else sub["actual"],
                )["MAPE"]
            rows.append(row)
    finally:
        OUTLIER_K = orig_k
    return pd.DataFrame(rows)


def run_cutoff_holdout(data: dict[str, pd.DataFrame], data_end: str = "2026-06", months=None,
                       progress=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Item 7: Cut ALL three tables at `data_end` (e.g. '2026-06') before any calculation (fence, lags, level,
    add-back, features), backtest on the last N_BACKTEST_MONTHS up to `data_end` (Jan-Jun 2026), forecast from
    `data_end`, and compare the holdout months (Jul-Sep 2026) against true unclipped actuals.
    Returns (holdout_forecast, holdout_summary_mape, holdout_bt).
    """
    feat_cut, last_cut = build_features(data, test_months=months, data_end=data_end)
    bt_cut = run_backtest(feat_cut, last_cut, months=months, progress=progress)
    fc_cut = final_forecast(feat_cut, last_cut, bt_cut, origin=last_cut)
    # Attach true unclipped actuals from the full dataset for months after `data_end` (e.g. Jul-Sep 2026)
    feat_full, full_last = build_features(data, data_end=None)
    use_total = _use_addback()
    fc_cut["actual_total"] = fc_cut["month"].map(feat_full.loc[:full_last, "order_value_clean" if MONTH_TARGET == "sum" else "target_value"])
    fc_cut["actual_capped"] = fc_cut["month"].map(feat_full.loc[:full_last, "target_value"])
    fc_cut["actual"] = fc_cut["actual_total"] if use_total else fc_cut["actual_capped"]
    fc_cut["error_pct"] = (fc_cut["forecast"] - fc_cut["actual"]) / fc_cut["actual"]
    fc_cut["adj_error_pct"] = (fc_cut["forecast_adj"] - fc_cut["actual"]) / fc_cut["actual"]
    has_act = fc_cut["actual"].notna()
    fc_cut["outside_range"] = np.where(
        has_act, (fc_cut["actual"] < fc_cut["low"]) | (fc_cut["actual"] > fc_cut["high"]), np.nan
    )
    return fc_cut, summary_table(bt_cut), bt_cut


# --------------------------------------------------------------------------------------
# Settings check
# --------------------------------------------------------------------------------------
def settings_report(data: dict[str, pd.DataFrame], feat: pd.DataFrame, last_actual: pd.Timestamp) -> pd.DataFrame:
    """
    Check every setting against the data it is run on. Nothing here is hard-coded to the sample data:
    run it on the real tables and change any setting marked "Check" at the top of this file.
    """
    rows = []

    def add(setting, value, finding, ok, advice):
        rows.append({"Setting": setting, "Current value": value, "What the data shows": finding,
                     "Status": "OK" if ok else "Check", "If 'Check'": "" if ok else advice})

    cutoff = last_actual + pd.DateOffset(months=1)
    hist = feat.loc[:last_actual]
    last_day = data["odr"]["order_create_date"].max()
    add("Actuals end / DATA_END", f"{last_actual:%b %Y} (DATA_END = {DATA_END or 'None'})",
        f"last order date {last_day:%d %b %Y}; an incomplete last month is dropped automatically"
        + (f"; all tables clipped <= {DATA_END} before any calculation" if DATA_END else ""),
        True, "")

    S = backtest_months(last_actual)
    add("BACKTEST_MONTHS", ", ".join(f"{m:%b %Y}" for m in S) if BACKTEST_MONTHS else f"last {N_BACKTEST_MONTHS}: {S[0]:%b %Y} - {S[-1]:%b %Y}",
        f"{len(S)} test months x up to 6 horizons; each forecast is refit on data up to its own origin",
        len(S) >= 6, "Fewer than 6 test months: the metrics rest on very few forecasts. Add months if you can.")

    X1 = design_matrix(feat, 1)
    tr = training_rows(X1, S[0] - pd.DateOffset(months=1))
    cols, _ = select_features(tr)
    n_train = len(tr.dropna(subset=cols))
    add("Training months", f"TRAIN_START = {TRAIN_START or 'auto'}",
        f"{n_train} complete training months before the first test month ({tr.index.min():%b %Y} - {tr.index.max():%b %Y})",
        n_train >= 24, "Under 24 training months: the ML models have little to learn from. Use fewer features or an earlier TRAIN_START.")
    add("TOP_K_FEATURES", str(TOP_K_FEATURES), f"{n_train} training rows for {TOP_K_FEATURES} features ({n_train / TOP_K_FEATURES:.1f} rows per feature)",
        n_train >= 3 * TOP_K_FEATURES, f"Fewer than 3 rows per feature: lower TOP_K_FEATURES to about {max(3, n_train // 3)}.")
    if TARGET_MODE == "ratio":
        dcols = dollar_columns(X1.columns)
        add("TARGET_MODE / LEVEL_WINDOW", f"ratio, {LEVEL_WINDOW}m mean",
            f"ML models forecast target_value / plain {LEVEL_WINDOW}-month mean at origin T, then multiply back "
            f"({len(dcols)} dollar features divided by the same origin level)",
            LEVEL_WINDOW % 3 == 0 and LEVEL_WINDOW in (3, 6),
            "Use 3 or 6 months (exact fiscal quarter(s)) so seasonality does not leak into the origin level.")
    else:
        add("TARGET_MODE / LEVEL_WINDOW", "raw",
            "ML models forecast raw target_value ($); tree models cannot extrapolate above training values",
            True, "")
    add("RECENCY_HALFLIFE", f"{RECENCY_HALFLIFE}m" if RECENCY_HALFLIFE else "off (None)",
        f"exponential decay ML sample weights: row {RECENCY_HALFLIFE} months before origin gets 0.5x weight"
        if RECENCY_HALFLIFE else "equal weight on all training months (set 12 or 18 to weight recent months higher)",
        True, "")

    add("MONTH_TARGET", MONTH_TARGET,
        "monthly total of capped/excluded orders (with optional outlier add-back)"
        if MONTH_TARGET == "sum"
        else "90th percentile of each month's individual order values (add-back automatically turned off)",
        True, "")

    out = outlier_table(feat)
    ev = order_events(data["oqo"][data["oqo"]["order_create_date"] < cutoff])
    fb = feat.attrs.get("fence_before", S[0])
    exc_sum = out["excess_value"].sum() if len(out) else 0.0
    add("OUTLIER_K / OUTLIER_ACTION", f"K = {OUTLIER_K}, action = {OUTLIER_ACTION}",
        f"fence ${feat.attrs['outlier_fence']:,.0f} per order (estimated before {fb:%b %Y}: no test look-ahead) -> "
        f"{len(out)} outlier orders ({len(out) / len(ev):.1%} of orders, {out['order_value'].sum() / ev['order_value'].sum():.0%} of value, "
        f"excess ${exc_sum / 1e6:.1f}M = {exc_sum / ev['order_value'].sum():.0%} of value) in {out['order_month'].nunique()} months",
        len(out) / len(ev) <= 0.02, "More than 2% of orders flagged: the fence is too low for these customers. Raise OUTLIER_K.")
    one_off_mask = _one_off_mask(ev)
    n_one_off_cfg = len(ONE_OFF_ORDERS)
    n_one_off_matched = int(one_off_mask.sum())
    n_one_off_outliers = int((one_off_mask & (ev["order_value"] > feat.attrs["outlier_fence"])).sum())
    add("ONE_OFF_ORDERS", f"{n_one_off_cfg} configured ({n_one_off_matched} matched)",
        f"{n_one_off_matched} of {n_one_off_cfg} configured one-off order(s) matched loaded orders "
        f"({n_one_off_outliers} above outlier fence): removed in full from target_value, order_value_clean and the add-back"
        if n_one_off_cfg
        else "none configured (all outlier orders are included in the trailing add-back average)",
        n_one_off_matched == n_one_off_cfg,
        "Some ONE_OFF_ORDERS entries did not match any loaded (opportunity_id_on_header, order_create_date) pair: check IDs and dates.")
    add_last = expected_addback(feat, last_actual)
    use_addback = _use_addback()
    add("ADD_BACK_OUTLIERS / OUTLIER_WINDOW",
        f"off (MONTH_TARGET = 'p90'), {OUTLIER_WINDOW}m mean"
        if MONTH_TARGET == "p90"
        else f"{'on' if ADD_BACK_OUTLIERS else 'off'}, {OUTLIER_WINDOW}m mean",
        (f"adds back ${add_last / 1e6:.2f}M/month at origin {last_actual:%b %Y} (trailing {OUTLIER_WINDOW}m mean of "
         f"{'excess above fence' if OUTLIER_ACTION == 'cap' else 'removed outlier value'}"
         + (f", excluding {n_one_off_outliers} one-off outlier(s)" if n_one_off_outliers else "")
         + ") -> Total forecast")
        if use_addback
        else ("no add-back applied (turned off automatically when MONTH_TARGET = 'p90'; forecast covers monthly p90 order value)"
              if MONTH_TARGET == "p90"
              else "no add-back applied (forecast covers target_value only)"),
        True, "")

    q = quote_table(data["uni"], cutoff)
    c = q[q["first_order"].notna()]
    L = feat.attrs["conversion_lag"]
    within30 = (c["days_to_order"] <= 30).mean()
    add("CONVERSION_LAG", f"{CONVERSION_LAG} -> {L} month(s)",
        f"quote -> first order: median {c['days_to_order'].median():.0f} days, {within30:.0%} within 30 days, "
        f"{CONVERSION_SHARE:.0%} within {int(c['months_to_order'].quantile(CONVERSION_SHARE))} calendar months; "
        f"{len(c) / len(q):.1%} of quote versions convert",
        CONVERSION_LAG == "auto", "A fixed lag: compare it with the data above, or set CONVERSION_LAG = 'auto'.")

    o = opportunity_table(q)
    oc = o[o["first_order"].notna()]
    add("Opportunity conversion lag", f"auto -> {feat.attrs['opp_conversion_lag']} month(s)",
        f"opportunity created -> first order: median {oc['days_to_order'].median():.0f} days; "
        f"{len(oc) / len(o):.1%} of opportunities convert; {o['n_versions'].mean():.1f} quote versions per opportunity",
        True, "")
    repeat = o["opp"].isin(ev.loc[ev.duplicated("opportunity_id_on_header"), "opportunity_id_on_header"]).sum()
    add("USE_OPP_VALUE", str(USE_OPP_VALUE),
        "confirmed by the business (29 Nov 2026): total_opportunity_value_close_dt_usd is not overwritten at close. "
        f"{repeat} opportunities have more than one order",
        True, "")

    q_end = hist.loc[hist["is_fq_end"] == 1, "order_value"].sum() / hist["order_value"].sum()
    add("Fiscal calendar", "FY Nov-Oct, quarter-ends Jan/Apr/Jul/Oct",
        f"quarter-end months hold {q_end:.0%} of order value (an even spread would be 33%)", True, "")

    if USE_AI_EVENT and AI_EVENT <= last_actual:
        before = hist.loc[AI_EVENT - pd.DateOffset(months=12):AI_EVENT - pd.DateOffset(months=1), "order_value"].mean()
        after = hist.loc[AI_EVENT:AI_EVENT + pd.DateOffset(months=11), "order_value"].mean()
        add("AI_EVENT", f"on, {AI_EVENT:%b %Y}",
            f"average monthly order value 12 months before vs after: ${before / 1e6:.2f}M -> ${after / 1e6:.2f}M ({after / before - 1:+.0%})",
            False, "A business date the data cannot confirm: check it. Set USE_AI_EVENT = False to leave it out.")
    else:
        add("AI_EVENT", "off" if not USE_AI_EVENT else f"{AI_EVENT:%b %Y}", "not used as a feature", True, "")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
def run_all(path=DATA_DIR, save=True, progress=None, months=None, origin=None, data_end=None):
    df = load_data(path)
    feat, last_actual = build_features(df, test_months=months, data_end=data_end)
    bt = run_backtest(feat, last_actual, months=months, progress=progress)
    fc = final_forecast(feat, last_actual, bt, origin=origin)
    if save:
        OUT_DIR.mkdir(exist_ok=True)
        feat.to_csv(OUT_DIR / "monthly_features.csv")
        outlier_table(feat).to_csv(OUT_DIR / "outlier_orders.csv", index=False)
        feature_catalogue(feat.columns).to_csv(OUT_DIR / "feature_catalogue.csv", index=False)
        bt.to_csv(OUT_DIR / "backtest_predictions.csv", index=False)
        pd.DataFrame(bt.attrs["selection"]).to_csv(OUT_DIR / "feature_selection_backtest.csv", index=False)
        fc.to_csv(OUT_DIR / "forecast_results.csv", index=False)
        pd.DataFrame(fc.attrs["selection"]).to_csv(OUT_DIR / "feature_selection_forecast.csv", index=False)
        for a in APPROACHES:
            score_table(bt, a).to_csv(OUT_DIR / f"scores_{a}.csv")
            metrics_table(bt, a).to_csv(OUT_DIR / f"metrics_train_test_{a}.csv")
            backtest_detail_table(bt, a).to_csv(OUT_DIR / f"backtest_detail_{a}.csv", index=False)
        summary_table(bt).to_csv(OUT_DIR / "scores_summary.csv")
        compare_addback_windows(feat, bt).to_csv(OUT_DIR / "addback_window_comparison.csv", index=False)
    return df, feat, last_actual, bt, fc


if __name__ == "__main__":
    import time
    t0 = time.time()
    _, feat, last_actual, bt, fc = run_all(progress=lambda p, msg: print(f"\r{p:5.0%} {msg:40s}", end=""))
    print(f"\nDone in {time.time() - t0:.0f}s. Last actual month: {last_actual:%b %Y}")
    for a in APPROACHES:
        print(f"\n=== {a} ===")
        print(score_table(bt, a).round(3).to_string())
    print("\n=== Summary (test MAPE) ===")
    print(summary_table(bt).round(3).to_string())
    print("\n=== Final forecast ===")
    print(fc.round(0).to_string())
