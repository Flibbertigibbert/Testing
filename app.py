"""
Order Value Forecast: a guided walkthrough of the approach, from raw data to final forecast.

Run:  streamlit run app.py
Every page shows the explanation, the result, and the exact code (from forecast_pipeline.py) that produced it.
"""
import inspect
import json
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import forecast_pipeline as fp

st.set_page_config(page_title="Order Value Forecast", page_icon="📈", layout="wide")

OUT = fp.OUT_DIR
RUN_FILE = OUT / "run_settings.json"
BLUE, RED, GRAY, GREEN = "#2563eb", "#dc2626", "#9ca3af", "#16a34a"
MODEL_COLORS = dict(zip(fp.MODELS, ["#374151", "#93c5fd", "#2563eb", "#7c3aed", "#a3e635", "#059669",
                                     "#d97706", "#dc2626", "#db2777", "#0891b2", "#78350f", "#4d7c0f"]))
MODEL_GROUPS = {
    "Simple rule": ["Seasonal baseline"],
    "Time series (no features)": ["ARIMA", "ETS", "SARIMA"],
    "Time series with features": ["SARIMAX"],
    "Machine learning: linear": ["Linear regression", "Ridge"],
    "Machine learning: trees / boosting": ["Random forest", "Gradient boosting", "XGBoost", "LightGBM", "CatBoost"],
}
METRIC_HELP = {
    "MAE": "Mean Absolute Error: average miss per month, in $. Lower is better.",
    "MAPE": "Mean Absolute Percentage Error: average miss as a % of that month's actual. **Models are ranked on test MAPE.**",
    "RMSE": "Root Mean Squared Error: like MAE, but big misses count extra. Lower is better.",
    "WAPE": "Weighted Absolute Percentage Error: total miss ÷ total actual. Big months count more than in MAPE.",
    "Bias": "Total (forecast − actual) ÷ total actual. + means too high overall, − too low. Closest to 0 is best.",
    "R2": "R²: share of month-to-month variation explained. 1 = perfect, 0 = no better than the average, < 0 = worse.",
}
METRIC_FMT = {"MAE": lambda v: f"${v / 1e6:.3f}M", "RMSE": lambda v: f"${v / 1e6:.3f}M", "MAPE": "{:.1%}",
              "WAPE": "{:.1%}", "Bias": "{:+.1%}", "R2": "{:.2f}"}
TABLE_INFO = {
    "odr": ("ORDERS_DAILY_REF", "day × material group × tier",
            "Order value per day with list price, discount, cost and gross margin. **The target series comes from here.**"),
    "oqo": ("ORDER_QUOTE_OPTY", "day × opportunity × material group",
            "Orders linked to their opportunity. Defines **one order = opportunity × order day** and the **outlier orders**."),
    "uni": ("UNIVERSE_QUOTE_OPTY", "quote version × order date",
            "Every opportunity and quote version, converted or not. **Quote, opportunity, conversion and realization features come from here.**"),
}


# ======================================================================================
# Data loading (cached)
# ======================================================================================
@st.cache_data(show_spinner="Loading data and building features…")
def load_core():
    df = fp.load_data()
    feat, last_actual = fp.build_features(df)
    return df, feat, last_actual


@st.cache_data(show_spinner=False)
def load_results():
    files = [OUT / "backtest_predictions.csv", OUT / "forecast_results.csv"]
    if not all(f.exists() for f in files):
        return None, None, None
    bt = pd.read_csv(files[0], parse_dates=["origin", "target_month"])
    fc = pd.read_csv(files[1], parse_dates=["origin", "month"])
    sel_file = OUT / "feature_selection_backtest.csv"
    sel = pd.read_csv(sel_file, parse_dates=["origin"]) if sel_file.exists() and sel_file.stat().st_size > 5 else pd.DataFrame()
    return bt, fc, sel


def run_settings():
    try:
        return json.loads(RUN_FILE.read_text())
    except Exception:
        return {}


def rerun_pipeline(months, origin):
    bar = st.sidebar.progress(0.0, text="Starting…")
    fp.run_all(months=months, origin=origin, progress=lambda p, msg: bar.progress(min(p, 1.0), text=msg))
    RUN_FILE.write_text(json.dumps({"months": months, "origin": origin}))
    bar.empty()
    st.cache_data.clear()


@st.cache_data(show_spinner="Forecasting from the chosen origin…")
def forecast_from(origin):
    data, feat, last_actual = load_core()
    bt, _, _ = load_results()
    return fp.final_forecast(feat, last_actual, bt, origin=origin)


# ======================================================================================
# Helpers
# ======================================================================================
def show_code(obj, title="Show the code", section=None, expanded=False):
    """Show the source of a function from forecast_pipeline.py, optionally only one '# ---- name' section."""
    src = inspect.getsource(obj)
    if section:
        lines = src.splitlines()
        start = next(i for i, l in enumerate(lines) if f"# ---- {section}" in l)
        end = next((i for i in range(start + 1, len(lines)) if "# ----" in lines[i]), len(lines))
        src = textwrap.dedent("\n".join(lines[start:end]))
    with st.expander(f"💻 {title}", expanded=expanded):
        st.code(src, language="python")


def money(x, digits=2):
    return f"${x / 1e6:,.{digits}f}M"


def step_header(n, title, purpose):
    st.markdown(f"### Step {n}: {title}" if n else f"### {title}")
    st.caption(purpose)


def n_features(feat):
    return len([c for c in feat.columns if c not in fp.TARGET_COLS])


def test_months(bt):
    return sorted(bt.loc[bt["set"] == "test", "target_month"].unique())


def fmt_months(ms):
    return ", ".join(pd.Timestamp(m).strftime("%b %Y") for m in ms)


# ======================================================================================
# Pages
# ======================================================================================
def page_overview(data, feat, last_actual, bt, fc, sel):
    st.title("📈 Order Value Forecast")
    st.markdown("#### From opportunities and quotes to a 1-, 3- and 6-month forecast of order value")
    st.info("**Data:** " + ", ".join(f"`{f}`" for f in fp.FILES.values()) + " (set in `FILES` in `forecast_pipeline.py`). "
            "Every comment in this app is computed from the loaded data. Settings that need your input are on page "
            "**4 · Forecast approach** (settings check). Test months and forecast origin are chosen in the sidebar.", icon="ℹ️")
    hist = feat.loc[:last_actual]
    c = st.columns(5)
    c[0].metric("Opportunities", f"{data['uni']['hpe_opty_i_nm'].nunique():,}")
    c[1].metric("Quote versions", f"{data['uni']['quote_id_version'].nunique():,}")
    c[2].metric("Orders", f"{int(hist['n_orders'].sum()):,}", help="Opportunity × order day")
    c[3].metric("Months of history", f"{len(hist)}", help=f"{hist.index.min():%b %Y} – {last_actual:%b %Y}")
    c[4].metric("Total order value", money(hist["order_value"].sum(), 1))

    st.markdown("#### The approach in 7 steps")
    steps = [
        ("1", "Data", "Three tables: daily orders, orders by opportunity, and every quote version."),
        ("2", "Monthly series", f"Order value per complete month. Outlier orders flagged (OUTLIER_ACTION = {fp.OUTLIER_ACTION})."),
        ("3", "Features", f"{n_features(feat)} monthly features, each using only information known at the start of the month."),
        ("4", "Approach", f"3 horizons (H1, H3, H6), rolling origin, target mode: {fp.TARGET_MODE}" + (f" ({fp.LEVEL_WINDOW}m level)." if fp.TARGET_MODE == "ratio" else ".")),
        ("5", "Models", f"12 models. ML models use the top {fp.TOP_K_FEATURES} correlated features, SARIMAX up to {fp.SARIMAX_K}, chosen at each origin."),
        ("6", "Results", "Train vs test on your chosen test months, ranked by test MAPE."),
        ("7", "Forecast", "Best model per horizon, from the origin you choose, with a low–high range."),
    ]
    for col, (n, t, d) in zip(st.columns(7), steps):
        with col:
            with st.container(border=True):
                st.markdown(f"**{n}. {t}**")
                st.caption(d)

    if bt is not None:
        st.markdown("#### Headline result")
        summary = fp.summary_table(bt)
        nxt = fc[fc["approach"] == "H1"].iloc[0]
        h6 = fc[fc["approach"] == "H6"]
        c = st.columns(4)
        c[0].metric("Test months", f"{len(test_months(bt))}", help=fmt_months(test_months(bt)))
        c[1].metric(f"Next month ({nxt['month']:%b %Y})", money(nxt["forecast"]), help=f"Range {money(nxt['low'])} – {money(nxt['high'])}")
        c[2].metric(f"6 months from {h6['origin'].iloc[0]:%b %Y}", money(h6["forecast"].sum(), 1))
        c[3].metric("Best model (most approaches)", summary.idxmin().mode()[0])
        st.caption("Use the menu on the left to walk through each step. Every page has a 💻 *Show the code* panel.")


def page_data(data, feat, last_actual, bt, fc, sel):
    step_header(1, "The raw data", "Three tables built from one set of customers, opportunities, quotes and orders.")
    for col, (key, (name, grain, what)) in zip(st.columns(3), TABLE_INFO.items()):
        with col:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(f"One row = {grain} · {len(data[key]):,} rows")
                st.markdown(what)
    key = st.radio("Preview a table", list(TABLE_INFO), horizontal=True, format_func=lambda k: TABLE_INFO[k][0])
    st.dataframe(data[key].head(20), width="stretch", height=300)

    st.markdown("#### Checks run before modelling")
    odr, oqo, uni = data["odr"], data["oqo"], data["uni"]
    cutoff = last_actual + pd.DateOffset(months=1)
    totals = [odr["net_amount_usd"].sum(), oqo["net_amount_usd"].sum(), uni["net_amount_usd"].sum()]
    q = fp.quote_table(uni, cutoff)
    conv = q[q["first_order"].notna()]
    L = feat.attrs["conversion_lag"]
    c = st.columns(4)
    c[0].metric("Same total in all 3 tables", "Yes" if np.allclose(totals, totals[0]) else "No", help=money(totals[0], 1))
    c[1].metric("Quote versions that converted", f"{len(conv) / len(q):.1%}", help=f"{len(conv):,} of {len(q):,}")
    c[2].metric("Days quote → first order", f"median {conv['days_to_order'].median():.0f}",
                help=f"{(conv['days_to_order'] <= 30).mean():.0%} within 30 days")
    c[3].metric("Last order date", f"{odr['order_create_date'].max():%d %b %Y}", help=f"Actuals end {last_actual:%b %Y}")

    col1, col2 = st.columns(2)
    with col1:
        days = conv["days_to_order"].clip(lower=0, upper=180)
        fig = px.histogram(days, nbins=36, title="Days from quote creation to first order (converted quotes)",
                           labels={"value": "days (180 = 180 or more)"}, color_discrete_sequence=[BLUE])
        fig.update_layout(height=320, showlegend=False, yaxis_title="quotes")
        st.plotly_chart(fig, width="stretch")
    with col2:
        by_m = conv.groupby(conv["months_to_order"].clip(upper=6)).size().cumsum() / len(conv)
        fig = px.bar(x=[str(m) if m < 6 else "6+" for m in by_m.index], y=by_m.values,
                     title="Share of converted quotes that had ordered, by calendar months after the quote month",
                     labels={"x": "months after the quote month", "y": "cumulative share"}, color_discrete_sequence=[BLUE])
        fig.add_hline(y=fp.CONVERSION_SHARE, line_dash="dot", line_color=RED)
        fig.update_layout(height=320, yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
    neg = (conv["days_to_order"] < 0).sum()
    st.markdown(f"""
**What this tells us** (computed from the loaded tables)
- Totals: {'the three tables agree' if np.allclose(totals, totals[0]) else '**the three tables do NOT agree**: check the extract filters and dates'} ({money(totals[0], 1)}).
- **{len(conv) / len(q):.1%}** of quote versions convert. Quotes that convert do so a median **{conv['days_to_order'].median():.0f} days**
  after creation; {fp.CONVERSION_SHARE:.0%} have ordered within **{L} calendar month(s)** of the quote month, so the conversion
  lag is **{L}** (`CONVERSION_LAG = {fp.CONVERSION_LAG!r}`).
- Every quote version counts in the conversion rate; a quote counts as converted once it has an order.
{f'- {neg} quote(s) have an order dated before the quote was created: check them in the source.' if neg else ''}
- `order_count` is counted per material group, so it is **not** added up; an order = opportunity × order day.
- `cl_2_dt` (close date) is **not used** in any feature: it may be overwritten with the actual close date.
- The data ends on {odr['order_create_date'].max():%d %b %Y}, so actuals end **{last_actual:%b %Y}** (an incomplete last month is dropped).
""")
    show_code(fp.load_data)
    show_code(fp.quote_table, "Show the code: quote_table (one row per quote version)")
    show_code(fp.conversion_lag, "Show the code: conversion_lag")


def page_series(data, feat, last_actual, bt, fc, sel):
    step_header(2, "The monthly order-value series", "Turn orders into one number per month: the thing we forecast.")
    hist = feat.loc[:last_actual]
    out = fp.outlier_table(feat)
    fig = go.Figure()
    fig.add_bar(x=hist.index, y=(hist["order_value"] - hist["outlier_value"]) / 1e6, name="Orders", marker_color=BLUE)
    fig.add_bar(x=hist.index, y=hist["outlier_value"] / 1e6, name="Outlier orders", marker_color=RED)
    if fp.OUTLIER_ACTION != "tag":
        fig.add_scatter(x=hist.index, y=hist["target_value"] / 1e6, name=f"Target after '{fp.OUTLIER_ACTION}'",
                        mode="lines", line=dict(color="black", dash="dot"))
    if fp.USE_AI_EVENT:
        fig.add_vline(x=fp.AI_EVENT, line_dash="dot", line_color=GRAY)
        fig.add_annotation(x=fp.AI_EVENT, y=1, yref="paper", text="AI event", showarrow=False, xanchor="left")
    fig.update_layout(barmode="stack", title="Monthly order value", yaxis_title="$M", height=380, legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

    mq = hist.groupby("month_in_fqtr")["order_value"].mean()
    fy = hist.groupby("fiscal_year")["order_value"].agg(["sum", "count"])
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(x=["1st month (Nov/Feb/May/Aug)", "2nd month (Dec/Mar/Jun/Sep)", "Quarter-end (Jan/Apr/Jul/Oct)"],
                     y=mq.values / 1e6, title="Fiscal-quarter rhythm: average order value",
                     labels={"x": "", "y": "$M"}, color_discrete_sequence=[BLUE])
        fig.update_layout(height=320)
        st.plotly_chart(fig, width="stretch")
        fig = px.bar(x=[f"FY{y % 100:.0f}" + ("" if n == 12 else f" ({n} mo)") for y, n in zip(fy.index, fy["count"])],
                     y=fy["sum"] / 1e6, title="Order value by fiscal year (Nov–Oct)", labels={"x": "", "y": "$M"},
                     color_discrete_sequence=[BLUE])
        fig.update_layout(height=300)
        st.plotly_chart(fig, width="stretch")
    with col2:
        q_end = hist.loc[hist["is_fq_end"] == 1, "order_value"].sum() / hist["order_value"].sum()
        full = fy[fy["count"] == 12]["sum"]
        fy_text = ", ".join(f"FY{y % 100:.0f} {money(v, 1)}" for y, v in full.items())
        change = f"; the latest full year is {full.iloc[-1] / full.iloc[-2] - 1:+.0%} on the one before" if len(full) >= 2 else ""
        action = {"tag": "kept in the target and only flagged", "cap": "cut down to the fence value in the target",
                  "exclude": "removed from the target"}[fp.OUTLIER_ACTION]
        fb = feat.attrs.get("fence_before", fp.backtest_months(last_actual)[0])
        addback_note = (
            f" Expected removed value (**{money(fp.expected_addback(feat, last_actual))}/mo**, trailing {fp.OUTLIER_WINDOW}-month mean) "
            f"is added back to produce the total forecast."
            if fp.ADD_BACK_OUTLIERS and fp.OUTLIER_ACTION != "tag" else ""
        )
        st.markdown("#### What the series shows (computed)")
        st.markdown(f"""
1. **Fiscal quarter-end months** (Jan, Apr, Jul, Oct) hold **{q_end:.0%}** of order value; an even spread would be 33%.
   {'This quarterly push is the main pattern a model can learn.' if q_end > 0.40 else 'The quarter-end push is weak, so the seasonal features may not help much.'}
2. **Fiscal years:** {fy_text}{change}.
3. **Outliers:** an order (opportunity × day) is an outlier if it is above **{money(feat.attrs['outlier_fence'])}**
   (Q3 + {fp.OUTLIER_K} × IQR of log order value, estimated before {fb:%b %Y} with no test look-ahead). **{len(out)}** orders are flagged
   ({out['order_value'].sum() / hist['order_value'].sum():.0%} of value). They are **{action}** (`OUTLIER_ACTION = "{fp.OUTLIER_ACTION}"`).{addback_note}

No fixed "large order" threshold is used: these are whale customers, so big orders are normal.
Only orders far above the usual size are flagged.
""")
        with st.expander(f"Outlier orders ({len(out)})", expanded=True):
            st.dataframe(out[["order_create_date", "opportunity_id_on_header", "order_value", "excess_value"]],
                         width="stretch", hide_index=True)
    show_code(fp.build_features, "Show the code: monthly targets", section="targets")
    show_code(fp.outlier_fence, "Show the code: outlier_fence")
    show_code(fp.order_events, "Show the code: order_events (what counts as one order)")
    show_code(fp.fiscal_calendar, "Show the code: fiscal_calendar")


def page_features(data, feat, last_actual, bt, fc, sel):
    step_header(3, "Feature creation", f"{n_features(feat)} monthly features. Every one uses only information known at the start of the month.")
    st.markdown("""
#### The rule that keeps the forecast honest
Row **M** may only use data from **before month M starts**. In code that means `shift(1)` for past values,
and date windows that end *before* M. In the tables below, **M** is the month the row describes and **L** is the conversion lag.
""")
    st.caption(f"Conversion lag L = {feat.attrs['conversion_lag']} month(s) on the loaded data.")
    cat = fp.feature_catalogue([c for c in feat.columns if c not in fp.TARGET_COLS]
                               + ["seasonal_baseline", "target_value_lag12_target", "n_orders_lag12_target"])
    groups = ["All"] + list(dict.fromkeys(cat["Group"]))
    g = st.radio("Feature group", groups, horizontal=True)
    st.dataframe(cat if g == "All" else cat[cat["Group"] == g], width="stretch", hide_index=True,
                 column_config={"Calculation": st.column_config.TextColumn(width="large")})

    st.markdown("#### Which features move with order value?")
    hist = feat.loc[:last_actual]
    cols = [c for c in feat.columns if c not in fp.TARGET_COLS]
    corr = hist[cols].corrwith(hist["target_value"], method="spearman").dropna()
    top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(15)[::-1]
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(x=top.values, y=top.index, orientation="h", title="Top 15 on all months (Spearman correlation)",
                     color=top.values > 0, color_discrete_map={True: BLUE, False: RED}, labels={"x": "correlation", "y": ""})
        fig.update_layout(showlegend=False, height=460)
        st.plotly_chart(fig, width="stretch")
        st.caption("For a first look only. The models choose their features on **training months only**, at every origin (page 4).")
    with col2:
        default = "conv_rate_n_6m" if "conv_rate_n_6m" in cols else cols[0]
        pick = st.selectbox("Plot a feature against order value", cols, index=cols.index(default))
        fig = go.Figure()
        fig.add_bar(x=hist.index, y=hist["target_value"] / 1e6, name="Order value ($M)", marker_color=GRAY)
        fig.add_scatter(x=hist.index, y=hist[pick], name=pick, yaxis="y2", line=dict(color=BLUE))
        fig.update_layout(height=400, yaxis=dict(title="$M"), yaxis2=dict(overlaying="y", side="right", title=pick),
                          legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Correlation with order value: **{corr.get(pick, np.nan):.2f}**. "
                   f"With {len(hist)} months, values below ~{2 / np.sqrt(len(hist)):.2f} cannot be told apart from chance.")

    st.markdown("#### The code, by feature group")
    secs = ["calendar", "past orders", "quotes", "conversion", "opportunities", "discount"]
    for tab, sec in zip(st.tabs(["Calendar", "Past orders", "Quotes", "Conversion / time / realization", "Opportunities",
                                 "Discount / margin / mix"]), secs):
        with tab:
            src = inspect.getsource(fp.build_features).splitlines()
            s = next(i for i, l in enumerate(src) if f"# ---- {sec}" in l)
            e = next((i for i in range(s + 1, len(src)) if "# ----" in src[i]), len(src))
            st.code(textwrap.dedent("\n".join(src[s:e])), language="python")


def page_approach(data, feat, last_actual, bt, fc, sel):
    step_header(4, "Forecast approach", "Three horizons, direct forecasting, rolling origin.")
    for col, (a, H) in zip(st.columns(3), fp.APPROACHES.items()):
        with col:
            with st.container(border=True):
                st.markdown(f"**{a}: next {H} month{'s' if H > 1 else ''}**")
                st.caption(f"Made at the end of month T (the origin), forecasts T+1{f' … T+{H}' if H > 1 else ''}, "
                           "using every month up to T.")

    S = test_months(bt) if bt is not None else list(fp.backtest_months(last_actual))
    first = pd.Timestamp(S[0])
    st.markdown(f"""
#### Rolling origin: how the backtest works
The test months are **{fmt_months(S)}** (chosen in the sidebar).
For **each test month M** and **each h = 1 … 6** the model stands at origin **T = M − h**, as if it were the end of month T:
- it is trained on **all months up to T**, features included; feature selection is redone at T too,
- it forecasts M, and the forecast is compared with the actual.

Example: test month **{first:%b %Y}** at h = 6 → origin **{first - pd.DateOffset(months=6):%b %Y}**: trained on everything up to
{first - pd.DateOffset(months=6):%b %Y}, nothing later. Approach **H3** is scored on all h = 1 … 3 forecasts of the test months.

**Train** = the in-sample fit of each model at the origin just before the first test month
({first - pd.DateOffset(months=1):%b %Y}). Test much worse than train = overfitting.
""")
    hist = feat.loc[:last_actual]
    fig = go.Figure()
    fig.add_bar(x=hist.index, y=hist["target_value"] / 1e6, marker_color=[GREEN if m in S else GRAY for m in hist.index])
    fig.add_vrect(x0=first - pd.DateOffset(months=6), x1=first - pd.DateOffset(days=1), fillcolor=BLUE, opacity=0.1, line_width=0,
                  annotation_text="origins for the first test month", annotation_position="top left")
    fig.update_layout(height=300, yaxis_title="$M", showlegend=False, title="Test months in green")
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Settings check: your input")
    st.caption("Every setting at the top of `forecast_pipeline.py`, tested against the loaded data. Change any marked **Check**, then re-run.")
    rep = fp.settings_report(data, feat, last_actual)
    st.dataframe(rep.style.map(lambda v: "background-color:#fde68a" if v == "Check" else "", subset=["Status"]),
                 width="stretch", hide_index=True)
    show_code(fp.settings_report, "Show the code: settings_report")

    st.markdown(f"#### Feature selection at one origin (top {fp.TOP_K_FEATURES})")
    ratio_note = (
        f" With `TARGET_MODE = 'ratio'`, ML models predict `target_value ÷ plain {fp.LEVEL_WINDOW}-month mean at origin T` "
        f"and divide all dollar features by that same origin level, then multiply predictions back — so tree models can "
        f"extrapolate above historical levels and feature correlations are measured against the ratio target."
        if fp.TARGET_MODE == "ratio" else ""
    )
    st.markdown(f"""
At every origin and horizon, each candidate feature is ranked by its |Spearman correlation| with the ML target on the
**training months only**, and the top {fp.TOP_K_FEATURES} are kept. A feature more than {fp.MAX_FEATURE_CORR:.0%} correlated with
one already picked is skipped (it would add the same information twice). Every candidate is known at the origin, so none leaks.{ratio_note}
""")
    c1, c2 = st.columns(2)
    months = feat.loc[:last_actual].index[24:]
    origin = c1.select_slider("Origin T", options=list(months), value=first - pd.DateOffset(months=1),
                              format_func=lambda m: f"{m:%b %Y}")
    h = c2.slider("Months ahead (h)", 1, 6, 1)
    X = fp.design_matrix(feat, h)
    train = fp.training_rows(X, origin)
    cols, corr = fp.select_features(train)
    view = pd.DataFrame({"|Spearman|": corr}).assign(Chosen=lambda d: d.index.isin(cols))
    view["Rank"] = view.index.map({c: i + 1 for i, c in enumerate(cols)})
    st.caption(f"{len(train.dropna(subset=cols))} complete training months up to {origin:%b %Y}.")
    st.dataframe(view.head(30).style.format({"|Spearman|": "{:.2f}", "Rank": "{:.0f}"})
                 .map(lambda v: "background-color:#bbf7d0" if v is True else "", subset=["Chosen"]), width="stretch")
    show_code(fp.select_features, "Show the code: select_features")
    with st.expander("Design matrix for this horizon (last 12 rows up to the origin)"):
        st.dataframe(X.loc[:origin].tail(12).style.format(precision=2), width="stretch")
    show_code(fp.design_matrix, "Show the code: design_matrix")
    show_code(fp.run_backtest, "Show the code: run_backtest (rolling origin)")


def page_models(data, feat, last_actual, bt, fc, sel):
    step_header(5, "The twelve models", "From a simple rule to machine learning. All forecast the same target.")
    code_for = {
        "Seasonal baseline": [fp.model_seasonal_baseline],
        "ARIMA": [fp._diff_order, fp.fit_arima, fp.model_arima],
        "ETS": [fp.fit_ets, fp.model_ets],
        "SARIMA": [fp._diff_order, fp.fit_sarima, fp.model_sarima],
        "SARIMAX": [fp._diff_order, fp.sarimax_inputs, fp.fit_sarimax, fp.model_sarimax],
        **{n: [m, fp._ml_model] for n, m in fp.ML_MAKERS.items()},
    }
    for group, names in MODEL_GROUPS.items():
        st.markdown(f"#### {group}")
        if group == "Time series with features":
            st.caption(f"Why SARIMA alone uses no features: each feature must be supplied for every month forecast. Calendar flags "
                       f"are known ahead; quote, conversion and opportunity features are not, so SARIMAX holds them at their value at "
                       f"the origin. It uses up to {fp.SARIMAX_K} slow-moving features (no features built only from past orders), chosen at each "
                       f"origin on training months only.")
        if group.startswith("Time series ("):
            st.caption("These use **only the past values of order value**: no pipeline, ratio or calendar features. "
                       "ARIMA has no seasonal part; ETS and SARIMA add the 3-month fiscal-quarter season.")
        if group == "Machine learning: linear":
            notes = []
            if fp.TARGET_MODE == "ratio":
                notes.append(f"**Target scaling (`TARGET_MODE = 'ratio'`, `LEVEL_WINDOW = {fp.LEVEL_WINDOW}`):** all 7 ML models "
                             f"forecast `target_value ÷ plain {fp.LEVEL_WINDOW}-month mean at origin T` (with dollar features divided "
                             f"by the same origin level), then multiply back into dollars.")
            if fp.RECENCY_HALFLIFE:
                notes.append(f"**Recency weights (`RECENCY_HALFLIFE = {fp.RECENCY_HALFLIFE}`m):** training rows decay exponentially "
                             f"(0.5× weight every {fp.RECENCY_HALFLIFE} months before origin).")
            else:
                notes.append("**Recency weights:** off (`RECENCY_HALFLIFE = None`; equal training weights).")
            st.caption(" ".join(notes))
        for i in range(0, len(names), 3):
            for col, name in zip(st.columns(3), names[i:i + 3]):
                kind, desc = fp.MODEL_INFO[name]
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{name}**")
                        st.caption(kind)
                        st.write(desc)
                        with st.popover("💻 Code"):
                            for f in code_for[name]:
                                st.code(inspect.getsource(f), language="python")
    st.markdown(f"#### Features the machine-learning models used (top {fp.TOP_K_FEATURES} per origin and horizon)")
    if sel is None or sel.empty:
        st.info("Run the pipeline to see the selection log.")
        return
    sx = sel[sel["model"] == "SARIMAX"] if "model" in sel else sel.iloc[:0]
    sel = sel[sel["model"] == "ML"] if "model" in sel else sel
    n_sets = sel.groupby(["origin", "h"]).ngroups
    freq = (sel.groupby("feature").size() / n_sets).sort_values(ascending=False)
    cat = fp.feature_catalogue(freq.index).set_index("Feature")
    table = pd.DataFrame({"Chosen in": freq, "Mean |Spearman|": sel.groupby("feature")["abs_spearman"].mean()}).join(cat)
    st.caption(f"Share of the {n_sets} origin × horizon fits in which each feature was among the chosen ones.")
    st.dataframe(table.style.format({"Chosen in": "{:.0%}", "Mean |Spearman|": "{:.2f}"}), width="stretch")
    if len(sx):
        st.markdown(f"#### Features SARIMAX used (top {fp.SARIMAX_K} per origin)")
        n_or = sx["origin"].nunique()
        sxf = (sx.groupby("feature").size() / n_or).sort_values(ascending=False)
        st.dataframe(pd.DataFrame({"Chosen in": sxf}).join(fp.feature_catalogue(sxf.index).set_index("Feature"))
                     .style.format({"Chosen in": "{:.0%}"}), width="stretch")
    dropped = feat.attrs.get("dropped_features", {})
    if dropped:
        st.caption("Dropped because they are blank in most months: " + ", ".join(f"`{c}` ({v:.0%} blank)" for c, v in dropped.items()))


def page_results(data, feat, last_actual, bt, fc, sel):
    step_header(6, "Results: comparing the twelve models", "Train vs test performance for each approach, ranked by test MAPE.")
    if bt is None:
        st.warning("No results yet. Click **Re-run pipeline** in the sidebar.")
        return
    st.caption(f"Test months: {fmt_months(test_months(bt))}.")
    approach = st.radio("Approach", list(fp.APPROACHES), horizontal=True,
                        format_func=lambda a: f"{a}: next {fp.APPROACHES[a]} month{'s' if fp.APPROACHES[a] > 1 else ''}")
    t = fp.score_table(bt, approach)

    st.markdown("#### Comparison table (ranked by test MAPE)")
    fmt = {"Train MAPE": "{:.1%}", "Test MAPE": "{:.1%}", "Gap (test / train)": "{:.2f}×", "Test MAE ($M)": "{:.3f}",
           "Test RMSE ($M)": "{:.3f}", "Test WAPE": "{:.1%}", "Test bias": "{:+.1%}", "Train R2": "{:.2f}", "Test R2": "{:.2f}",
           "Total WAPE": "{:.1%}", "Total bias": "{:+.1%}"}
    thr = fp.overfit_threshold(t)
    styled = (t.style.format(fmt)
              .highlight_min(subset=["Test MAPE", "Test MAE ($M)", "Test RMSE ($M)", "Test WAPE"], color="#bbf7d0")
              .highlight_max(subset=["Test R2"], color="#bbf7d0")
              .map(lambda v: "color:#dc2626;font-weight:600" if v > thr else "", subset=["Gap (test / train)"]))
    st.dataframe(styled, width="stretch")
    with st.expander("How to read this table"):
        st.markdown("\n".join(f"- **{k}:** {v}" for k, v in METRIC_HELP.items()) + f"""
- **Gap (test / train):** test MAPE ÷ train MAPE. The seasonal baseline cannot memorise anything, so its gap measures how different
  the test months are. **Red (> {thr:.1f}×, i.e. {fp.OVERFIT_FACTOR:.0f}× the baseline's gap) = overfitting.**
- **Total WAPE / Total bias** (when outlier add-back is enabled): accuracy of `base forecast + expected outlier add-back` against total `order_value`.
- **Test forecasts:** number of (test month, h) forecasts scored. With few test months, small differences in MAPE are noise.
""")

    st.markdown("#### Train vs test: all six metrics")
    mt = fp.metrics_table(bt, approach)
    st.dataframe(mt.style.format({c: METRIC_FMT[c[0]] for c in mt.columns}), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        metric = st.selectbox("Metric for the chart", fp.METRICS, index=1)
        long = mt[metric].reset_index(names="Model").melt("Model", var_name="Set", value_name=metric)
        if metric in ("MAE", "RMSE"):
            long[metric] = long[metric] / 1e6
        fig = px.bar(long, x="Model", y=metric, color="Set", barmode="group",
                     title=f"Train vs test {metric}{' ($M)' if metric in ('MAE', 'RMSE') else ''}",
                     color_discrete_map={"Train": BLUE, "Test": GREEN})
        fig.update_layout(height=400, legend=dict(orientation="h", y=-0.35))
        st.plotly_chart(fig, width="stretch")
        st.caption(METRIC_HELP[metric])
    with col2:
        te = bt[bt["set"] == "test"]
        by_h = (te.assign(ape=(te["pred"] - te["actual"]).abs() / te["actual"])
                .groupby(["model", "h"])["ape"].mean().reset_index())
        fig = px.line(by_h, x="h", y="ape", color="model", markers=True, color_discrete_map=MODEL_COLORS,
                      title="Test MAPE by months ahead (same test months)", labels={"ape": "MAPE", "h": "months ahead"})
        fig.update_layout(height=380, legend=dict(orientation="h", y=-0.25), yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Summary: test MAPE")
    summary = fp.summary_table(bt)
    st.dataframe(summary.style.format("{:.1%}").highlight_min(axis=0, color="#bbf7d0"), width="stretch")

    st.markdown(f"#### Backtest forecast vs actual: {approach} (best model, h = {fp.APPROACHES[approach]})")
    dt = fp.backtest_detail_table(bt, approach)
    if len(dt):
        fig_d = go.Figure()
        fig_d.add_bar(x=dt["target_month"], y=dt["actual_total"] / 1e6, name="Actual total", marker_color=GRAY)
        fig_d.add_scatter(x=list(dt["target_month"]) + list(dt["target_month"][::-1]),
                          y=list(dt["high"] / 1e6) + list(dt["low"][::-1] / 1e6),
                          fill="toself", fillcolor="rgba(220,38,38,0.15)", line=dict(width=0), name="10–90% range")
        fig_d.add_scatter(x=dt["target_month"], y=dt["total"] / 1e6, mode="lines+markers",
                          name=f"Total forecast ({dt['model'].iloc[0]})", line=dict(color=RED, width=2.5))
        fig_d.add_scatter(x=dt["target_month"], y=dt["adjusted"] / 1e6, mode="lines+markers",
                          name="Median-adjusted", line=dict(color=GREEN, width=2, dash="dash"))
        out_rows = dt[dt["outside_range"]]
        if len(out_rows):
            fig_d.add_scatter(x=out_rows["target_month"], y=out_rows["actual_total"] / 1e6, mode="markers",
                              name="Outside range", marker=dict(color=RED, size=12, symbol="x"))
        fig_d.update_layout(height=360, yaxis_title="Order value ($M)", legend=dict(orientation="h"))
        st.plotly_chart(fig_d, width="stretch")

        view_d = dt.copy()
        view_d["Month"] = pd.to_datetime(view_d["target_month"]).dt.strftime("%b %Y")
        view_d["Range check"] = np.where(view_d["outside_range"], "Outside", "OK")
        cols_d = ["Month", "base_forecast", "addback", "total", "adjusted", "low", "high",
                  "actual_total", "actual_capped", "error_pct", "Range check"]
        view_d = view_d[cols_d].rename(columns={
            "base_forecast": "Base forecast", "addback": "Add-back", "total": "Total", "adjusted": "Adjusted",
            "low": "Low", "high": "High", "actual_total": "Actual total", "actual_capped": "Actual capped",
            "error_pct": "Error %",
        })
        mcols = ["Base forecast", "Add-back", "Total", "Adjusted", "Low", "High", "Actual total", "Actual capped"]
        fmts = {c: (lambda v: "" if pd.isna(v) else money(v)) for c in mcols}
        fmts["Error %"] = "{:+.1%}"
        st.dataframe(view_d.set_index("Month").style.format(fmts)
                     .map(lambda v: "background-color:#fecaca;color:#991b1b;font-weight:600" if v == "Outside" else "",
                          subset=["Range check"]),
                     width="stretch")
        n_out = int(dt["outside_range"].sum())
        st.caption(f"Best model: **{dt['model'].iloc[0]}** at h = {fp.APPROACHES[approach]}. "
                   f"**{n_out} of {len(dt)}** test months fell outside the 10–90% range.")

    st.markdown("#### Add-back window comparison (12m vs 6m)")
    cmp_w = fp.compare_addback_windows(feat, bt, windows=(12, 6))
    w_fmt = {"Add-back at last actual ($M)": "${:.2f}M", "Mean Total MAPE": "{:.1%}",
             **{f"{a} Total MAPE": "{:.1%}" for a in fp.APPROACHES},
             **{f"{a} Total Bias": "{:+.1%}" for a in fp.APPROACHES}}
    st.dataframe(cmp_w.style.format(w_fmt)
                 .map(lambda v: "background-color:#bbf7d0;font-weight:600" if v == "Best" else "", subset=["Winner"]),
                 width="stretch", hide_index=True)

    k_file = OUT / "outlier_k_sensitivity.csv"
    if k_file.exists():
        st.markdown("#### OUTLIER_K sensitivity (1.5 vs 2.0 vs 2.5)")
        kf = pd.read_csv(k_file)
        k_fmt = {"OUTLIER_K": "{:.1f}", "Fence ($M)": "${:.2f}M", "Value capped ($M)": "${:.2f}M",
                 "Outlier orders value ($M)": "${:.2f}M", "Capped % of value": "{:.1%}",
                 **{c: "{:.1%}" for c in kf.columns if "MAPE" in c}}
        st.dataframe(kf.style.format(k_fmt), width="stretch", hide_index=True)

    st.markdown("#### Actual vs forecast (compare multiple models)")
    c1, c2 = st.columns([2, 1])
    picks = c1.multiselect("Models", list(fp.MODELS), default=list(dict.fromkeys([t.index[0], "Seasonal baseline", "Ridge"])))
    h = c2.selectbox("Months ahead", range(1, fp.APPROACHES[approach] + 1))
    d = bt[(bt["set"] == "test") & (bt["h"] == h)]
    actual = d.drop_duplicates("target_month").set_index("target_month")["actual"]
    fig = go.Figure()
    fig.add_bar(x=actual.index, y=actual / 1e6, name="Actual", marker_color=GRAY)
    for m in picks:
        s = d[d["model"] == m].set_index("target_month")["pred"]
        fig.add_scatter(x=s.index, y=s / 1e6, name=m, mode="lines+markers", line=dict(color=MODEL_COLORS[m]))
    fig.update_layout(height=380, yaxis_title="Order value ($M)", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

    best = summary.idxmin()
    over = fp.overfit_models(t)
    s = summary[approach]
    beat = s.index[s < s["Seasonal baseline"]].tolist()

    def vs(a, b, what):
        win = a if s[a] < s[b] else b
        return f"**{a}** {s[a]:.1%} vs **{b}** {s[b]:.1%} (test MAPE) → **{win}** is better ({what})"

    best_ml = s[list(fp.ML_MAKERS)].idxmin()
    st.markdown(f"""
#### Takeaways (computed)
- **Best model:** {', '.join(f'{a} → **{m}**' for a, m in best.items())}.
- **Beat the seasonal baseline ({approach}):** {', '.join(f'**{m}**' for m in beat) if beat else 'none, so nothing adds to the seasonal pattern'}.
- **Overfitting ({approach}):** {', '.join(f'**{m}**' for m in over) if over else 'none'} (gap more than {fp.OVERFIT_FACTOR:.0f}× the baseline's).
- {vs('ARIMA', 'SARIMA', 'does the 3-month season help?')}
- {vs('SARIMA', 'SARIMAX', 'do features help the time-series model?')}
- {vs('Linear regression', 'Ridge', 'does shrinking weak features help?')}
- {vs(best_ml, 'Seasonal baseline', 'do the features add anything beyond the season?')}
- Based on **{int(t['Test forecasts'].max())}** test forecasts per model.
""")
    show_code(fp.score_table, "Show the code: score_table")


def page_forecast(data, feat, last_actual, bt, fc, sel):
    step_header(7, "Final forecast", "Best model per approach (lowest test MAPE), with a 10th–90th percentile range.")
    if fc is None:
        st.warning("No results yet. Click **Re-run pipeline** in the sidebar.")
        return
    months = list(feat.loc[:last_actual].index[24:])
    saved = pd.Timestamp(fc["origin"].iloc[0])
    c1, c2 = st.columns([2, 1])
    origin = c1.select_slider("Forecast from origin (last month of data used)", options=months,
                              value=saved if saved in months else months[-1], format_func=lambda m: f"{m:%b %Y}")
    approach = c2.radio("Approach", list(fp.APPROACHES), horizontal=True, index=2)
    f = fc if origin == saved else forecast_from(origin)
    g = f[f["approach"] == approach]
    c = st.columns(3)
    c[0].metric("Model used", g["model"].iloc[0])
    c[1].metric(f"Total, {len(g)} month{'s' if len(g) > 1 else ''} after {origin:%b %Y}", money(g["forecast"].sum(), 1))
    if g["actual"].notna().any():
        k = g["actual"].notna()
        c[2].metric("Actual (months available)", money(g.loc[k, "actual"].sum(), 1),
                    help=f"Forecast for the same months: {money(g.loc[k, 'forecast'].sum(), 1)}")

    hist = feat.loc[origin - pd.DateOffset(months=23):last_actual]
    use_total = fp.ADD_BACK_OUTLIERS and fp.OUTLIER_ACTION != "tag" and "base_forecast" in g.columns
    fig = go.Figure()
    if use_total:
        fig.add_bar(x=hist.index, y=hist["order_value"] / 1e6, name="Actual (total)", marker_color=GRAY)
    else:
        fig.add_bar(x=hist.index, y=hist["target_value"] / 1e6, name="Actual", marker_color=GRAY)
    fig.add_scatter(x=list(g["month"]) + list(g["month"][::-1]), y=list(g["high"] / 1e6) + list(g["low"][::-1] / 1e6),
                    fill="toself", fillcolor="rgba(220,38,38,0.15)", line=dict(width=0), name="10–90% range")
    if use_total:
        fig.add_scatter(x=g["month"], y=g["base_forecast"] / 1e6, mode="lines+markers",
                        name=f"Base ({fp.OUTLIER_ACTION})", line=dict(color=BLUE, width=2, dash="dot"))
    fig.add_scatter(x=g["month"], y=g["forecast"] / 1e6, mode="lines+markers",
                    name="Total forecast" if use_total else "Forecast", line=dict(color=RED, width=3))
    if "forecast_adj" in g.columns and g["forecast_adj"].notna().any():
        fig.add_scatter(x=g["month"], y=g["forecast_adj"] / 1e6, mode="lines+markers",
                        name="Median-adjusted", line=dict(color=GREEN, width=2, dash="dash"))
    fig.add_vline(x=origin, line_dash="dot", line_color=GRAY)
    fig.update_layout(height=420, yaxis_title="Order value ($M)", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

    has_adj = "forecast_adj" in g.columns
    if use_total:
        cols_t = ["month", "base_forecast", "addback", "forecast"] + (["forecast_adj"] if has_adj else []) + ["low", "high", "actual"]
        show = g[cols_t].copy()
        show.columns = (["month", f"Base ({fp.OUTLIER_ACTION})", "Expected add-back", "Total forecast"]
                        + (["Median-adjusted"] if has_adj else [])
                        + ["Low (10%)", "High (90%)", "Actual (total)"])
    else:
        cols_t = ["month", "forecast"] + (["forecast_adj"] if has_adj else []) + ["low", "high", "actual"]
        show = g[cols_t].copy()
        show.columns = ["month", "Forecast"] + (["Median-adjusted"] if has_adj else []) + ["Low (10%)", "High (90%)", "Actual"]
    show["month"] = show["month"].dt.strftime("%b %Y")
    st.dataframe(show.set_index("month").style.format(lambda v: "" if pd.isna(v) else money(v)), width="stretch")
    st.download_button("⬇️ Download these forecasts (CSV)", f.to_csv(index=False), "forecast_results.csv", "text/csv")
    addback_line = (
        f"\n- **Outlier add-back:** orders above the fence are forecast as an expected monthly amount "
        f"(**{money(g['addback'].iloc[0])}/mo**, trailing {fp.OUTLIER_WINDOW}-month mean up to {origin:%b %Y}), not timed month by month."
        if use_total else ""
    )
    st.markdown(f"""
#### How to read it
- The model is the one with the lowest **test MAPE** for {approach} on the test months ({fmt_months(test_months(bt))}).
  It is refit on data up to **{origin:%b %Y}** only.{addback_line}
- **Median-adjusted range:** `Median-adjusted = forecast × (1 + median % test error)`. `Low` (10th) and `High` (90th) come from
  the same % test error distribution, so **`Low ≤ Median-adjusted ≤ High`** always holds, with the raw forecast shown next to it.
- Pick an earlier origin to see how the forecast would have looked then, next to what happened.
  If that origin is before the test months end, the model choice itself has seen those months.
""")
    cut_file = OUT / "cutoff_holdout_forecast.csv"
    if cut_file.exists():
        with st.expander("📅 Blind DATA_END cutoff holdout (cut at Jun 2026 → Jul–Sep 2026 vs actuals)", expanded=False):
            cf = pd.read_csv(cut_file, parse_dates=["origin", "month"])
            cg = cf[(cf["approach"] == approach) & cf["actual_total"].notna()].copy()
            if len(cg):
                cg["Month"] = cg["month"].dt.strftime("%b %Y")
                cg["Range check"] = np.where(cg["outside_range"] == True, "Outside", "OK")
                cols_c = ["Month", "model", "base_forecast", "addback", "forecast", "forecast_adj",
                          "low", "high", "actual_total", "actual_capped", "error_pct", "Range check"]
                cg = cg[[c for c in cols_c if c in cg.columns]].rename(columns={
                    "model": "Model", "base_forecast": "Base", "addback": "Add-back", "forecast": "Raw total",
                    "forecast_adj": "Adjusted", "low": "Low", "high": "High", "actual_total": "Actual total",
                    "actual_capped": "Actual capped", "error_pct": "Error %",
                })
                mcols = [c for c in ["Base", "Add-back", "Raw total", "Adjusted", "Low", "High", "Actual total", "Actual capped"] if c in cg.columns]
                cfmt = {c: (lambda v: "" if pd.isna(v) else money(v)) for c in mcols}
                if "Error %" in cg.columns:
                    cfmt["Error %"] = "{:+.1%}"
                st.dataframe(cg.set_index("Month").style.format(cfmt)
                             .map(lambda v: "background-color:#fecaca;color:#991b1b;font-weight:600" if v == "Outside" else "",
                                  subset=["Range check"]),
                             width="stretch")
    show_code(fp.final_forecast, "Show the code: final_forecast")


# ======================================================================================
# Layout
# ======================================================================================
PAGES = {
    "🏠 Overview": page_overview,
    "1 · Data": page_data,
    "2 · Monthly series": page_series,
    "3 · Features": page_features,
    "4 · Forecast approach": page_approach,
    "5 · Models": page_models,
    "6 · Results": page_results,
    "7 · Final forecast": page_forecast,
}

data, feat, last_actual = load_core()
bt, fc, sel = load_results()

st.sidebar.title("Order Value Forecast")
choice = st.sidebar.radio("Walkthrough", list(PAGES), label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown("**Run settings**")
all_months = list(feat.loc[:last_actual].index[24:])
prev = run_settings()
default_tm = [pd.Timestamp(m) for m in prev["months"]] if prev.get("months") else list(fp.backtest_months(last_actual))
chosen = st.sidebar.multiselect("Test months", all_months, default=[m for m in default_tm if m in all_months],
                                format_func=lambda m: f"{m:%b %Y}", help="The months the backtest forecasts and scores")
origin_opt = [None] + all_months
prev_origin = pd.Timestamp(prev["origin"]) if prev.get("origin") else None
origin_pick = st.sidebar.selectbox("Forecast origin", origin_opt, index=origin_opt.index(prev_origin) if prev_origin in origin_opt else 0,
                                   format_func=lambda m: f"last actual ({last_actual:%b %Y})" if m is None else f"{m:%b %Y}")
if st.sidebar.button("🔄 Re-run pipeline", help="Rebuild features, backtest and forecast (a few minutes)", disabled=not chosen):
    rerun_pipeline([f"{m:%Y-%m}" for m in sorted(chosen)], None if origin_pick is None else f"{origin_pick:%Y-%m}")
    bt, fc, sel = load_results()
st.sidebar.caption("Code: `forecast_pipeline.py` · Data: " + ", ".join(f"`{f}`" for f in fp.FILES.values()))
if bt is None and choice in ("🏠 Overview", "6 · Results", "7 · Final forecast"):
    st.sidebar.warning("Results not built yet. Click Re-run pipeline.")
PAGES[choice](data, feat, last_actual, bt, fc, sel)
