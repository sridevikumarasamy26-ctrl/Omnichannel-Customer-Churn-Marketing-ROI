"""Omnichannel Customer Churn & Marketing ROI Engine.

Streamlit dashboard over the scored customer export, the SQLite warehouse,
and the saved churn classifier.
"""

import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EXPORT_PATH = DATA_DIR / "powerbi_export.csv"
DB_PATH = DATA_DIR / "churn.db"
INSIGHTS_PATH = DATA_DIR / "sql_insights_summary.csv"
MODEL_PATH = ROOT / "models" / "churn_model.pkl"

# Must match the columns the training pipeline was fit on.
NUMERIC = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "last_purchase_days_ago",
    "acquisition_cost",
    "converted",
    "campaign_revenue",
    "clv_estimate",
    "avg_charge_per_month",
    "roas",
]
CATEGORICAL = ["gender", "region", "contract_type", "channel"]
FEATURE_COLUMNS = NUMERIC + CATEGORICAL

HIGH_RISK = 0.50
MEDIUM_RISK = 0.25
CONTRACT_ORDER = ["Month-to-Month", "One Year", "Two Year"]
PORTFOLIO_AGE = 49
PORTFOLIO_GENDER = "Female"

TIER_STYLE = {
    "High": ("#9B1C1C", "#FDECEC"),
    "Medium": ("#92400E", "#FEF3C7"),
    "Low": ("#065F46", "#ECFDF5"),
}

st.set_page_config(
    page_title="Omnichannel Customer Churn & Marketing ROI Engine",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_scored_customers():
    """Scored customer file used by the executive and marketing views."""
    frame = pd.read_csv(EXPORT_PATH)
    frame["churn"] = frame["churn"].astype(int)
    frame["converted"] = frame["converted"].astype(int)
    return frame


@st.cache_data(show_spinner=False)
def load_sql_insights():
    """Combined result of the five business SQL queries."""
    return pd.read_csv(INSIGHTS_PATH, low_memory=False)


@st.cache_data(show_spinner=False)
def load_database_profile():
    """Confirm the SQLite warehouse is present and return table counts."""
    conn = sqlite3.connect(DB_PATH)
    try:
        customers = int(pd.read_sql_query("SELECT COUNT(*) AS n FROM customers", conn).iloc[0, 0])
        campaigns = int(
            pd.read_sql_query("SELECT COUNT(*) AS n FROM marketing_campaigns", conn).iloc[0, 0]
        )
    finally:
        conn.close()
    return {"customers": customers, "campaigns": campaigns}


@st.cache_resource(show_spinner=False)
def load_model():
    """Saved sklearn pipeline (preprocessor + gradient boosting classifier)."""
    return joblib.load(MODEL_PATH)


def require_artifacts():
    """Stop the app with a clear message when a required file is missing."""
    missing = [
        path
        for path in (EXPORT_PATH, DB_PATH, INSIGHTS_PATH, MODEL_PATH)
        if not path.exists()
    ]
    if not missing:
        return
    names = ", ".join(str(path.relative_to(ROOT)) for path in missing)
    st.error(
        f"Missing required file(s): {names}. "
        "Run src/1_generate_data.py, src/2_run_sql_checks.py, and src/3_train_model.py first."
    )
    st.stop()


def apply_filters(frame, regions, contracts, channels, tiers):
    """Keep rows that match every sidebar selection."""
    mask = (
        frame["region"].isin(regions)
        & frame["contract_type"].isin(contracts)
        & frame["channel"].isin(channels)
        & frame["risk_tier"].isin(tiers)
    )
    return frame.loc[mask].copy()


def money(value):
    """Format a dollar amount with thousands separators."""
    return f"${value:,.0f}"


def risk_tier_from_probability(probability):
    """High at 50%+, Medium at 25%+, otherwise Low. Same cutoffs as training."""
    if probability >= HIGH_RISK:
        return "High"
    if probability >= MEDIUM_RISK:
        return "Medium"
    return "Low"


def channel_profiles(frame):
    """Typical acquisition economics for each channel, used by the simulator."""
    profiles = {}
    for channel, group in frame.groupby("channel"):
        cost = float(group["acquisition_cost"].median())
        conversion_rate = float(group["converted"].mean())
        converted = int(conversion_rate >= 0.5)
        if converted:
            revenue = float(group.loc[group["converted"] == 1, "campaign_revenue"].median())
        else:
            revenue = 0.0
        roas = revenue / cost if cost else 0.0
        profiles[channel] = {
            "acquisition_cost": round(cost, 2),
            "converted": converted,
            "campaign_revenue": round(revenue, 2),
            "roas": round(roas, 6),
            "conversion_rate": conversion_rate,
        }
    return profiles


def build_feature_row(inputs, profiles):
    """Assemble one model row from the simulator inputs.

    Age and gender stay at the portfolio median and mode. Campaign fields
    follow the selected channel so the score reflects a typical acquisition
    on that channel. Lifetime value fields are derived from tenure and price.
    """
    profile = profiles[inputs["channel"]]
    tenure = float(inputs["tenure_months"])
    monthly = float(inputs["monthly_charges"])
    total_charges = round(tenure * monthly, 2)
    row = {
        "age": PORTFOLIO_AGE,
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": total_charges,
        "support_tickets": int(inputs["support_tickets"]),
        "last_purchase_days_ago": int(inputs["last_purchase_days_ago"]),
        "acquisition_cost": profile["acquisition_cost"],
        "converted": profile["converted"],
        "campaign_revenue": profile["campaign_revenue"],
        "clv_estimate": round(monthly * tenure, 2),
        "avg_charge_per_month": round(total_charges / tenure, 6) if tenure else 0.0,
        "roas": profile["roas"],
        "gender": PORTFOLIO_GENDER,
        "region": inputs["region"],
        "contract_type": inputs["contract_type"],
        "channel": inputs["channel"],
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def retention_recommendations(inputs, tier):
    """Short save-desk actions tied to the drivers the model actually uses."""
    actions = []
    contract = inputs["contract_type"]
    tickets = inputs["support_tickets"]
    tenure = inputs["tenure_months"]
    recency = inputs["last_purchase_days_ago"]
    charges = inputs["monthly_charges"]
    channel = inputs["channel"]

    if tier == "High":
        actions.append(
            "Place this account on the weekly save desk. Predicted churn probability is 50% or higher."
        )
    elif tier == "Medium":
        actions.append(
            "Add this account to the monthly retention queue. Predicted probability is between 25% and 50%."
        )

    if contract == "Month-to-Month":
        actions.append(
            "Offer a 12-month term with a loyalty credit. Month-to-month is the strongest churn driver in the model."
        )
    if tickets >= 4:
        actions.append(
            "Open a service-recovery case before the next bill. Four or more support tickets is the second-strongest driver."
        )
    if tenure <= 6:
        actions.append(
            "Assign an onboarding specialist. The first six months carry the highest tenure risk."
        )
    elif tenure <= 12:
        actions.append(
            "Schedule a value review before the one-year mark, while the relationship is still forming."
        )
    if recency >= 180:
        actions.append(
            "Trigger a win-back offer. This customer has not purchased in six months or more."
        )
    elif recency >= 90:
        actions.append("Send a usage or replenishment nudge. Purchase recency is slipping past 90 days.")
    if charges >= 90:
        actions.append(
            "Review the plan against actual usage. A high monthly charge raises the dollars lost if the account leaves."
        )
    if channel in {"Display Ads", "Search Ads"} and tier != "Low":
        actions.append(
            f"Protect the acquisition investment. {channel} returns less revenue per dollar than Email or Referral."
        )
    if tier == "Low" and len(actions) == 0:
        actions.append(
            "Risk is low. Keep the standard engagement cadence and watch support tickets for a change."
        )
    return actions[:4]


def chart_layout(fig, height=380):
    """Shared Plotly layout so the three tabs look like one product."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=13, color="#1F2933"),
        title_font_size=16,
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E6ECF2")
    return fig


def churn_by_contract_chart(frame):
    """Observed churn rate for each contract in the filtered portfolio."""
    grouped = (
        frame.groupby("contract_type", as_index=False)
        .agg(customers=("customer_id", "count"), churn_rate=("churn", "mean"))
    )
    grouped["churn_rate_pct"] = (grouped["churn_rate"] * 100).round(2)
    grouped["contract_type"] = pd.Categorical(
        grouped["contract_type"], CONTRACT_ORDER, ordered=True
    )
    grouped = grouped.sort_values("contract_type")
    fig = px.bar(
        grouped,
        x="contract_type",
        y="churn_rate_pct",
        text="churn_rate_pct",
        custom_data=["customers"],
        title="Churn Rate by Contract Type",
        labels={"contract_type": "Contract", "churn_rate_pct": "Churn rate (%)"},
        color_discrete_sequence=["#0F6E6E"],
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        hovertemplate="%{x}<br>Churn rate: %{y:.1f}%<br>Customers: %{customdata[0]:,}<extra></extra>",
        cliponaxis=False,
    )
    fig.update_yaxes(range=[0, max(grouped["churn_rate_pct"].max() * 1.25, 10)])
    return chart_layout(fig)


def revenue_by_region_chart(frame):
    """Model-weighted annual revenue at risk, highest region first."""
    grouped = (
        frame.groupby("region", as_index=False)["revenue_at_risk"]
        .sum()
        .sort_values("revenue_at_risk", ascending=False)
    )
    grouped["revenue_at_risk"] = grouped["revenue_at_risk"].round(2)
    fig = px.bar(
        grouped,
        x="region",
        y="revenue_at_risk",
        text="revenue_at_risk",
        title="Annual Revenue at Risk by Region",
        labels={"region": "Region", "revenue_at_risk": "Annual revenue at risk"},
        color_discrete_sequence=["#1F4E79"],
    )
    fig.update_traces(
        texttemplate="$%{text:,.0f}",
        textposition="outside",
        hovertemplate="%{x}<br>Revenue at risk: $%{y:,.0f}<extra></extra>",
        cliponaxis=False,
    )
    fig.update_yaxes(range=[0, grouped["revenue_at_risk"].max() * 1.25])
    return chart_layout(fig)


def channel_metrics(frame):
    """ROAS, conversion, and churn at channel grain. ROAS is revenue / spend."""
    grouped = frame.groupby("channel", as_index=False).agg(
        customers=("customer_id", "count"),
        spend=("acquisition_cost", "sum"),
        campaign_revenue=("campaign_revenue", "sum"),
        conversion_rate=("converted", "mean"),
        churn_rate=("churn", "mean"),
    )
    grouped["roas"] = np.divide(
        grouped["campaign_revenue"],
        grouped["spend"],
        out=np.zeros(len(grouped)),
        where=grouped["spend"] != 0,
    )
    grouped["conversion_rate_pct"] = grouped["conversion_rate"] * 100
    grouped["churn_rate_pct"] = grouped["churn_rate"] * 100
    return grouped.sort_values("roas", ascending=False)


def metric_bar(frame, y_col, title, y_title, text_prefix="", text_suffix="", color="#0F6E6E"):
    """One horizontal comparison so ROAS, conversion, and churn share a layout."""
    ordered = frame.sort_values(y_col, ascending=True)
    fig = px.bar(
        ordered,
        x=y_col,
        y="channel",
        orientation="h",
        title=title,
        labels={"channel": "", y_col: y_title},
        color_discrete_sequence=[color],
    )
    fig.update_traces(
        texttemplate=f"{text_prefix}%{{x:,.2f}}{text_suffix}" if y_col == "roas" else f"%{{x:.1f}}{text_suffix}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>" + y_title + ": %{x:,.2f}<extra></extra>",
    )
    span = ordered[y_col].max()
    fig.update_xaxes(range=[0, span * 1.35 if span else 1])
    return chart_layout(fig, height=360)


def compact_insight(frame):
    """Drop columns that are empty for the selected SQL query."""
    keep = [column for column in frame.columns if frame[column].notna().any()]
    view = frame[keep].copy()
    for column in view.select_dtypes(include="number").columns:
        view[column] = view[column].round(2)
    return view


def tier_badge(tier):
    """Colored pill for High, Medium, or Low risk."""
    ink, wash = TIER_STYLE[tier]
    st.markdown(
        (
            f"<div style='display:inline-block;padding:8px 14px;border-radius:999px;"
            f"background:{wash};color:{ink};font-weight:700;letter-spacing:0.02em;'>"
            f"{tier} risk</div>"
        ),
        unsafe_allow_html=True,
    )


def render_sidebar(frame):
    """Commercial filters plus a short note on the loaded warehouse."""
    st.sidebar.header("Portfolio filters")
    st.sidebar.caption("Filters apply to the Executive and Marketing tabs.")
    regions = st.sidebar.multiselect(
        "Region",
        sorted(frame["region"].unique()),
        default=sorted(frame["region"].unique()),
    )
    contracts = st.sidebar.multiselect(
        "Contract type",
        CONTRACT_ORDER,
        default=CONTRACT_ORDER,
    )
    channels = st.sidebar.multiselect(
        "Channel",
        sorted(frame["channel"].unique()),
        default=sorted(frame["channel"].unique()),
    )
    tiers = st.sidebar.multiselect(
        "Risk tier",
        ["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
    profile = load_database_profile()
    st.sidebar.divider()
    st.sidebar.caption(
        f"Warehouse: {profile['customers']:,} customers and "
        f"{profile['campaigns']:,} campaigns in data/churn.db."
    )
    st.sidebar.caption("Scores and revenue at risk come from data/powerbi_export.csv.")
    return regions, contracts, channels, tiers


def render_overview(frame):
    """KPI cards and the two executive charts."""
    if frame.empty:
        st.warning("No customers match the current filters. Widen the sidebar selections.")
        return

    customers = len(frame)
    churn_rate = frame["churn"].mean() * 100
    high_risk = int((frame["risk_tier"] == "High").sum())
    revenue = float(frame["revenue_at_risk"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{customers:,}")
    c2.metric(
        "Overall Churn Rate",
        f"{churn_rate:.1f}%",
        help="Observed share of customers with churn = 1 in the filtered portfolio.",
    )
    c3.metric(
        "High-Risk Customers",
        f"{high_risk:,}",
        help="Customers whose model probability is 50% or higher.",
    )
    c4.metric(
        "Total Annual Revenue at Risk",
        money(revenue),
        help="Sum of monthly charges × 12 × model churn probability.",
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(churn_by_contract_chart(frame), use_container_width=True)
    with right:
        st.plotly_chart(revenue_by_region_chart(frame), use_container_width=True)

    st.caption(
        "Churn rate is observed. Revenue at risk is the model's probability-weighted "
        "annual run-rate (monthly charges × 12 × churn probability), not cash already lost."
    )


def high_risk_targets(frame):
    """Active customers the model still rates High. These are the save-desk list."""
    columns = [
        "customer_id",
        "region",
        "contract_type",
        "channel",
        "tenure_months",
        "monthly_charges",
        "support_tickets",
        "last_purchase_days_ago",
        "churn_probability",
        "risk_tier",
        "revenue_at_risk",
    ]
    targets = frame.loc[(frame["risk_tier"] == "High") & (frame["churn"] == 0), columns]
    return targets.sort_values("revenue_at_risk", ascending=False)


def render_marketing(frame, insights):
    """Channel economics, the audited SQL extracts, and the retention download."""
    st.subheader("Channel economics")
    st.caption(
        "ROAS is campaign revenue divided by acquisition spend. "
        "Conversion and churn are observed rates in the filtered portfolio."
    )
    if frame.empty:
        st.warning("No customers match the current filters. Widen the sidebar selections.")
    else:
        metrics = channel_metrics(frame)
        show = metrics[
            ["channel", "customers", "roas", "conversion_rate_pct", "churn_rate_pct", "spend", "campaign_revenue"]
        ].copy()
        show.columns = [
            "Channel",
            "Customers",
            "ROAS",
            "Conversion Rate %",
            "Churn Rate %",
            "Spend",
            "Campaign Revenue",
        ]
        st.dataframe(
            show.style.format(
                {
                    "ROAS": "{:.2f}",
                    "Conversion Rate %": "{:.1f}",
                    "Churn Rate %": "{:.1f}",
                    "Spend": "${:,.0f}",
                    "Campaign Revenue": "${:,.0f}",
                    "Customers": "{:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        a, b, c = st.columns(3)
        with a:
            st.plotly_chart(
                metric_bar(metrics, "roas", "ROAS by Channel", "ROAS", color="#0F6E6E"),
                use_container_width=True,
            )
        with b:
            st.plotly_chart(
                metric_bar(
                    metrics,
                    "conversion_rate_pct",
                    "Conversion Rate by Channel",
                    "Conversion rate (%)",
                    text_suffix="%",
                    color="#1F4E79",
                ),
                use_container_width=True,
            )
        with c:
            st.plotly_chart(
                metric_bar(
                    metrics,
                    "churn_rate_pct",
                    "Churn Rate by Channel",
                    "Churn rate (%)",
                    text_suffix="%",
                    color="#9B1C1C",
                ),
                use_container_width=True,
            )

    st.subheader("SQL query insights")
    st.caption(
        "These tables are the saved output of sql/2_business_queries.sql "
        "(data/sql_insights_summary.csv). They describe the full warehouse, not the sidebar filter."
    )
    query_names = (
        insights.sort_values("query_number")
        .groupby("query_number", as_index=False)["query_name"]
        .first()
    )
    labels = [
        f"Query {int(row.query_number)}: {row.query_name}"
        for row in query_names.itertuples(index=False)
    ]
    selected = st.selectbox("Insight", labels, index=2)
    query_number = int(selected.split(":", 1)[0].replace("Query", "").strip())
    view = compact_insight(insights.loc[insights["query_number"] == query_number])
    st.dataframe(view, use_container_width=True, hide_index=True, height=320)
    st.caption(f"{len(view):,} rows in this query result.")

    st.subheader("High-risk retention targets")
    targets = high_risk_targets(frame)
    st.caption(
        "Active customers (churn = 0) with model risk tier High, limited to the current "
        "region, contract, channel, and risk-tier filters. Sorted by annual revenue at risk."
    )
    st.write(f"{len(targets):,} accounts on the save-desk list.")
    st.download_button(
        "Download high-risk retention targets",
        data=targets.to_csv(index=False).encode("utf-8"),
        file_name="high_risk_retention_targets.csv",
        mime="text/csv",
        disabled=targets.empty,
    )


def render_simulator(model, profiles):
    """What-if score for a single customer profile."""
    st.subheader("Score a customer profile")
    st.caption(
        "Age is held at the portfolio median (49) and gender at the portfolio mode (Female). "
        "Acquisition cost, conversion, and ROAS follow the typical customer on the selected channel. "
        "Lifetime charges are tenure × monthly price, the same definition used in training."
    )

    with st.form("churn_simulator"):
        left, right = st.columns(2)
        with left:
            tenure = st.slider("Tenure (months)", min_value=1, max_value=72, value=12)
            monthly = st.slider("Monthly charges ($)", min_value=20.0, max_value=120.0, value=70.0, step=0.5)
            tickets = st.slider("Support tickets", min_value=0, max_value=8, value=3)
            recency = st.slider("Days since last purchase", min_value=1, max_value=365, value=45)
        with right:
            contract = st.selectbox("Contract type", CONTRACT_ORDER, index=0)
            region = st.selectbox("Region", ["North", "South", "East", "West"])
            channel = st.selectbox(
                "Acquisition channel",
                ["Search Ads", "Social Media", "Email", "Display Ads", "Referral"],
            )
        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        inputs = {
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "support_tickets": tickets,
            "last_purchase_days_ago": recency,
            "contract_type": contract,
            "region": region,
            "channel": channel,
        }
        features = build_feature_row(inputs, profiles)
        probability = float(model.predict_proba(features)[0, 1])
        tier = risk_tier_from_probability(probability)
        st.session_state["simulation"] = {
            "inputs": inputs,
            "probability": probability,
            "tier": tier,
            "revenue_at_risk": round(monthly * 12 * probability, 2),
            "actions": retention_recommendations(inputs, tier),
        }

    result = st.session_state.get("simulation")
    if result is None:
        st.info("Set the profile and click Predict Churn Risk.")
        return

    probability = result["probability"]
    tier = result["tier"]
    revenue = result["revenue_at_risk"]

    m1, m2, m3 = st.columns([1.2, 1, 1.3])
    with m1:
        st.metric("Churn probability", f"{probability * 100:.1f}%")
        st.progress(min(max(probability, 0.0), 1.0))
    with m2:
        st.markdown("**Risk tier**")
        tier_badge(tier)
    with m3:
        st.metric(
            "Estimated annual revenue at risk",
            money(revenue),
            help="Monthly charges × 12 × predicted churn probability.",
        )

    st.markdown("**Retention recommendations**")
    for action in result["actions"]:
        st.markdown(f"- {action}")


def main():
    require_artifacts()
    customers = load_scored_customers()
    insights = load_sql_insights()
    model = load_model()
    load_database_profile()
    profiles = channel_profiles(customers)

    st.title("Omnichannel Customer Churn & Marketing ROI Engine")
    st.caption(
        "Where revenue is leaking, which acquisition channels earn their spend, "
        "and which live profile a save desk should call first."
    )

    regions, contracts, channels, tiers = render_sidebar(customers)
    filtered = apply_filters(customers, regions, contracts, channels, tiers)

    overview, marketing, simulator = st.tabs(
        [
            "Executive Overview & Revenue at Risk",
            "Marketing Channel ROI & SQL Insights",
            "Live Churn Risk Simulator",
        ]
    )
    with overview:
        render_overview(filtered)
    with marketing:
        render_marketing(filtered, insights)
    with simulator:
        render_simulator(model, profiles)


if __name__ == "__main__":
    main()
