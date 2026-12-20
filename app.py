"""
app.py
Interactive Sanctions Name-Screening & Threshold Tuning Simulator.
Run locally with: streamlit run app.py
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Sanctions Screening Threshold Simulator",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
APP_DATA_DIR = BASE_DIR / "data" / "app_data"


# ---------------------------------------------------------------------------
# Cached Data Loader
# ---------------------------------------------------------------------------
@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    customers = pd.read_parquet(APP_DATA_DIR / "customers.parquet")
    alerts = pd.read_parquet(APP_DATA_DIR / "alerts.parquet")

    # Pre-merge ground truth labels once in memory for instant slider updates
    merged = alerts.merge(
        customers[["customer_id", "is_true_match", "source_ent_num", "mutation_type"]],
        on="customer_id",
        how="left",
    )
    merged["is_exact_true_hit"] = (
        (merged["is_true_match"] == 1)
        & (merged["matched_ent_num"] == merged["source_ent_num"])
    )
    return customers, merged


@st.cache_data
def compute_curve(merged: pd.DataFrame, total_true: int, strategy: str, fixed_jw: int) -> pd.DataFrame:
    """Pre-computes the 75-98% operating curve for the active strategy."""
    rows = []
    for t in range(75, 99):
        if strategy == "Token Sort Ratio":
            flagged = merged[merged["tsr_score"] >= t]
        elif strategy == "Jaro-Winkler":
            flagged = merged[merged["jw_score"] >= t]
        else:  # Asymmetric Hybrid: sweep TSR while holding JW at slider value
            flagged = merged[(merged["tsr_score"] >= t) | (merged["jw_score"] >= fixed_jw)]

        tp = int(flagged.loc[flagged["is_exact_true_hit"], "customer_id"].nunique())
        fp = int((~flagged["is_exact_true_hit"]).sum())
        rows.append({
            "threshold": t,
            "recall_pct": round((tp / total_true) * 100.0, 2),
            "fp_alerts": fp,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Load Data
# ---------------------------------------------------------------------------
try:
    customers_df, merged_alerts = load_data()
except FileNotFoundError:
    st.error("App data not found. Run `python src/05_export_app_data.py` first.")
    st.stop()

true_customers = customers_df[customers_df["is_true_match"] == 1].copy()
total_true_matches = len(true_customers)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Screening Controls")

strategy = st.sidebar.radio(
    "Matching Strategy",
    ["Token Sort Ratio", "Jaro-Winkler", "Asymmetric Hybrid (TSR OR JW)"],
    index=0,
)

if strategy == "Token Sort Ratio":
    tsr_thresh = st.sidebar.slider("Token Sort Ratio Threshold (%)", 75, 98, 80, 1)
    jw_thresh = None
    active_flagged = merged_alerts[merged_alerts["tsr_score"] >= tsr_thresh]
    active_x = tsr_thresh
elif strategy == "Jaro-Winkler":
    jw_thresh = st.sidebar.slider("Jaro-Winkler Threshold (%)", 75, 98, 88, 1)
    tsr_thresh = None
    active_flagged = merged_alerts[merged_alerts["jw_score"] >= jw_thresh]
    active_x = jw_thresh
else:
    tsr_thresh = st.sidebar.slider("Token Sort Ratio Threshold (%)", 75, 98, 84, 1)
    jw_thresh = st.sidebar.slider("Jaro-Winkler Threshold (%)", 75, 98, 95, 1)
    active_flagged = merged_alerts[
        (merged_alerts["tsr_score"] >= tsr_thresh)
        | (merged_alerts["jw_score"] >= jw_thresh)
    ]
    active_x = tsr_thresh

st.sidebar.divider()
st.sidebar.header("👥 Operations Capacity")
mins_per_alert = st.sidebar.number_input("Minutes per L1 Alert", min_value=1.0, max_value=15.0, value=3.0, step=0.5)
pod_size = st.sidebar.number_input("Analysts on Floor (Pod Size)", min_value=1, max_value=50, value=15, step=1)

# ---------------------------------------------------------------------------
# Live Metrics Calculation
# ---------------------------------------------------------------------------
caught_ids = set(active_flagged.loc[active_flagged["is_exact_true_hit"], "customer_id"])
tp = len(caught_ids)
fn = total_true_matches - tp
recall_pct = (tp / total_true_matches) * 100.0
fp_alerts = int((~active_flagged["is_exact_true_hit"]).sum())
total_alerts = len(active_flagged)
est_hours = (total_alerts * mins_per_alert) / 60.0
hours_per_analyst = est_hours / pod_size

# ---------------------------------------------------------------------------
# Header & KPI Row
# ---------------------------------------------------------------------------
st.title("🛡️ Sanctions Name-Screening & Threshold Tuning Simulator")
st.caption(
    "Live OFAC SDN & Alias Watchlist (39,221 names) screened against 5,000 synthetic customers "
    "(4,850 clean + 150 obfuscated true matches)."
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Recall (Detection Rate)", f"{recall_pct:.2f}%", f"{tp} / {total_true_matches} caught")
k2.metric("False Negatives (Missed)", f"{fn}", delta_color="inverse")
k3.metric("False Positive Alerts", f"{fp_alerts:,}")
k4.metric("Total L1 Review Time", f"{est_hours:,.1f} hrs")
k5.metric(f"Workload / Analyst ({pod_size} pod)", f"{hours_per_analyst:,.2f} hrs")

st.divider()

# ---------------------------------------------------------------------------
# Main Charts Row
# ---------------------------------------------------------------------------
col_left, col_right = st.columns([1.3, 1])

with col_left:
    st.subheader("Recall vs. False Positive Trade-off Curve")
    curve_df = compute_curve(
        merged_alerts,
        total_true_matches,
        strategy,
        jw_thresh if jw_thresh is not None else 95,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["recall_pct"],
            name="Recall (%)",
            mode="lines+markers",
            line=dict(color="#2ca02c", width=3),
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["fp_alerts"].replace(0, 0.5),
            name="False Positive Alerts (Log)",
            mode="lines",
            line=dict(color="#d62728", width=2, dash="dash"),
            yaxis="y2",
        )
    )
    fig.add_vline(
        x=active_x,
        line_width=2,
        line_dash="dot",
        line_color="#1f77b4",
        annotation_text=f"Current: {active_x}%",
        annotation_position="top right",
    )

    fig.update_layout(
        xaxis_title="Threshold (%)" if strategy != "Asymmetric Hybrid (TSR OR JW)" else f"TSR Threshold (%) [JW fixed at {jw_thresh}%]",
        yaxis=dict(title="Recall (%)", range=[0, 105]),
        yaxis2=dict(title="False Positive Alerts (Log)", overlaying="y", side="right", type="log"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Missed True Matches by Obfuscation Type")
    missed_df = true_customers[~true_customers["customer_id"].isin(caught_ids)]

    all_types = sorted(true_customers["mutation_type"].unique())
    fn_by_type = missed_df["mutation_type"].value_counts().reindex(all_types, fill_value=0).reset_index()
    fn_by_type.columns = ["Obfuscation Type", "Missed Count"]

    bar_fig = px.bar(
        fn_by_type,
        x="Obfuscation Type",
        y="Missed Count",
        text="Missed Count",
        color="Missed Count",
        color_continuous_scale="Reds",
    )
    bar_fig.update_traces(textposition="outside")
    bar_fig.update_layout(
        coloraxis_showscale=False,
        height=420,
        margin=dict(l=20, r=20, t=40, b=20),
        yaxis_range=[0, max(5, fn_by_type["Missed Count"].max() + 3)],
    )
    st.plotly_chart(bar_fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Live Drilldown Table: Exact Missed Sanctioned Entities
# ---------------------------------------------------------------------------
st.subheader(f"🔍 False Negative Drilldown ({fn} Missed Entities at Current Threshold)")
if missed_df.empty:
    st.success("Zero False Negatives! All 150 obfuscated sanctioned entities were caught at this threshold.")
else:
    display_cols = ["customer_id", "full_name", "mutation_type", "source_ent_num"]
    st.dataframe(
        missed_df[display_cols].rename(
            columns={
                "customer_id": "Customer ID",
                "full_name": "Obfuscated Customer Name",
                "mutation_type": "Obfuscation Type",
                "source_ent_num": "OFAC Entity #",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )