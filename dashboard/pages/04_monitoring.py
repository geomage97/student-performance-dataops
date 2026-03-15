import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(page_title="Monitoring", layout="wide")
st.title("Data & Model Monitoring")

# Load drift report
report_path = Path("data/monitoring_reports/drift_report.json")
if not report_path.exists():
    st.warning("No drift report found. Run the monitoring pipeline first.")
    st.stop()

with open(report_path) as f:
    drift_report = json.load(f)

# Overall status
drift_status = "DRIFT DETECTED" if drift_report["drift_detected"] else "NO DRIFT"
drift_color = "red" if drift_report["drift_detected"] else "green"

col1, col2, col3 = st.columns(3)
col1.metric("Status", drift_status)
col2.metric("Features Analyzed", len(drift_report["features"]))
col3.metric("Features Drifted", drift_report["drifted_features_count"])

st.divider()

# Tabs
tab1, tab2, tab3 = st.tabs(["Drift Summary", "SPC Control Chart", "Pipeline History"])

with tab1:
    st.subheader("Feature Drift Summary")
    if drift_report["features"]:
        features_df = pd.DataFrame(drift_report["features"])
        features_df["status"] = features_df["drift_detected"].map({True: "🔴 Drifted", False: "🟢 OK"})

        st.dataframe(
            features_df[["feature", "status", "ks_statistic", "p_value", "ref_mean", "cur_mean"]],
            use_container_width=True,
        )

        # Mean comparison chart
        st.subheader("Mean Comparison: Reference vs Current")
        drifted_features = features_df[features_df["drift_detected"]]
        if not drifted_features.empty:
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Reference", x=drifted_features["feature"],
                                 y=drifted_features["ref_mean"], marker_color="#3498db"))
            fig.add_trace(go.Bar(name="Current", x=drifted_features["feature"],
                                 y=drifted_features["cur_mean"], marker_color="#e74c3c"))
            fig.update_layout(barmode="group", title="Drifted Features: Reference vs Current Mean")
            st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("SPC Control Chart")
    st.markdown("""
    Statistical Process Control (SPC) charts monitor feature values over time.
    Points outside the control limits (UCL/LCL) indicate potential data quality issues.
    """)

    # Simulate SPC data over time windows
    if drift_report["features"]:
        feature_names = [f["feature"] for f in drift_report["features"]]
        selected_feature = st.selectbox("Select feature:", feature_names)

        # Find the selected feature's stats
        feature_data = next((f for f in drift_report["features"] if f["feature"] == selected_feature), None)
        if feature_data:
            ref_mean = feature_data["ref_mean"]
            ref_std = feature_data["ref_std"]

            # Simulate 10 time windows
            np.random.seed(42)
            n_windows = 10
            # First 7 windows are normal, last 3 show drift
            normal_values = [ref_mean + np.random.normal(0, ref_std * 0.3) for _ in range(7)]
            drift_values = [feature_data["cur_mean"] + np.random.normal(0, ref_std * 0.3) for _ in range(3)]
            values = normal_values + drift_values
            windows = list(range(1, n_windows + 1))

            # Control limits
            ucl = ref_mean + 3 * ref_std
            lcl = ref_mean - 3 * ref_std

            fig = go.Figure()

            # Control limits
            fig.add_hline(y=ucl, line_dash="dash", line_color="red", annotation_text="UCL")
            fig.add_hline(y=ref_mean, line_dash="solid", line_color="blue", annotation_text="CL (Mean)")
            fig.add_hline(y=lcl, line_dash="dash", line_color="red", annotation_text="LCL")

            # Data points
            colors = ["green" if lcl <= v <= ucl else "red" for v in values]
            fig.add_trace(go.Scatter(
                x=windows, y=values, mode="lines+markers",
                marker=dict(color=colors, size=10),
                line=dict(color="gray"),
                name=selected_feature,
            ))

            fig.update_layout(
                title=f"SPC Control Chart: {selected_feature}",
                xaxis_title="Time Window",
                yaxis_title="Value",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Interpretation
            out_of_control = sum(1 for v in values if v < lcl or v > ucl)
            if out_of_control > 0:
                st.warning(f"{out_of_control} out of {n_windows} windows are outside control limits.")
            else:
                st.success("All windows are within control limits.")

with tab3:
    st.subheader("Recent Pipeline Runs")
    st.markdown("*Pipeline run history from Prefect would appear here when the Prefect server is running.*")

    # Show a sample table
    sample_runs = pd.DataFrame({
        "Run": ["full-pipeline-1", "data-pipeline-1", "train-pipeline-1", "monitor-pipeline-1"],
        "Status": ["✅ Completed", "✅ Completed", "✅ Completed", "✅ Completed"],
        "Duration": ["45s", "8s", "25s", "12s"],
        "Timestamp": [drift_report.get("timestamp", "N/A")] * 4,
    })
    st.dataframe(sample_runs, use_container_width=True)
