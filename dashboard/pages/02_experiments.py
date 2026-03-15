import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(page_title="Experiments", layout="wide")
st.title("Model Experiments")

try:
    from src.models.evaluate import get_experiment_results, generate_comparison_table
    comparison = generate_comparison_table()
except Exception as e:
    st.error(f"Could not load experiments: {e}")
    st.info("Run the training pipeline first to generate experiment results.")
    st.stop()

if comparison.empty:
    st.warning("No experiment runs found. Run the training pipeline first.")
    st.stop()

# Comparison table
st.subheader("Model Comparison")

# Highlight best model
display_cols = ["runName", "accuracy", "precision", "recall", "f1_score", "auc_roc", "training_time_seconds"]
available_cols = [c for c in display_cols if c in comparison.columns]

if available_cols:
    display_df = comparison[available_cols].copy()

    # Find champion
    if "f1_score" in display_df.columns:
        best_idx = display_df["f1_score"].idxmax()
        st.dataframe(
            display_df.style.highlight_max(subset=["f1_score", "accuracy", "auc_roc"], color="#2ecc71")
            if all(c in display_df.columns for c in ["f1_score", "accuracy", "auc_roc"])
            else display_df,
            use_container_width=True,
        )

        champion = display_df.loc[best_idx]
        champion_name = champion.get("runName", "Unknown")
        st.success(f"Champion Model: **{champion_name}** (F1 = {champion['f1_score']:.4f})")
    else:
        st.dataframe(display_df, use_container_width=True)

st.divider()

# Metrics bar chart
st.subheader("Metrics Comparison")
metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
available_metrics = [m for m in metrics_to_plot if m in comparison.columns]

if available_metrics and "runName" in comparison.columns:
    melted = comparison.melt(id_vars=["runName"], value_vars=available_metrics,
                             var_name="Metric", value_name="Score")
    fig = px.bar(melted, x="Metric", y="Score", color="runName", barmode="group",
                 title="Model Metrics Comparison", color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

# Feature importance (if available from MLflow artifacts)
st.subheader("Training Time")
if "training_time_seconds" in comparison.columns and "runName" in comparison.columns:
    fig2 = px.bar(comparison, x="runName", y="training_time_seconds",
                  title="Training Time (seconds)", color="runName",
                  color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig2, use_container_width=True)
