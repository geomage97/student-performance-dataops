import streamlit as st
import pandas as pd
import plotly.express as px
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(page_title="Data Overview", layout="wide")
st.title("Data Overview")

# Load raw data
try:
    from src.data.ingest import load_raw_data, create_target

    df = load_raw_data()
    df = create_target(df)
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

# Key metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Students", len(df))
col2.metric("Features", len(df.columns))
col3.metric("Pass Rate", f"{df['passed'].mean():.1%}")
col4.metric("Avg Final Grade", f"{df['G3'].mean():.1f}")

st.divider()

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "Correlations", "Raw Data", "Validation"])

with tab1:
    st.subheader("Feature Distributions")
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    selected_col = st.selectbox("Select feature:", numeric_cols, index=numeric_cols.index("G3") if "G3" in numeric_cols else 0)
    fig = px.histogram(df, x=selected_col, color="passed", barmode="overlay",
                       color_discrete_map={1: "#2ecc71", 0: "#e74c3c"},
                       labels={"passed": "Passed"}, title=f"Distribution of {selected_col}")
    st.plotly_chart(fig, use_container_width=True)

    # Class balance
    st.subheader("Class Balance")
    balance = df["passed"].value_counts().reset_index()
    balance.columns = ["Status", "Count"]
    balance["Status"] = balance["Status"].map({1: "Pass", 0: "Fail"})
    fig2 = px.pie(balance, names="Status", values="Count", color="Status",
                  color_discrete_map={"Pass": "#2ecc71", "Fail": "#e74c3c"})
    st.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("Correlation Matrix")
    numeric_df = df.select_dtypes(include=["number"])
    corr = numeric_df.corr()
    fig3 = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                     title="Feature Correlations")
    st.plotly_chart(fig3, use_container_width=True)

with tab3:
    st.subheader("Raw Dataset")
    st.dataframe(df, use_container_width=True, height=400)

with tab4:
    st.subheader("Data Validation Results")
    validation_path = Path("data/validated/latest_validation.json")
    if validation_path.exists():
        with open(validation_path) as f:
            validation = json.load(f)

        status = "PASSED" if validation["success"] else "FAILED"
        st.metric("Overall Status", status)

        checks_df = pd.DataFrame(validation["checks"])
        checks_df["status"] = checks_df["passed"].map({True: "✅ PASS", False: "❌ FAIL"})
        st.dataframe(checks_df[["name", "status", "details"]], use_container_width=True)
    else:
        st.warning("No validation results found. Run the data pipeline first.")

    # Feature store versions
    st.subheader("Feature Store Versions")
    try:
        from src.data.feature_store import list_versions
        versions = list_versions()
        if versions:
            versions_df = pd.DataFrame(versions)
            st.dataframe(versions_df, use_container_width=True)
        else:
            st.info("No feature versions found yet.")
    except Exception as e:
        st.warning(f"Could not load versions: {e}")
