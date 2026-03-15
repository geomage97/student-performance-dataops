import streamlit as st

st.set_page_config(
    page_title="Student Performance DataOps",
    page_icon="🎓",
    layout="wide",
)

st.title("Student Performance Prediction")
st.subheader("DataOps Dashboard")

st.markdown("""
This dashboard demonstrates a complete **DataOps pipeline** for predicting student performance.

### Pages

- **Data Overview** — Explore the dataset, view distributions, and check data quality validation results
- **Experiments** — Compare ML models trained with MLflow experiment tracking
- **Predictions** — Make predictions using the deployed model
- **Monitoring** — Monitor data drift and view SPC control charts

### Architecture

```
Raw Data → Validation → Preprocessing → Feature Store → Model Training → API Serving → Monitoring
```

Use the sidebar to navigate between pages.
""")

st.sidebar.success("Select a page above to get started.")
