import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(page_title="Predictions", layout="wide")
st.title("Predict Student Performance")


@st.cache_resource
def load_scaler_and_columns():
    """Load the scaler and feature columns used during training."""
    artifacts_dir = Path("data/artifacts")
    try:
        scaler = joblib.load(artifacts_dir / "scaler.joblib")
        feature_columns = joblib.load(artifacts_dir / "feature_columns.joblib")
        return scaler, feature_columns
    except Exception:
        return None, None


# Load model directly (fallback if API not running)
@st.cache_resource
def load_model():
    import mlflow
    import yaml

    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])

    # Try model registry first
    try:
        model = mlflow.sklearn.load_model("models:/student-performance-champion/Production")
        return model, "student-performance-champion", "Production"
    except Exception:
        pass

    # Fallback: load from best run
    try:
        experiment = mlflow.get_experiment_by_name(config["mlflow"]["experiment_name"])
        if experiment:
            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=["metrics.f1_score DESC"],
                max_results=1,
            )
            if not runs.empty:
                run_id = runs.iloc[0]["run_id"]
                model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
                name = runs.iloc[0].get("tags.mlflow.runName", "unknown")
                return model, name, run_id[:8]
    except Exception:
        pass

    return None, None, None


model, model_name, model_version = load_model()
scaler, feature_columns = load_scaler_and_columns()

if model is None:
    st.error("No model found. Run the training pipeline first.")
    st.stop()

st.info(f"Model: **{model_name}** (version: {model_version})")

# Input form
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Student Information")
    age = st.slider("Age", 15, 22, 17)
    sex = st.selectbox("Sex", ["F", "M"])
    school = st.selectbox("School", ["GP", "MS"])
    address = st.selectbox("Address", ["U", "R"], format_func=lambda x: "Urban" if x == "U" else "Rural")
    famsize = st.selectbox("Family Size", ["LE3", "GT3"], format_func=lambda x: "≤3" if x == "LE3" else ">3")
    Pstatus = st.selectbox("Parents Status", ["T", "A"], format_func=lambda x: "Together" if x == "T" else "Apart")
    Medu = st.slider("Mother Education (0-4)", 0, 4, 2)
    Fedu = st.slider("Father Education (0-4)", 0, 4, 2)
    studytime = st.slider("Study Time (1-4)", 1, 4, 2)
    failures = st.slider("Past Failures (0-4)", 0, 4, 0)
    absences = st.slider("Absences", 0, 93, 4)

    st.subheader("Grades")
    G1 = st.slider("First Period Grade (G1)", 0, 20, 12)
    G2 = st.slider("Second Period Grade (G2)", 0, 20, 12)

    # Additional features with defaults
    with st.expander("More features (optional)"):
        Mjob = st.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"])
        Fjob = st.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"])
        reason = st.selectbox("Reason for school", ["home", "reputation", "course", "other"])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])
        traveltime = st.slider("Travel Time (1-4)", 1, 4, 2)
        nursery = st.selectbox("Nursery School", ["yes", "no"])
        schoolsup = st.selectbox("Extra School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
        activities = st.selectbox("Activities", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])
        internet = st.selectbox("Internet Access", ["yes", "no"])
        romantic = st.selectbox("Romantic Relationship", ["yes", "no"])
        famrel = st.slider("Family Relationship (1-5)", 1, 5, 4)
        freetime = st.slider("Free Time (1-5)", 1, 5, 3)
        goout = st.slider("Going Out (1-5)", 1, 5, 3)
        Dalc = st.slider("Workday Alcohol (1-5)", 1, 5, 1)
        Walc = st.slider("Weekend Alcohol (1-5)", 1, 5, 1)
        health = st.slider("Health (1-5)", 1, 5, 3)

with col2:
    st.subheader("Prediction Result")

    if st.button("Predict", type="primary", use_container_width=True):
        # Build input dataframe
        input_data = {
            "school": school, "sex": sex, "age": age, "address": address,
            "famsize": famsize, "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu,
            "Mjob": Mjob if "Mjob" in dir() else "other",
            "Fjob": Fjob if "Fjob" in dir() else "other",
            "reason": reason if "reason" in dir() else "course",
            "guardian": guardian if "guardian" in dir() else "mother",
            "traveltime": traveltime if "traveltime" in dir() else 2,
            "nursery": nursery if "nursery" in dir() else "yes",
            "schoolsup": schoolsup if "schoolsup" in dir() else "no",
            "famsup": famsup if "famsup" in dir() else "yes",
            "paid": paid if "paid" in dir() else "no",
            "activities": activities if "activities" in dir() else "no",
            "higher": higher if "higher" in dir() else "yes",
            "internet": internet if "internet" in dir() else "yes",
            "romantic": romantic if "romantic" in dir() else "no",
            "famrel": famrel if "famrel" in dir() else 4,
            "freetime": freetime if "freetime" in dir() else 3,
            "goout": goout if "goout" in dir() else 3,
            "Dalc": Dalc if "Dalc" in dir() else 1,
            "Walc": Walc if "Walc" in dir() else 1,
            "health": health if "health" in dir() else 3,
            "absences": absences,
            "G1": G1, "G2": G2,
        }

        df = pd.DataFrame([input_data])

        # Apply preprocessing
        from src.data.preprocess import engineer_features, encode_categorical

        df = engineer_features(df)
        df = encode_categorical(df)

        # Align columns with training feature set
        if feature_columns:
            for col in feature_columns:
                if col not in df.columns:
                    df[col] = 0
            df = df[feature_columns]
        elif hasattr(model, "feature_names_in_"):
            expected = model.feature_names_in_
            for col in expected:
                if col not in df.columns:
                    df[col] = 0
            df = df[expected]

        # Apply scaling
        if scaler is not None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = scaler.transform(df[numeric_cols])

        prediction = model.predict(df)[0]
        probability = 0.5
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(df)[0][1])

        # Display result
        result = "PASS" if prediction == 1 else "FAIL"
        color = "#2ecc71" if prediction == 1 else "#e74c3c"

        st.markdown(f"### Prediction: <span style='color:{color}'>{result}</span>", unsafe_allow_html=True)
        st.metric("Confidence", f"{probability:.1%}")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={"text": "Pass Probability (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40], "color": "#ffcccc"},
                    {"range": [40, 60], "color": "#fff3cd"},
                    {"range": [60, 100], "color": "#ccffcc"},
                ],
                "threshold": {"line": {"color": "black", "width": 2}, "thickness": 0.75, "value": 50},
            },
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Batch prediction
    st.divider()
    st.subheader("Batch Prediction")
    uploaded = st.file_uploader("Upload CSV file", type="csv")
    if uploaded:
        batch_df = pd.read_csv(uploaded, sep=";")
        st.write(f"Uploaded {len(batch_df)} rows")

        from src.data.preprocess import engineer_features, encode_categorical

        processed = engineer_features(batch_df)
        processed = encode_categorical(processed)

        if feature_columns:
            for col in feature_columns:
                if col not in processed.columns:
                    processed[col] = 0
            processed = processed[feature_columns]
        elif hasattr(model, "feature_names_in_"):
            expected = model.feature_names_in_
            for col in expected:
                if col not in processed.columns:
                    processed[col] = 0
            processed = processed[expected]

        if scaler is not None:
            numeric_cols = processed.select_dtypes(include=[np.number]).columns
            processed[numeric_cols] = scaler.transform(processed[numeric_cols])

        predictions = model.predict(processed)
        batch_df["prediction"] = ["Pass" if p == 1 else "Fail" for p in predictions]
        if hasattr(model, "predict_proba"):
            batch_df["probability"] = model.predict_proba(processed)[:, 1]

        st.dataframe(batch_df, use_container_width=True)
        csv = batch_df.to_csv(index=False)
        st.download_button("Download Results", csv, "predictions.csv", "text/csv")
