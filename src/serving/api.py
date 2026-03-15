import pandas as pd
import numpy as np
import mlflow
import yaml
import joblib
import logging
from fastapi import FastAPI, HTTPException
from pathlib import Path
from src.serving.schemas import StudentFeatures, PredictionResponse
from src.data.preprocess import engineer_features, encode_categorical

logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)


app = FastAPI(title="Student Performance Prediction API", version="1.0.0")

# Global model and preprocessing artifacts
model_info = {"model": None, "name": "student-performance-champion", "version": "N/A"}
preprocessing = {"scaler": None, "feature_columns": None}


@app.on_event("startup")
def load_model():
    """Load the production model and preprocessing artifacts on startup."""
    config = load_config()
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])

    # Load scaler and feature columns
    artifacts_dir = Path("data/artifacts")
    try:
        preprocessing["scaler"] = joblib.load(artifacts_dir / "scaler.joblib")
        preprocessing["feature_columns"] = joblib.load(artifacts_dir / "feature_columns.joblib")
        logger.info("Loaded scaler and feature columns")
    except Exception as e:
        logger.warning(f"Could not load preprocessing artifacts: {e}")

    # Load model
    try:
        model_uri = f"models:/{model_info['name']}/Production"
        model_info["model"] = mlflow.sklearn.load_model(model_uri)
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        versions = client.get_latest_versions(model_info["name"], stages=["Production"])
        if versions:
            model_info["version"] = versions[0].version
        logger.info(f"Loaded model {model_info['name']} v{model_info['version']}")
    except Exception as e:
        logger.warning(f"Could not load model from registry: {e}. Trying latest run.")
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
                    model_info["model"] = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
                    model_info["version"] = run_id[:8]
                    logger.info(f"Loaded model from run {run_id}")
        except Exception as e2:
            logger.error(f"Could not load any model: {e2}")


@app.get("/health")
def health():
    return {
        "status": "healthy" if model_info["model"] is not None else "no model loaded",
        "model_name": model_info["name"],
        "model_version": model_info["version"],
    }


@app.get("/model-info")
def get_model_info():
    return {
        "model_name": model_info["name"],
        "model_version": model_info["version"],
        "scaler_loaded": preprocessing["scaler"] is not None,
        "features_count": len(preprocessing["feature_columns"]) if preprocessing["feature_columns"] else 0,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: StudentFeatures):
    if model_info["model"] is None:
        raise HTTPException(status_code=503, detail="No model loaded")

    # Convert input to DataFrame
    input_dict = features.model_dump()
    df = pd.DataFrame([input_dict])

    # Apply same preprocessing as training
    df = engineer_features(df)
    df = encode_categorical(df)

    # Align columns with training feature set
    feature_columns = preprocessing["feature_columns"]
    if feature_columns:
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        df = df[feature_columns]
    elif hasattr(model_info["model"], "feature_names_in_"):
        expected_cols = model_info["model"].feature_names_in_
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[expected_cols]

    # Apply scaling (critical — model was trained on scaled data)
    scaler = preprocessing["scaler"]
    if scaler is not None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = scaler.transform(df[numeric_cols])

    model = model_info["model"]
    prediction = model.predict(df)[0]
    probability = 0.5
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(df)[0][1])

    return PredictionResponse(
        prediction="pass" if prediction == 1 else "fail",
        probability=round(probability, 4),
        model_name=model_info["name"],
        model_version=str(model_info["version"]),
    )
