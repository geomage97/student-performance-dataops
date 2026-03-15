import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging
import yaml
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)


def engineer_features(df):
    """Create additional features from the raw data."""
    df = df.copy()
    # Average parent education
    df["avg_parent_edu"] = (df["Medu"] + df["Fedu"]) / 2
    # Total alcohol consumption
    df["total_alcohol"] = df["Dalc"] + df["Walc"]
    # Grade trend (improvement from G1 to G2)
    df["grade_trend"] = df["G2"] - df["G1"]
    logger.info("Engineered 3 new features: avg_parent_edu, total_alcohol, grade_trend")
    return df


def encode_categorical(df):
    """One-hot encode categorical columns."""
    df = df.copy()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
    logger.info(
        f"Encoded {len(categorical_cols)} categorical columns. New shape: {df.shape}"
    )
    return df


def prepare_features(df, target_col="passed"):
    """Split into features and target."""
    X = df.drop(columns=[target_col, "G3"], errors="ignore")
    y = df[target_col]
    return X, y


def build_preprocessing_pipeline(df, config_path="config/config.yaml"):
    """Full preprocessing: engineer features -> encode -> split."""
    config = load_config(config_path)

    df = engineer_features(df)
    df = encode_categorical(df)
    X, y = prepare_features(df, target_col="passed")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_seed"],
        stratify=y,
    )

    # Scale numerical features
    X_train = X_train.copy()
    X_test = X_test.copy()
    scaler = StandardScaler()
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    # Save scaler and column order for inference
    artifacts_dir = Path("data/artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, artifacts_dir / "scaler.joblib")
    joblib.dump(list(X_train.columns), artifacts_dir / "feature_columns.joblib")
    logger.info(f"Saved scaler and feature columns to {artifacts_dir}")

    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler
