import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import yaml
import logging
import time

logger = logging.getLogger(__name__)

def load_config(config_path="config/config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)

def compute_metrics(y_true, y_pred, y_proba=None):
    """Compute classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["auc_roc"] = roc_auc_score(y_true, y_proba)
    return metrics

def train_model(model, X_train, y_train, X_test, y_test, run_name, config_path="config/config.yaml"):
    """Train a single model and log to MLflow."""
    config = load_config(config_path)
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=run_name):
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time

        y_pred = model.predict(X_test)
        y_proba = None
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        metrics["training_time_seconds"] = round(train_time, 3)

        # Log parameters
        mlflow.log_params(model.get_params())

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log confusion matrix as artifact
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        ax.matshow(cm, cmap="Blues")
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, str(val), ha="center", va="center")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix - {run_name}")
        plt.tight_layout()
        cm_path = f"confusion_matrix_{run_name}.png"
        fig.savefig(cm_path)
        plt.close(fig)
        mlflow.log_artifact(cm_path)
        import os
        os.remove(cm_path)

        # Log model
        mlflow.sklearn.log_model(model, "model")

        logger.info(f"{run_name}: F1={metrics['f1_score']:.4f}, AUC={metrics.get('auc_roc', 'N/A')}")

        return model, metrics

def train_all_models(X_train, y_train, X_test, y_test, config_path="config/config.yaml"):
    """Train all three models and return results."""
    config = load_config(config_path)
    seed = config["data"]["random_seed"]

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=seed, eval_metric="logloss"),
    }

    results = {}
    for name, model in models.items():
        logger.info(f"Training {name}...")
        trained_model, metrics = train_model(model, X_train, y_train, X_test, y_test, name, config_path)
        results[name] = {"model": trained_model, "metrics": metrics}

    return results
