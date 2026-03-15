import mlflow
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import yaml
import logging

logger = logging.getLogger(__name__)

def load_config(config_path="config/config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)

def get_experiment_results(config_path="config/config.yaml"):
    """Get all runs from the MLflow experiment as a DataFrame."""
    config = load_config(config_path)
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    experiment = mlflow.get_experiment_by_name(config["mlflow"]["experiment_name"])
    if experiment is None:
        return pd.DataFrame()

    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    return runs

def generate_comparison_table(config_path="config/config.yaml"):
    """Generate a comparison table of all model runs."""
    runs = get_experiment_results(config_path)
    if runs.empty:
        return pd.DataFrame()

    metric_cols = [c for c in runs.columns if c.startswith("metrics.")]
    display_cols = ["run_id", "tags.mlflow.runName"] + metric_cols
    available = [c for c in display_cols if c in runs.columns]

    comparison = runs[available].copy()
    comparison.columns = [c.replace("metrics.", "").replace("tags.mlflow.", "") for c in comparison.columns]
    return comparison.sort_values("f1_score", ascending=False) if "f1_score" in comparison.columns else comparison

def find_best_run(metric="f1_score", config_path="config/config.yaml"):
    """Find the best run by a given metric."""
    runs = get_experiment_results(config_path)
    if runs.empty:
        return None
    metric_col = f"metrics.{metric}"
    if metric_col not in runs.columns:
        return None
    best_idx = runs[metric_col].idxmax()
    return runs.loc[best_idx]
