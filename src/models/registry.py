import mlflow
from mlflow.tracking import MlflowClient
import yaml
import logging

logger = logging.getLogger(__name__)

def load_config(config_path="config/config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)

def promote_best_model(metric="f1_score", model_name="student-performance-champion", config_path="config/config.yaml"):
    """Register the best model and transition it to Production."""
    config = load_config(config_path)
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    client = MlflowClient()

    experiment = mlflow.get_experiment_by_name(config["mlflow"]["experiment_name"])
    if experiment is None:
        logger.error("No experiment found")
        return None

    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    if runs.empty:
        logger.error("No runs found")
        return None

    metric_col = f"metrics.{metric}"
    best_run = runs.loc[runs[metric_col].idxmax()]
    best_run_id = best_run["run_id"]
    best_metric = best_run[metric_col]
    run_name = best_run.get("tags.mlflow.runName", "unknown")

    logger.info(f"Best model: {run_name} with {metric}={best_metric:.4f}")

    model_uri = f"runs:/{best_run_id}/model"

    # Register the model
    result = mlflow.register_model(model_uri, model_name)

    # Transition to Production
    client.transition_model_version_stage(
        name=model_name,
        version=result.version,
        stage="Production",
        archive_existing_versions=True,
    )

    logger.info(f"Promoted {run_name} v{result.version} to Production")
    return result
