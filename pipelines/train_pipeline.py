"""Training pipeline: load features -> train models -> evaluate -> promote best."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from prefect import flow, task
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@task(name="load-features", log_prints=True)
def load_features_task(version=None):
    """Load features from the feature store."""
    from src.data.feature_store import load_version, list_versions

    if version is None:
        versions = list_versions()
        if not versions:
            raise ValueError("No feature versions found. Run data pipeline first.")
        version = versions[-1]["version"]

    train_df, test_df = load_version(version)

    X_train = train_df.drop(columns=["passed"])
    y_train = train_df["passed"]
    X_test = test_df.drop(columns=["passed"])
    y_test = test_df["passed"]

    print(f"Loaded feature version v{version}: train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test, y_train, y_test


@task(name="train-models", log_prints=True)
def train_models_task(X_train, X_test, y_train, y_test):
    """Train all models and log to MLflow."""
    from src.models.train import train_all_models

    results = train_all_models(X_train, y_train, X_test, y_test)

    for name, result in results.items():
        metrics = result["metrics"]
        print(f"  {name}: F1={metrics['f1_score']:.4f}, AUC={metrics.get('auc_roc', 'N/A')}")

    return results


@task(name="promote-best-model", log_prints=True)
def promote_task():
    """Promote the best model to Production in MLflow Registry."""
    from src.models.registry import promote_best_model

    result = promote_best_model()
    if result:
        print(f"Promoted model v{result.version} to Production")
    else:
        print("Warning: Could not promote model")
    return result


@flow(name="train-pipeline", log_prints=True)
def train_pipeline(feature_version=None):
    """Full training pipeline: load -> train -> promote."""
    print("Starting training pipeline...")
    X_train, X_test, y_train, y_test = load_features_task(feature_version)
    results = train_models_task(X_train, X_test, y_train, y_test)
    promote_task()
    print("Training pipeline complete!")
    return results


if __name__ == "__main__":
    train_pipeline()
