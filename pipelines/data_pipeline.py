"""Data pipeline: ingest -> validate -> preprocess -> save to feature store."""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from prefect import flow, task
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@task(name="ingest-data", retries=1, log_prints=True)
def ingest_task():
    """Load raw data from CSV."""
    from src.data.ingest import load_raw_data, create_target

    df = load_raw_data()
    df = create_target(df)
    print(f"Ingested {len(df)} rows with {df['passed'].sum()} passing students")
    return df


@task(name="validate-data", log_prints=True)
def validate_task(df):
    """Run data quality checks."""
    from src.data.validate import validate_student_data

    result = validate_student_data(df)
    result.save("data/validated/latest_validation.json")

    passed = sum(1 for r in result.results if r["passed"])
    total = len(result.results)
    print(f"Validation: {passed}/{total} checks passed")

    if not result.success:
        failed = [r["name"] for r in result.results if not r["passed"]]
        raise ValueError(f"Data validation failed: {failed}")

    return df


@task(name="preprocess-data", log_prints=True)
def preprocess_task(df):
    """Engineer features, encode, and split."""
    from src.data.preprocess import build_preprocessing_pipeline

    X_train, X_test, y_train, y_test, scaler = build_preprocessing_pipeline(df)
    print(f"Preprocessed: train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test, y_train, y_test


@task(name="save-features", log_prints=True)
def save_features_task(X_train, X_test, y_train, y_test):
    """Save versioned features to the feature store."""
    import pandas as pd
    from src.data.feature_store import save_version, list_versions

    # Combine X and y for storage
    train_df = X_train.copy()
    train_df["passed"] = y_train.values
    test_df = X_test.copy()
    test_df["passed"] = y_test.values

    # Auto-increment version
    versions = list_versions()
    next_version = str(len(versions) + 1)

    metadata = save_version(train_df, test_df, next_version)
    print(f"Saved feature version v{next_version}: {metadata['train_rows']} train, {metadata['test_rows']} test rows")
    return next_version


@flow(name="data-pipeline", log_prints=True)
def data_pipeline():
    """Full data pipeline: ingest -> validate -> preprocess -> store."""
    print("Starting data pipeline...")
    df = ingest_task()
    df = validate_task(df)
    X_train, X_test, y_train, y_test = preprocess_task(df)
    version = save_features_task(X_train, X_test, y_train, y_test)
    print(f"Data pipeline complete! Feature version: v{version}")
    return version


if __name__ == "__main__":
    data_pipeline()
