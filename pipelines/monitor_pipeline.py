"""Monitoring pipeline: detect data drift and generate alerts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from prefect import flow, task
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@task(name="load-reference-data", log_prints=True)
def load_reference_task():
    """Load reference (training) data for comparison."""
    from src.data.feature_store import list_versions, load_version

    versions = list_versions()
    if not versions:
        raise ValueError("No feature versions found.")
    version = versions[-1]["version"]
    train_df, _ = load_version(version)
    print(f"Loaded reference data: {len(train_df)} rows from v{version}")
    return train_df


@task(name="simulate-current-data", log_prints=True)
def simulate_current_task(reference_df):
    """Simulate current incoming data (with optional drift)."""
    from src.monitoring.drift import simulate_drift

    # Simulate drift on a subset of features
    current_df = simulate_drift(reference_df, columns=["age", "G1", "G2"], shift=2.0)
    print(f"Simulated current data with drift: {len(current_df)} rows")
    return current_df


@task(name="compute-drift", log_prints=True)
def compute_drift_task(reference_df, current_df):
    """Compute drift report between reference and current data."""
    from src.monitoring.drift import compute_drift_report, save_drift_report

    report = compute_drift_report(reference_df, current_df)
    save_drift_report(report)
    print(f"Drift detected: {report['drift_detected']} ({report['drifted_features_count']} features)")
    return report


@task(name="check-alerts", log_prints=True)
def check_alerts_task(drift_report):
    """Check drift thresholds and generate alerts."""
    from src.monitoring.alerts import check_drift_alerts

    alerts = check_drift_alerts(drift_report)
    if alerts:
        for alert in alerts:
            print(f"  {alert}")
    else:
        print("No drift alerts.")
    return alerts


@flow(name="monitor-pipeline", log_prints=True)
def monitor_pipeline():
    """Full monitoring pipeline: load reference -> simulate current -> detect drift -> alert."""
    print("Starting monitoring pipeline...")
    reference_df = load_reference_task()
    current_df = simulate_current_task(reference_df)
    drift_report = compute_drift_task(reference_df, current_df)
    alerts = check_alerts_task(drift_report)
    print(f"Monitoring pipeline complete! Alerts: {len(alerts)}")
    return drift_report, alerts


if __name__ == "__main__":
    monitor_pipeline()
