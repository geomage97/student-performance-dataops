"""Full pipeline: orchestrates data, training, and monitoring pipelines."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from prefect import flow
from pipelines.data_pipeline import data_pipeline
from pipelines.train_pipeline import train_pipeline
from pipelines.monitor_pipeline import monitor_pipeline


@flow(name="full-pipeline", log_prints=True)
def full_pipeline():
    """Run all pipelines in sequence: data -> train -> monitor."""
    print("=" * 60)
    print("FULL DATAOPS PIPELINE")
    print("=" * 60)

    # Step 1: Data pipeline
    print("\n[1/3] Running data pipeline...")
    version = data_pipeline()

    # Step 2: Training pipeline
    print("\n[2/3] Running training pipeline...")
    results = train_pipeline(feature_version=version)

    # Step 3: Monitoring pipeline
    print("\n[3/3] Running monitoring pipeline...")
    drift_report, alerts = monitor_pipeline()

    print("\n" + "=" * 60)
    print("FULL PIPELINE COMPLETE!")
    print(f"  Feature version: v{version}")
    print(f"  Models trained: {len(results)}")
    print(f"  Drift detected: {drift_report['drift_detected']}")
    print(f"  Alerts: {len(alerts)}")
    print("=" * 60)


if __name__ == "__main__":
    full_pipeline()
