import pandas as pd
import numpy as np
from scipy import stats
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

def compute_drift_report(reference_df, current_df, numerical_threshold=0.05):
    """Compute data drift between reference and current datasets using KS test."""
    report = {
        "timestamp": datetime.now().isoformat(),
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "features": [],
        "drift_detected": False,
        "drifted_features_count": 0,
    }

    # Only compare common numeric columns
    common_cols = [c for c in reference_df.columns if c in current_df.columns]
    numeric_cols = reference_df[common_cols].select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        ref_values = reference_df[col].dropna()
        cur_values = current_df[col].dropna()

        if len(ref_values) == 0 or len(cur_values) == 0:
            continue

        # Kolmogorov-Smirnov test
        ks_stat, p_value = stats.ks_2samp(ref_values, cur_values)
        drifted = bool(p_value < numerical_threshold)

        feature_report = {
            "feature": str(col),
            "ks_statistic": round(float(ks_stat), 4),
            "p_value": round(float(p_value), 4),
            "drift_detected": drifted,
            "ref_mean": round(float(ref_values.mean()), 4),
            "cur_mean": round(float(cur_values.mean()), 4),
            "ref_std": round(float(ref_values.std()), 4),
            "cur_std": round(float(cur_values.std()), 4),
        }
        report["features"].append(feature_report)

        if drifted:
            report["drift_detected"] = True
            report["drifted_features_count"] += 1

    logger.info(f"Drift report: {report['drifted_features_count']}/{len(report['features'])} features drifted")
    return report

def simulate_drift(df, columns=None, shift=2.0, noise=0.5):
    """Simulate data drift by shifting feature distributions."""
    drifted = df.copy()
    if columns is None:
        columns = ["age", "G1", "G2", "absences"]

    for col in columns:
        if col in drifted.columns and pd.api.types.is_numeric_dtype(drifted[col]):
            drifted[col] = drifted[col] + shift + np.random.normal(0, noise, len(drifted))

    logger.info(f"Simulated drift on columns: {columns}")
    return drifted

def save_drift_report(report, path="data/monitoring_reports/drift_report.json"):
    """Save drift report to JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved drift report to {path}")
