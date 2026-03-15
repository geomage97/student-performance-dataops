import logging

logger = logging.getLogger(__name__)

def check_drift_alerts(drift_report, max_drifted_features=3):
    """Check if drift exceeds thresholds and return alerts."""
    alerts = []

    if not drift_report.get("drift_detected"):
        return alerts

    drifted_count = drift_report.get("drifted_features_count", 0)

    for feature in drift_report.get("features", []):
        if feature.get("drift_detected"):
            alerts.append(
                f"DRIFT ALERT: Feature '{feature['feature']}' has drifted "
                f"(KS={feature['ks_statistic']}, p={feature['p_value']}). "
                f"Mean shifted from {feature['ref_mean']} to {feature['cur_mean']}"
            )

    if drifted_count >= max_drifted_features:
        alerts.insert(0, f"CRITICAL: {drifted_count} features have drifted. Consider retraining the model.")

    for alert in alerts:
        logger.warning(alert)

    return alerts
