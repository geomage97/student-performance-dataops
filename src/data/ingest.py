import pandas as pd
import yaml
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_raw_data(path=None):
    """Load the UCI Student Performance dataset."""
    if path is None:
        config = load_config()
        path = config["data"]["raw_path"]
    df = pd.read_csv(path, sep=";")
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns from {path}")
    return df


def create_target(df, threshold=10):
    """Create binary target: 1 if G3 >= threshold (pass), 0 otherwise."""
    df = df.copy()
    df["passed"] = (df["G3"] >= threshold).astype(int)
    logger.info(
        f"Target created: {df['passed'].sum()} passed, "
        f"{(~df['passed'].astype(bool)).sum()} failed"
    )
    return df
