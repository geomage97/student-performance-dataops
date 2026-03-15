import pandas as pd
import json
import hashlib
from pathlib import Path
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


def _compute_hash(df):
    return hashlib.sha256(
        pd.util.hash_pandas_object(df).values.tobytes()
    ).hexdigest()[:16]


def save_version(train_df, test_df, version_tag, base_dir="data/processed"):
    """Save a versioned snapshot of train and test data."""
    version_dir = Path(base_dir) / f"v{version_tag}"
    version_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(version_dir / "train.parquet", index=False)
    test_df.to_parquet(version_dir / "test.parquet", index=False)

    metadata = {
        "version": version_tag,
        "created_at": datetime.now().isoformat(),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "columns": list(train_df.columns),
        "train_hash": _compute_hash(train_df),
        "test_hash": _compute_hash(test_df),
    }
    with open(version_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved version {version_tag} to {version_dir}")
    return metadata


def load_version(version_tag, base_dir="data/processed"):
    """Load a specific version of train and test data."""
    version_dir = Path(base_dir) / f"v{version_tag}"
    train_df = pd.read_parquet(version_dir / "train.parquet")
    test_df = pd.read_parquet(version_dir / "test.parquet")
    logger.info(f"Loaded version {version_tag}: train={len(train_df)}, test={len(test_df)}")
    return train_df, test_df


def load_metadata(version_tag, base_dir="data/processed"):
    """Load metadata for a specific version."""
    version_dir = Path(base_dir) / f"v{version_tag}"
    with open(version_dir / "metadata.json") as f:
        return json.load(f)


def list_versions(base_dir="data/processed"):
    """List all available versions with their metadata."""
    base = Path(base_dir)
    versions = []
    if base.exists():
        for d in sorted(base.iterdir()):
            if d.is_dir() and d.name.startswith("v"):
                meta_file = d / "metadata.json"
                if meta_file.exists():
                    with open(meta_file) as f:
                        versions.append(json.load(f))
    return versions
