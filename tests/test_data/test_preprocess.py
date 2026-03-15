import sys
from pathlib import Path
import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.preprocess import engineer_features, encode_categorical, prepare_features


def test_engineer_features(sample_student_data_with_target):
    """Feature engineering should create expected columns."""
    df = engineer_features(sample_student_data_with_target)
    assert "avg_parent_edu" in df.columns
    assert "total_alcohol" in df.columns
    assert "grade_trend" in df.columns


def test_encode_categorical(sample_student_data_with_target):
    """Encoding should remove all object-type columns."""
    df = engineer_features(sample_student_data_with_target)
    encoded = encode_categorical(df)
    object_cols = encoded.select_dtypes(include=["object"]).columns
    assert len(object_cols) == 0, f"Object columns remain: {object_cols.tolist()}"


def test_prepare_features(sample_student_data_with_target):
    """Feature preparation should split X and y correctly."""
    df = engineer_features(sample_student_data_with_target)
    df = encode_categorical(df)
    X, y = prepare_features(df)
    assert "passed" not in X.columns
    assert "G3" not in X.columns
    assert len(X) == len(y)
