import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.validate import validate_student_data


def test_valid_data_passes(sample_student_data):
    """Valid student data should pass all checks."""
    # Ensure data meets expectations (resize to 300+)
    df = pd.concat([sample_student_data] * 7, ignore_index=True)  # 350 rows
    result = validate_student_data(df)
    assert result.success, f"Valid data should pass. Failed: {[r for r in result.results if not r['passed']]}"


def test_too_few_rows_fails():
    """Data with fewer than 300 rows should fail the row count check."""
    df = pd.DataFrame({
        "school": ["GP"] * 10,
        "sex": ["F"] * 10,
        "age": [17] * 10,
        "G1": [10] * 10,
        "G2": [10] * 10,
        "G3": [10] * 10,
    })
    result = validate_student_data(df)
    row_check = next(r for r in result.results if "row_count" in r["name"])
    assert not row_check["passed"], "Should fail with too few rows"


def test_invalid_age_fails(sample_student_data):
    """Age values outside 15-22 should fail validation."""
    df = pd.concat([sample_student_data] * 7, ignore_index=True)
    df.loc[0, "age"] = 5  # Invalid age
    result = validate_student_data(df)
    age_check = next(r for r in result.results if "age" in r["name"])
    assert not age_check["passed"], "Should fail with invalid age"


def test_invalid_sex_fails(sample_student_data):
    """Invalid sex values should fail validation."""
    df = pd.concat([sample_student_data] * 7, ignore_index=True)
    df.loc[0, "sex"] = "X"  # Invalid
    result = validate_student_data(df)
    sex_check = next(r for r in result.results if "sex" in r["name"])
    assert not sex_check["passed"], "Should fail with invalid sex value"


def test_null_values_fail(sample_student_data):
    """Null values in critical columns should fail validation."""
    df = pd.concat([sample_student_data] * 7, ignore_index=True)
    df.loc[0, "G3"] = None
    result = validate_student_data(df)
    null_check = next(r for r in result.results if "no_nulls_in_G3" in r["name"])
    assert not null_check["passed"], "Should fail with null G3 values"


def test_validation_result_structure(sample_student_data):
    """Validation result should have the expected structure."""
    df = pd.concat([sample_student_data] * 7, ignore_index=True)
    result = validate_student_data(df)
    result_dict = result.to_dict()
    assert "success" in result_dict
    assert "timestamp" in result_dict
    assert "checks" in result_dict
    assert len(result_dict["checks"]) > 0
