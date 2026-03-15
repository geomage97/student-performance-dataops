import pandas as pd
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class ValidationResult:
    def __init__(self):
        self.results = []
        self.success = True

    def add_check(self, name, passed, details=""):
        self.results.append({"name": name, "passed": bool(passed), "details": str(details)})
        if not passed:
            self.success = False

    def to_dict(self):
        return {
            "success": self.success,
            "timestamp": datetime.now().isoformat(),
            "checks": self.results,
        }

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


def validate_student_data(df):
    """Validate the student performance dataframe."""
    result = ValidationResult()

    # Row count
    result.add_check(
        "row_count_between_300_1000",
        300 <= len(df) <= 1000,
        f"rows={len(df)}",
    )

    # Required columns
    required = ["school", "sex", "age", "G1", "G2", "G3"]
    missing = [c for c in required if c not in df.columns]
    result.add_check(
        "required_columns_exist",
        len(missing) == 0,
        f"missing={missing}",
    )

    # Age range
    if "age" in df.columns:
        age_ok = df["age"].between(15, 22).all()
        result.add_check(
            "age_between_15_22",
            age_ok,
            f"min={df['age'].min()}, max={df['age'].max()}",
        )

    # Grade ranges
    for col in ["G1", "G2", "G3"]:
        if col in df.columns:
            ok = df[col].between(0, 20).all()
            result.add_check(
                f"{col}_between_0_20",
                ok,
                f"min={df[col].min()}, max={df[col].max()}",
            )

    # Sex values
    if "sex" in df.columns:
        valid_sex = df["sex"].isin(["F", "M"]).all()
        result.add_check(
            "sex_values_F_or_M",
            valid_sex,
            f"unique={df['sex'].unique().tolist()}",
        )

    # No nulls in critical columns
    for col in required:
        if col in df.columns:
            nulls = df[col].isnull().sum()
            result.add_check(
                f"no_nulls_in_{col}",
                nulls == 0,
                f"null_count={nulls}",
            )

    logger.info(
        f"Validation {'PASSED' if result.success else 'FAILED'}: "
        f"{sum(1 for r in result.results if r['passed'])}/{len(result.results)} checks passed"
    )
    return result
