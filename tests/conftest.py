import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_student_data():
    """Create a small sample of student data for testing."""
    np.random.seed(42)
    n = 50
    data = {
        "school": np.random.choice(["GP", "MS"], n),
        "sex": np.random.choice(["F", "M"], n),
        "age": np.random.randint(15, 22, n),
        "address": np.random.choice(["U", "R"], n),
        "famsize": np.random.choice(["LE3", "GT3"], n),
        "Pstatus": np.random.choice(["T", "A"], n),
        "Medu": np.random.randint(0, 5, n),
        "Fedu": np.random.randint(0, 5, n),
        "Mjob": np.random.choice(["teacher", "health", "services", "at_home", "other"], n),
        "Fjob": np.random.choice(["teacher", "health", "services", "at_home", "other"], n),
        "reason": np.random.choice(["home", "reputation", "course", "other"], n),
        "guardian": np.random.choice(["mother", "father", "other"], n),
        "traveltime": np.random.randint(1, 5, n),
        "studytime": np.random.randint(1, 5, n),
        "failures": np.random.randint(0, 4, n),
        "schoolsup": np.random.choice(["yes", "no"], n),
        "famsup": np.random.choice(["yes", "no"], n),
        "paid": np.random.choice(["yes", "no"], n),
        "activities": np.random.choice(["yes", "no"], n),
        "nursery": np.random.choice(["yes", "no"], n),
        "higher": np.random.choice(["yes", "no"], n),
        "internet": np.random.choice(["yes", "no"], n),
        "romantic": np.random.choice(["yes", "no"], n),
        "famrel": np.random.randint(1, 6, n),
        "freetime": np.random.randint(1, 6, n),
        "goout": np.random.randint(1, 6, n),
        "Dalc": np.random.randint(1, 6, n),
        "Walc": np.random.randint(1, 6, n),
        "health": np.random.randint(1, 6, n),
        "absences": np.random.randint(0, 30, n),
        "G1": np.random.randint(0, 21, n),
        "G2": np.random.randint(0, 21, n),
        "G3": np.random.randint(0, 21, n),
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_student_data_with_target(sample_student_data):
    """Sample data with binary target column."""
    df = sample_student_data.copy()
    df["passed"] = (df["G3"] >= 10).astype(int)
    return df
