import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Note: These tests require the model to be trained first.
# Run the full pipeline before running these tests.


def test_schemas_valid():
    """Test that Pydantic schemas can be instantiated."""
    from src.serving.schemas import StudentFeatures, PredictionResponse

    features = StudentFeatures(
        age=17, sex="M", school="GP", address="U", famsize="GT3",
        Pstatus="T", Medu=3, Fedu=3, studytime=2, failures=0,
        schoolsup="no", famsup="yes", paid="no", activities="yes",
        higher="yes", internet="yes", romantic="no",
        freetime=3, goout=3, Dalc=1, Walc=1, health=3,
        absences=4, G1=12, G2=13,
    )
    assert features.age == 17
    assert features.sex == "M"

    response = PredictionResponse(
        prediction="pass", probability=0.87,
        model_name="test", model_version="1",
    )
    assert response.prediction == "pass"


def test_schemas_invalid_age():
    """Test that invalid age raises validation error."""
    from src.serving.schemas import StudentFeatures
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        StudentFeatures(
            age=5, sex="M", school="GP", address="U", famsize="GT3",
            Pstatus="T", Medu=3, Fedu=3, studytime=2, failures=0,
            schoolsup="no", famsup="yes", paid="no", activities="yes",
            higher="yes", internet="yes", romantic="no",
            freetime=3, goout=3, Dalc=1, Walc=1, health=3,
            absences=4, G1=12, G2=13,
        )
