from pydantic import BaseModel, Field
from typing import Optional

class StudentFeatures(BaseModel):
    age: int = Field(ge=15, le=22, description="Student age")
    sex: str = Field(pattern="^(F|M)$", description="Student sex")
    school: str = Field(pattern="^(GP|MS)$", description="Student school")
    address: str = Field(pattern="^(U|R)$", description="Urban or Rural")
    famsize: str = Field(pattern="^(LE3|GT3)$", description="Family size")
    Pstatus: str = Field(pattern="^(T|A)$", description="Parent cohabitation status")
    Medu: int = Field(ge=0, le=4, description="Mother education")
    Fedu: int = Field(ge=0, le=4, description="Father education")
    studytime: int = Field(ge=1, le=4, description="Weekly study time")
    failures: int = Field(ge=0, le=4, description="Number of past class failures")
    schoolsup: str = Field(pattern="^(yes|no)$", description="Extra educational support")
    famsup: str = Field(pattern="^(yes|no)$", description="Family educational support")
    paid: str = Field(pattern="^(yes|no)$", description="Extra paid classes")
    activities: str = Field(pattern="^(yes|no)$", description="Extra-curricular activities")
    higher: str = Field(pattern="^(yes|no)$", description="Wants higher education")
    internet: str = Field(pattern="^(yes|no)$", description="Internet access at home")
    romantic: str = Field(pattern="^(yes|no)$", description="In a romantic relationship")
    freetime: int = Field(ge=1, le=5, description="Free time after school")
    goout: int = Field(ge=1, le=5, description="Going out with friends")
    Dalc: int = Field(ge=1, le=5, description="Workday alcohol consumption")
    Walc: int = Field(ge=1, le=5, description="Weekend alcohol consumption")
    health: int = Field(ge=1, le=5, description="Health status")
    absences: int = Field(ge=0, le=93, description="Number of school absences")
    G1: int = Field(ge=0, le=20, description="First period grade")
    G2: int = Field(ge=0, le=20, description="Second period grade")

    # Fields with defaults for less common inputs
    Mjob: str = Field(default="other", description="Mother's job")
    Fjob: str = Field(default="other", description="Father's job")
    reason: str = Field(default="course", description="Reason to choose school")
    guardian: str = Field(default="mother", description="Student's guardian")
    traveltime: int = Field(default=2, ge=1, le=4, description="Travel time to school")
    nursery: str = Field(default="yes", pattern="^(yes|no)$", description="Attended nursery school")
    famrel: int = Field(default=4, ge=1, le=5, description="Family relationship quality")

class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    model_name: str
    model_version: str
