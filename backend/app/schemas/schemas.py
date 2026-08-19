import uuid
from datetime import date, datetime
from pydantic import BaseModel, Field, ConfigDict


# ── Users ──────────────────────────────────────────────────────────────────────

class UserRegister(BaseModel):
    username: str = Field(..., min_length=3)
    password: str = Field(..., min_length=6)
    age: int | None = Field(None, ge=1, le=120)
    sex: str | None = Field(None, pattern="^(male|female|other)$")

class UserLogin(BaseModel):
    username: str
    password: str

class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    username: str
    patient_id: uuid.UUID | None

# ── Patients ──────────────────────────────────────────────────────────────────

class PatientCreate(BaseModel):
    age: int | None = Field(None, ge=1, le=120)
    sex: str | None = Field(None, pattern="^(male|female|other)$")
    onset_date: date | None = None
    severity_cluster: str | None = Field(None, pattern="^(mild|moderate|severe)$")


class PatientRead(PatientCreate):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    created_at: datetime


# ── Measurements ──────────────────────────────────────────────────────────────

class MeasurementCreate(BaseModel):
    time: datetime
    heart_rate: float | None = Field(None, ge=20, le=300)
    heart_rate_variability: float | None = Field(None, ge=0)
    spo2: float | None = Field(None, ge=50, le=100)
    respirations_per_minute: float | None = Field(None, ge=0, le=60)
    steps: int | None = Field(None, ge=0)
    distance: float | None = Field(None, ge=0)
    body_battery: float | None = Field(None, ge=0, le=100)


class MeasurementBatchCreate(BaseModel):
    patient_id: uuid.UUID
    measurements: list[MeasurementCreate] = Field(..., min_length=1)


class MeasurementRead(MeasurementCreate):
    model_config = ConfigDict(from_attributes=True)
    patient_id: uuid.UUID


# ── Symptoms ──────────────────────────────────────────────────────────────────

class SymptomCreate(BaseModel):
    patient_id: uuid.UUID
    pem_event: bool = False
    notes: str | None = None


class SymptomRead(SymptomCreate):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    reported_at: datetime


# ── Predictions ───────────────────────────────────────────────────────────────

class PredictionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())
    id: uuid.UUID
    patient_id: uuid.UUID
    predicted_at: datetime
    risk_12h: float | None
    risk_24h: float | None
    risk_48h: float | None
    uncertainty: float | None
    model_version: str | None
    shap_values: dict | None
