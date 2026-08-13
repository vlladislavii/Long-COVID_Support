import uuid
from datetime import date, datetime
from pydantic import BaseModel, Field, ConfigDict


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
    fatigue: int | None = Field(None, ge=0, le=10)
    pain: int | None = Field(None, ge=0, le=10)
    brain_fog: int | None = Field(None, ge=0, le=10)
    pem_event: bool = False
    notes: str | None = None


class SymptomRead(SymptomCreate):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    reported_at: datetime


# ── Predictions ───────────────────────────────────────────────────────────────

class PredictionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    patient_id: uuid.UUID
    predicted_at: datetime
    risk_12h: float | None
    risk_24h: float | None
    risk_48h: float | None
    uncertainty: float | None
    model_version: str | None
    shap_values: dict | None


# ── Anomalies ─────────────────────────────────────────────────────────────────

class AnomalyRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    patient_id: uuid.UUID
    detected_at: datetime
    signal: str | None
    anomaly_score: float | None
    threshold: float | None
    is_confirmed: bool | None
