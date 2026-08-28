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


class PatientRead(PatientCreate):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    created_at: datetime


# ── Measurements ──────────────────────────────────────────────────────────────

class MeasurementCreate(BaseModel):
    time: datetime
    # Wearable physiological signals
    heart_rate: int | None = Field(None, ge=20, le=300)
    rmssd: float | None = Field(None, ge=0, description="HRV in milliseconds")
    average_spo2_value: float | None = Field(None, ge=0.5, le=1.0, description="SpO2 as ratio (0.97 = 97%)")
    how_sleep: int | None = Field(None, ge=-3, le=3, description="Sleep quality score")
    steps_count: int | None = Field(None, ge=0)
    body_temperature_avg: float | None = Field(None, ge=34.0, le=42.0, description="Body temp in Celsius")


class MeasurementBatchCreate(BaseModel):
    patient_id: uuid.UUID
    measurements: list[MeasurementCreate] = Field(..., min_length=1)


class MeasurementRead(MeasurementCreate):
    model_config = ConfigDict(from_attributes=True)
    patient_id: uuid.UUID


# ── Crash Reports ─────────────────────────────────────────────────────────────

class CrashReportCreate(BaseModel):
    patient_id: uuid.UUID
    s_covid_breath: int = Field(1, ge=1, le=6, description="Breathing difficulty (1=none, 6=extreme)")
    s_covid_fatigue: int = Field(1, ge=1, le=6, description="Fatigue severity (1=none, 6=extreme)")
    s_covid_pain: int = Field(1, ge=1, le=6, description="Pain level (1=none, 6=extreme)")
    s_covid_confusion: int = Field(1, ge=1, le=6, description="Brain fog (1=none, 6=extreme)")
    notes: str | None = None
    reported_at: datetime | None = None  # Allows simulation to insert historical logs

class CrashReportRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    patient_id: uuid.UUID
    reported_at: datetime
    s_covid_breath: int
    s_covid_fatigue: int
    s_covid_pain: int
    s_covid_confusion: int
    notes: str | None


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
