import uuid
from datetime import date, datetime
from sqlalchemy import String, Integer, Float, Boolean, Text, DateTime, Date, SmallInteger, ForeignKey
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.db import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    patient_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("patients.id"))

    patient: Mapped["Patient"] = relationship(back_populates="user")


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    age: Mapped[int | None] = mapped_column(Integer)
    sex: Mapped[str | None] = mapped_column(String(10))
    onset_date: Mapped[date | None] = mapped_column(Date)
    severity_cluster: Mapped[str | None] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    user: Mapped["User"] = relationship(back_populates="patient")
    measurements: Mapped[list["Measurement"]] = relationship(back_populates="patient")
    symptoms: Mapped[list["Symptom"]] = relationship(back_populates="patient")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="patient")


class Measurement(Base):
    __tablename__ = "measurements"

    # TimescaleDB hypertable — composite PK (time, patient_id)
    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    patient_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("patients.id"), primary_key=True)

    # Wearable physiological signals (Welltory dataset)
    heart_rate: Mapped[int | None] = mapped_column(Integer)
    rmssd: Mapped[float | None] = mapped_column(Float)
    average_spo2_value: Mapped[float | None] = mapped_column(Float)
    how_sleep: Mapped[int | None] = mapped_column(Integer)
    steps_count: Mapped[int | None] = mapped_column(Integer)
    body_temperature_avg: Mapped[float | None] = mapped_column(Float)

    # Patient-reported COVID symptom surveys (1-6 scale)
    s_covid_breath: Mapped[int | None] = mapped_column(Integer)
    s_covid_fatigue: Mapped[int | None] = mapped_column(Integer)
    s_covid_pain: Mapped[int | None] = mapped_column(Integer)
    s_covid_confusion: Mapped[int | None] = mapped_column(Integer)

    patient: Mapped["Patient"] = relationship(back_populates="measurements")


class Symptom(Base):
    __tablename__ = "symptoms"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("patients.id"))
    reported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    pem_event: Mapped[bool] = mapped_column(Boolean, default=False)
    notes: Mapped[str | None] = mapped_column(Text)
    patient: Mapped["Patient"] = relationship(back_populates="symptoms")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("patients.id"))
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    risk_12h: Mapped[float | None] = mapped_column(Float)
    risk_24h: Mapped[float | None] = mapped_column(Float)
    risk_48h: Mapped[float | None] = mapped_column(Float)
    uncertainty: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str | None] = mapped_column(String(64))
    shap_values: Mapped[dict | None] = mapped_column(JSONB)

    patient: Mapped["Patient"] = relationship(back_populates="predictions")
