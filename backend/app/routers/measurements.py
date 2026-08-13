import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db import get_db
from app.models.orm import Measurement, Patient
from app.schemas.schemas import MeasurementBatchCreate, MeasurementRead

router = APIRouter(prefix="/measurements", tags=["measurements"])


@router.post("/", response_model=list[MeasurementRead], status_code=201)
async def ingest_measurements(payload: MeasurementBatchCreate, db: AsyncSession = Depends(get_db)):
    """Ingest a batch of time-series measurements for a patient."""
    # Verify patient exists
    result = await db.execute(select(Patient).where(Patient.id == payload.patient_id))
    if not result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Patient not found")

    rows = [
        Measurement(patient_id=payload.patient_id, **m.model_dump())
        for m in payload.measurements
    ]
    db.add_all(rows)
    await db.commit()
    return rows


@router.get("/{patient_id}", response_model=list[MeasurementRead])
async def get_measurements(
    patient_id: uuid.UUID,
    start: datetime | None = Query(None, description="ISO8601 start timestamp"),
    end: datetime | None = Query(None, description="ISO8601 end timestamp"),
    limit: int = Query(2000, le=10000),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve time-series measurements for a patient with optional date filters."""
    query = select(Measurement).where(Measurement.patient_id == patient_id)
    if start:
        query = query.where(Measurement.time >= start)
    if end:
        query = query.where(Measurement.time <= end)
    query = query.order_by(Measurement.time.desc()).limit(limit)
    result = await db.execute(query)
    return result.scalars().all()
