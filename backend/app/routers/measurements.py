import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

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
    
    # Check for anomalies on the most recent row in the batch
    if rows:
        latest = sorted(rows, key=lambda x: x.time)[-1]
        from app.models.orm import Anomaly
        from app.services.baselines import get_patient_baseline
        from app.notifier import notifier
        
        baseline = get_patient_baseline(str(payload.patient_id))
        anomalies_created = False
        
        # Personalized HRV drop: if RMSSD is less than 60% of baseline (severe drop)
        base_rmssd = baseline.get("rmssd", 50)
        if latest.rmssd is not None and latest.rmssd < (base_rmssd * 0.60):
            db.add(Anomaly(
                patient_id=payload.patient_id,
                detected_at=latest.time,
                signal_name="rmssd",
                severity=latest.rmssd
            ))
            anomalies_created = True
            
        # Personalized HR spike: if resting HR is 30% higher than baseline
        base_hr = baseline.get("heart_rate", 65)
        if latest.heart_rate is not None and latest.heart_rate > (base_hr * 1.30) and (latest.steps_count or 0) == 0:
            db.add(Anomaly(
                patient_id=payload.patient_id,
                detected_at=latest.time,
                signal_name="heart_rate",
                severity=float(latest.heart_rate)
            ))
            anomalies_created = True
            
        if anomalies_created:
            await db.commit()
            await notifier.notify(str(payload.patient_id))
            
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


@router.delete("/{patient_id}", status_code=200)
async def delete_measurements(patient_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Delete all measurements and crash reports for a patient (used by simulation scripts)."""
    from app.models.orm import Anomaly, CrashReport
    await db.execute(
        delete(Anomaly).where(Anomaly.patient_id == patient_id)
    )
    await db.execute(
        delete(CrashReport).where(CrashReport.patient_id == patient_id)
    )
    result = await db.execute(
        delete(Measurement).where(Measurement.patient_id == patient_id)
    )
    await db.commit()
    return {"deleted": result.rowcount, "patient_id": str(patient_id)}
