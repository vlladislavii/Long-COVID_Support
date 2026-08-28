import uuid
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db import get_db
from app.models.orm import CrashReport
from app.schemas.schemas import CrashReportCreate, CrashReportRead

router = APIRouter(prefix="/crash_reports", tags=["crash_reports"])


from datetime import datetime, timezone

from app.notifier import notifier

@router.post("/", response_model=CrashReportRead, status_code=201)
async def log_crash(payload: CrashReportCreate, db: AsyncSession = Depends(get_db)):
    """Log patient-reported symptom scores. Allows multiple logs per day."""
    
    # Use provided time (for simulation) or current server time
    report_time = payload.reported_at or datetime.now(timezone.utc)
    
    # We no longer overwrite the day's previous log, preserving all patient entries.
    data = payload.model_dump(exclude={"reported_at"})
    db_report = CrashReport(**data, reported_at=report_time)
    db.add(db_report)
    
    # Check for severe symptom anomalies
    from app.models.orm import Anomaly
    
    anomalies_created = False
    if payload.s_covid_fatigue >= 5:
        db.add(Anomaly(patient_id=payload.patient_id, detected_at=report_time, signal_name="s_covid_fatigue", severity=float(payload.s_covid_fatigue)))
        anomalies_created = True
    if payload.s_covid_pain >= 5:
        db.add(Anomaly(patient_id=payload.patient_id, detected_at=report_time, signal_name="s_covid_pain", severity=float(payload.s_covid_pain)))
        anomalies_created = True
    if payload.s_covid_breath >= 5:
        db.add(Anomaly(patient_id=payload.patient_id, detected_at=report_time, signal_name="s_covid_breath", severity=float(payload.s_covid_breath)))
        anomalies_created = True
    if payload.s_covid_confusion >= 5:
        db.add(Anomaly(patient_id=payload.patient_id, detected_at=report_time, signal_name="s_covid_confusion", severity=float(payload.s_covid_confusion)))
        anomalies_created = True
        
    await db.commit()
    await db.refresh(db_report)
    
    # Notify clients of new data and potential anomalies
    await notifier.notify(str(payload.patient_id))
    
    return db_report


@router.get("/{patient_id}", response_model=list[CrashReportRead])
async def get_crash_reports(
    patient_id: uuid.UUID,
    limit: int = Query(100, le=1000),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(CrashReport)
        .where(CrashReport.patient_id == patient_id)
        .order_by(CrashReport.reported_at.desc())
        .limit(limit)
    )
    return result.scalars().all()
