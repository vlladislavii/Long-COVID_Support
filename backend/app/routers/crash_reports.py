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
    crash = CrashReport(**data, reported_at=report_time)
    db.add(crash)
        
    await db.commit()
    await db.refresh(crash)
    
    # Notify connected mobile clients that new data is available
    await notifier.notify(str(crash.patient_id))
    
    return crash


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
