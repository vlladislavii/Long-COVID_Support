import uuid
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db import get_db
from app.models.orm import CrashReport
from app.schemas.schemas import CrashReportCreate, CrashReportRead

router = APIRouter(prefix="/crash_reports", tags=["crash_reports"])


from datetime import datetime, timezone

@router.post("/", response_model=CrashReportRead, status_code=201)
async def log_crash(payload: CrashReportCreate, db: AsyncSession = Depends(get_db)):
    """Log a patient-reported PEM event. Updates if already logged today."""
    
    now = datetime.now(timezone.utc)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    
    result = await db.execute(
        select(CrashReport)
        .where(CrashReport.patient_id == payload.patient_id)
        .where(CrashReport.reported_at >= start_of_day)
    )
    existing_crash = result.scalars().first()
    
    if existing_crash:
        existing_crash.pem_event = payload.pem_event
        existing_crash.notes = payload.notes
        existing_crash.reported_at = now
        crash = existing_crash
    else:
        crash = CrashReport(**payload.model_dump())
        db.add(crash)
        
    await db.commit()
    await db.refresh(crash)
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
