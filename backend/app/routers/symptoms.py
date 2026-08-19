import uuid
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db import get_db
from app.models.orm import Symptom
from app.schemas.schemas import SymptomCreate, SymptomRead

router = APIRouter(prefix="/symptoms", tags=["symptoms"])


from datetime import datetime, timezone

@router.post("/", response_model=SymptomRead, status_code=201)
async def log_symptom(payload: SymptomCreate, db: AsyncSession = Depends(get_db)):
    """Log a patient-reported symptom event (fatigue, pain, brain fog, PEM). Updates if already logged today."""
    
    # Get start of current day (UTC)
    now = datetime.now(timezone.utc)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    
    # Check if they already logged today
    result = await db.execute(
        select(Symptom)
        .where(Symptom.patient_id == payload.patient_id)
        .where(Symptom.reported_at >= start_of_day)
    )
    existing_symptom = result.scalars().first()
    
    if existing_symptom:
        # Update existing record
        existing_symptom.pem_event = payload.pem_event
        existing_symptom.notes = payload.notes
        existing_symptom.reported_at = now # update timestamp
        symptom = existing_symptom
    else:
        # Create new record
        symptom = Symptom(**payload.model_dump())
        db.add(symptom)
        
    await db.commit()
    await db.refresh(symptom)
    return symptom


@router.get("/{patient_id}", response_model=list[SymptomRead])
async def get_symptoms(
    patient_id: uuid.UUID,
    limit: int = Query(100, le=1000),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Symptom)
        .where(Symptom.patient_id == patient_id)
        .order_by(Symptom.reported_at.desc())
        .limit(limit)
    )
    return result.scalars().all()
