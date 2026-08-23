import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db import get_db
from app.models.orm import Anomaly

router = APIRouter(prefix="/anomalies", tags=["anomalies"])

@router.get("/{patient_id}")
async def get_anomalies(patient_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Anomaly)
        .where(Anomaly.patient_id == patient_id)
        .order_by(Anomaly.detected_at.desc())
    )
    return result.scalars().all()
