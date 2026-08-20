import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db import get_db
from app.models.orm import Measurement

router = APIRouter(prefix="/anomalies", tags=["anomalies"])

@router.get("/{patient_id}")
async def get_anomalies(patient_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """
    Return recent physiological anomalies for a patient.
    For this simulation, if the latest HRV is abnormally low (< 25) 
    and Heart Rate is high (> 90), we flag an anomaly.
    """
    # Fetch the most recent measurement
    result = await db.execute(
        select(Measurement)
        .where(Measurement.patient_id == patient_id)
        .order_by(Measurement.time.desc())
        .limit(1)
    )
    latest = result.scalar_one_or_none()
    
    anomalies = []
    if latest:
        # Detect PEM Crash physiological signature
        if latest.heart_rate_variability is not None and latest.heart_rate_variability < 25:
            anomalies.append({
                "id": str(uuid.uuid4()),
                "patient_id": str(patient_id),
                "detected_at": latest.time.isoformat(),
                "signal_name": "heart_rate_variability",
                "severity": 0.89  # High severity
            })
        if latest.heart_rate is not None and latest.heart_rate > 90 and latest.steps == 0:
            anomalies.append({
                "id": str(uuid.uuid4()),
                "patient_id": str(patient_id),
                "detected_at": latest.time.isoformat(),
                "signal_name": "heart_rate",
                "severity": 0.75  # Elevated resting HR
            })
            
    return anomalies
