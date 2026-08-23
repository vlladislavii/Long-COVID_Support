import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db import get_db
from app.models.orm import Patient
from app.schemas.schemas import PatientCreate, PatientRead
import pickle
import numpy as np
from pathlib import Path

router = APIRouter(prefix="/patients", tags=["patients"])

@router.get("/{patient_id}/baseline")
async def get_patient_baseline(patient_id: uuid.UUID):
    normalizer_path = Path(__file__).parent.parent.parent.parent / "ml" / "data" / "normalizer.pkl"
    if not normalizer_path.exists():
        return {}
        
    with open(normalizer_path, 'rb') as f:
        patient_stats = pickle.load(f)
        
    pid_str = str(patient_id)
    baseline = {}
    
    SIGNAL_COLS = [
        'heart_rate', 'rmssd', 'average_spo2_value', 'steps_count', 'how_sleep',
        'body_temperature_avg', 'S_COVID_BREATH', 'S_COVID_FATIGUE', 'S_COVID_PAIN', 'S_COVID_CONFUSION'
    ]
    
    for col in SIGNAL_COLS:
        db_key = col.lower()
        if pid_str in patient_stats and col in patient_stats[pid_str]:
            mean_val = patient_stats[pid_str][col]['mean']
            if not np.isnan(mean_val):
                baseline[db_key] = mean_val
                continue
                
        # Population mean fallback
        means = [patient_stats[p][col]['mean'] for p in patient_stats if col in patient_stats[p] and not np.isnan(patient_stats[p][col]['mean'])]
        baseline[db_key] = float(np.mean(means)) if means else 0.0
            
    return baseline


@router.post("/", response_model=PatientRead, status_code=status.HTTP_201_CREATED)
async def create_patient(payload: PatientCreate, db: AsyncSession = Depends(get_db)):
    patient = Patient(**payload.model_dump())
    db.add(patient)
    await db.commit()
    await db.refresh(patient)
    return patient


@router.get("/{patient_id}", response_model=PatientRead)
async def get_patient(patient_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Patient).where(Patient.id == patient_id))
    patient = result.scalar_one_or_none()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    return patient


@router.get("/", response_model=list[PatientRead])
async def list_patients(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Patient).order_by(Patient.created_at.desc()))
    return result.scalars().all()
