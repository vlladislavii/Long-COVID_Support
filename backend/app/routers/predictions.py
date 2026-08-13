import uuid
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db import get_db
from app.models.orm import Prediction, Anomaly
from app.schemas.schemas import PredictionRead, AnomalyRead
from app.services.inference import InferenceService

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.get("/{patient_id}", response_model=list[PredictionRead])
async def get_predictions(
    patient_id: uuid.UUID,
    limit: int = Query(10, le=100),
    db: AsyncSession = Depends(get_db),
):
    """Return the most recent risk predictions for a patient."""
    result = await db.execute(
        select(Prediction)
        .where(Prediction.patient_id == patient_id)
        .order_by(Prediction.predicted_at.desc())
        .limit(limit)
    )
    rows = result.scalars().all()
    if not rows:
        raise HTTPException(status_code=404, detail="No predictions found for this patient")
    return rows


@router.post("/run/{patient_id}", response_model=PredictionRead, status_code=201)
async def run_inference(patient_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Trigger on-demand PEM risk inference for a patient.
    
    Loads the last 24 h of measurements, runs the PatchTST forecaster with
    Monte Carlo Dropout (N=50 passes), calibrates, and stores the result.
    """
    service = InferenceService(db)
    prediction = await service.run(patient_id)
    return prediction


@router.get("/{patient_id}/shap", response_model=dict)
async def get_shap(patient_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Return the latest SHAP feature attributions for a patient."""
    result = await db.execute(
        select(Prediction)
        .where(Prediction.patient_id == patient_id)
        .order_by(Prediction.predicted_at.desc())
        .limit(1)
    )
    pred = result.scalar_one_or_none()
    if not pred or not pred.shap_values:
        raise HTTPException(status_code=404, detail="No SHAP values found")
    return pred.shap_values


@router.get("/{patient_id}/anomalies", response_model=list[AnomalyRead], tags=["anomalies"])
async def get_anomalies(
    patient_id: uuid.UUID,
    limit: int = Query(20, le=200),
    db: AsyncSession = Depends(get_db),
):
    """Return detected physiological anomalies for a patient."""
    result = await db.execute(
        select(Anomaly)
        .where(Anomaly.patient_id == patient_id)
        .order_by(Anomaly.detected_at.desc())
        .limit(limit)
    )
    return result.scalars().all()
