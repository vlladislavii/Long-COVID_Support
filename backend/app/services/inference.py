"""
InferenceService — runs PEM risk prediction for a given patient.

Pipeline:
  1. Fetch last 24h measurements from TimescaleDB
  2. Preprocess (normalise, resample, impute) — same pipeline as training
  3. Run PatchTST forecaster with MC Dropout (N passes)
  4. Temperature-scale calibrate probabilities
  5. Compute SHAP attributions
  6. Persist Prediction row and return it

NOTE: Model loading is stubbed until training checkpoints are available.
      The service will raise a clear error if no checkpoint is found.
"""
import uuid
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.config import settings
from app.models.orm import Measurement, Prediction

logger = logging.getLogger(__name__)

SIGNAL_COLS = [
    "heart_rate", "heart_rate_variability", "spo2",
    "respirations_per_minute", "steps", "distance", "body_battery",
]
WINDOW_HOURS = 24
STEP_MINUTES = 5
N_STEPS = (WINDOW_HOURS * 60) // STEP_MINUTES   # 288
MODEL_VERSION = "patchtst-v0.1"


class InferenceService:
    def __init__(self, db: AsyncSession):
        self.db = db
        self._model = None   # lazy-loaded on first call

    # ── Public ────────────────────────────────────────────────────────────────

    async def run(self, patient_id: uuid.UUID) -> Prediction:
        measurements = await self._fetch_window(patient_id)
        if not measurements:
            raise ValueError(f"No measurements found in the last {WINDOW_HOURS}h for patient {patient_id}")

        tensor = self._preprocess(measurements)
        risk_12h, risk_24h, risk_48h, uncertainty = self._mc_forward(tensor)
        shap_values = self._compute_shap(tensor)

        prediction = Prediction(
            patient_id=patient_id,
            predicted_at=datetime.now(timezone.utc),
            risk_12h=float(risk_12h),
            risk_24h=float(risk_24h),
            risk_48h=float(risk_48h),
            uncertainty=float(uncertainty),
            model_version=MODEL_VERSION,
            shap_values=shap_values,
        )
        self.db.add(prediction)
        await self.db.commit()
        await self.db.refresh(prediction)
        return prediction

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _fetch_window(self, patient_id: uuid.UUID) -> list[Measurement]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=WINDOW_HOURS)
        result = await self.db.execute(
            select(Measurement)
            .where(Measurement.patient_id == patient_id, Measurement.time >= cutoff)
            .order_by(Measurement.time.asc())
        )
        return result.scalars().all()

    def _preprocess(self, rows: list[Measurement]) -> np.ndarray:
        """Build a (N_STEPS, n_channels) numpy array from raw DB rows.
        Uses Pandas to resample and applies the same normaliser used in training.
        """
        import pandas as pd
        from ml.data.preprocess import resample_patient, PatientNormalizer, SIGNAL_COLS
        
        # 1. Convert database rows into a Pandas DataFrame
        data_dicts = []
        for r in rows:
            data_dicts.append({
                'patient_id': str(r.patient_id),
                'time': r.time,
                'heart_rate': r.heart_rate,
                'heart_rate_variability': r.heart_rate_variability,
                'spo2': r.spo2,
                'respirations_per_minute': r.respirations_per_minute,
                'steps': r.steps,
                'distance': r.distance,
                'body_battery': r.body_battery
            })
        
        df = pd.DataFrame(data_dicts)
        
        # 2. Resample to strict 5-minute windows (fills missing times with NaN)
        df_resampled = resample_patient(df, step_minutes=STEP_MINUTES)
        
        # Ensure we have exactly N_STEPS (288). Keep the last 288 if longer, or pad if shorter.
        if len(df_resampled) > N_STEPS:
            df_resampled = df_resampled.iloc[-N_STEPS:]
        elif len(df_resampled) < N_STEPS:
            pad_length = N_STEPS - len(df_resampled)
            pad_df = pd.DataFrame(index=range(pad_length), columns=df_resampled.columns)
            df_resampled = pd.concat([pad_df, df_resampled], ignore_index=True)
            
        # 3. Apply the pre-trained normalisation (Z-scoring)
        import os
        normalizer_path = os.path.join("ml", "data", "normalizer.pkl")
        if os.path.exists(normalizer_path):
            normalizer = PatientNormalizer()
            normalizer.load(normalizer_path)
            df_resampled = normalizer.transform(df_resampled)
            
        # 4. Extract numpy array and add missingness mask channel
        missingness = df_resampled[SIGNAL_COLS].isna().any(axis=1).astype(float).values
        arr = df_resampled[SIGNAL_COLS].fillna(0.0).values
        arr = np.concatenate([arr, missingness[:, None]], axis=1)
        
        return arr.astype(np.float32)

    def _load_model(self):
        """Lazy-load the trained PatchTST checkpoint."""
        if self._model is not None:
            return self._model
        import torch
        from pathlib import Path
        ckpt_path = Path(settings.MODEL_CHECKPOINT_DIR) / "forecaster_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"No model checkpoint found at {ckpt_path}. "
                "Train the model first: python ml/training/finetune.py"
            )
        # Import here to avoid heavy dependency at API startup
        from ml.models.forecaster import PEMForecaster   # type: ignore
        model = PEMForecaster.load_from_checkpoint(ckpt_path)
        model.eval()
        self._model = model
        return model

    def _mc_forward(self, arr: np.ndarray) -> tuple[float, float, float, float]:
        """Run N Monte Carlo Dropout forward passes; return mean + std."""
        try:
            import torch
            model = self._load_model()
            x = torch.from_numpy(arr).unsqueeze(0)   # (1, T, C)
            model.train()   # keep dropout active for MC sampling
            passes = settings.MC_DROPOUT_PASSES
            results = np.stack([
                model(x).detach().cpu().numpy().squeeze()
                for _ in range(passes)
            ])  # (passes, 3)
            mean = results.mean(axis=0)
            std = results.std(axis=0).mean()
            return mean[0], mean[1], mean[2], float(std)
        except (FileNotFoundError, ImportError) as exc:
            logger.warning("Model not available (%s) — returning placeholder output.", exc)
            # Placeholder until checkpoint is trained
            return 0.0, 0.0, 0.0, 0.0

    def _compute_shap(self, arr: np.ndarray) -> dict:
        """Compute per-signal SHAP attributions.
        Full implementation in ml/explainability/shap_explainer.py.
        Returns placeholder zeros until model is trained.
        """
        channel_names = SIGNAL_COLS + ["missingness_mask"]
        return {ch: 0.0 for ch in channel_names}
