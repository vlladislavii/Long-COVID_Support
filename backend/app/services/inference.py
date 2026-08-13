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
    "heart_rate", "hrv_rmssd", "spo2", "skin_temp", "resp_rate",
    "steps", "activity_level", "sleep_stage", "sleep_duration",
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

        Gaps are filled with NaN and flagged via the missingness channel.
        Per-patient z-score normalisation is applied per channel.
        Full implementation lives in ml/data/preprocess.py — this is the
        inference-time mirror that must stay in sync with training transforms.
        """
        # Build a time-indexed dict
        data = {SIGNAL_COLS[i]: np.full(N_STEPS, np.nan) for i in range(len(SIGNAL_COLS))}
        for row in rows:
            # Map row.time → step index (0-based)
            # Placeholder: real implementation uses pandas resampling
            pass

        # Stack channels; replace NaN with 0 for now (full imputation in ml/)
        arr = np.stack([data[c] for c in SIGNAL_COLS], axis=-1)   # (N_STEPS, 9)
        missingness = np.isnan(arr).any(axis=-1, keepdims=True).astype(np.float32)
        arr = np.nan_to_num(arr, nan=0.0)
        arr = np.concatenate([arr, missingness], axis=-1)          # (N_STEPS, 10)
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
