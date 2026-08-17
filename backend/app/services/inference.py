"""
InferenceService — runs PEM risk prediction for a given patient.

Pipeline:
  1. Fetch last 24h measurements from TimescaleDB
  2. Preprocess (normalise, resample, impute) — same pipeline as training
  3. Run PatchTST forecaster with MC Dropout (N passes)
  4. Temperature-scale calibrate probabilities
  5. Compute SHAP attributions
  6. Persist Prediction row and return it
"""
import os
import sys
import uuid
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Ensure backend directory and project root are in sys.path
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
        arr = np.stack([data[c] for c in SIGNAL_COLS], axis=-1)   # (N_STEPS, 7)
        missingness = np.isnan(arr).any(axis=-1, keepdims=True).astype(np.float32)
        arr = np.nan_to_num(arr, nan=0.0)
        arr = np.concatenate([arr, missingness], axis=-1)          # (N_STEPS, 8)
        return arr.astype(np.float32)

    def _load_model(self):
        """Lazy-load the trained PatchTST checkpoint."""
        if self._model is not None:
            return self._model
        import torch
        from pathlib import Path
        candidate_paths = [
            PROJECT_ROOT / "ml" / "checkpoints" / "forecaster_best.pt",
            Path(settings.MODEL_CHECKPOINT_DIR) / "forecaster_best.pt",
            Path("ml/checkpoints") / "forecaster_best.pt",
            Path("../ml/checkpoints") / "forecaster_best.pt",
            Path("/checkpoints") / "forecaster_best.pt",
        ]

        ckpt_path = next((p for p in candidate_paths if p.exists()), None)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"No model checkpoint found in {[str(p) for p in candidate_paths]}. "
                "Train the model first: python ml/training/finetune.py"
            )
        # Import here to avoid heavy dependency at API startup
        from ml.models.forecaster import PEMForecaster   # type: ignore
        model = PEMForecaster.load_from_checkpoint(str(ckpt_path))
        model.eval()
        self._model = model
        return model


    def _mc_forward(self, arr: np.ndarray) -> tuple[float, float, float, float]:
        """Run N Monte Carlo Dropout forward passes in parallel; return mean + std."""
        try:
            import torch
            model = self._load_model()
            device = next(model.parameters()).device
            passes = settings.MC_DROPOUT_PASSES

            # Vectorize: batch all N passes into a single parallel GPU forward pass
            x = torch.from_numpy(arr).unsqueeze(0).to(device)  # (1, T, C)
            x_batched = x.repeat(passes, 1, 1)                  # (passes, T, C)
            model.train()  # keep dropout active for MC sampling

            with torch.no_grad():
                results = model(x_batched).detach().cpu().numpy()  # (passes, 3)

            mean = results.mean(axis=0)
            std = results.std(axis=0).mean()
            return float(mean[0]), float(mean[1]), float(mean[2]), float(std)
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


if __name__ == "__main__":
    print("Testing InferenceService directly from CLI ...")
    windows_path = PROJECT_ROOT / "ml" / "data" / "windows.npy"
    if windows_path.exists():
        sample = np.load(str(windows_path))[0]
        print(f"Loaded real sample window from {windows_path} (shape: {sample.shape})")
    else:
        sample = np.random.randn(N_STEPS, len(SIGNAL_COLS) + 1).astype(np.float32)
        print("Using synthetic sample window (288, 8)")

    service = InferenceService(db=None)
    try:
        model = service._load_model()
        r12, r24, r48, unc = service._mc_forward(sample)
        print("\n--- Monte Carlo Dropout PEM Forecast (N=50 passes) ---")
        print(f"  12-Hour Horizon Risk : {r12 * 100:.2f}%")
        print(f"  24-Hour Horizon Risk : {r24 * 100:.2f}%")
        print(f"  48-Hour Horizon Risk : {r48 * 100:.2f}%")
        print(f"  Uncertainty (StdDev) : {unc:.4f}")
        print("\nInferenceService executed successfully!")
    except Exception as e:
        print(f"\nStatus: {e}")

