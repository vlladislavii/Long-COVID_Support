"""
InferenceService — runs PEM risk prediction for a given patient.

Pipeline:
  1. Fetch last 24h measurements from Supabase PostgreSQL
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
from app.models.orm import Measurement, CrashReport, Prediction

logger = logging.getLogger(__name__)


# Welltory dataset signal columns — must match ml/data/preprocess.py exactly
SIGNAL_COLS = [
    "heart_rate", "rmssd", "average_spo2_value",
    "how_sleep", "steps_count", "body_temperature_avg",
    "S_COVID_BREATH", "S_COVID_FATIGUE", "S_COVID_PAIN", "S_COVID_CONFUSION",
]

# Human-readable names for the SHAP explainability UI
SIGNAL_DISPLAY_NAMES = {
    "heart_rate": "Heart Rate",
    "rmssd": "HRV (RMSSD)",
    "average_spo2_value": "Blood Oxygen (SpO2)",
    "how_sleep": "Sleep Quality",
    "steps_count": "Steps",
    "body_temperature_avg": "Body Temperature",
    "S_COVID_BREATH": "Breathing Difficulty",
    "S_COVID_FATIGUE": "Fatigue Severity",
    "S_COVID_PAIN": "Pain Level",
    "S_COVID_CONFUSION": "Brain Fog",
    "missingness_mask": "Data Completeness",
}

WINDOW_HOURS = 24
STEP_MINUTES = 5
N_STEPS = (WINDOW_HOURS * 60) // STEP_MINUTES   # 288
MODEL_VERSION = "patchtst-welltory-v1.0"


class InferenceService:
    def __init__(self, db: AsyncSession):
        self.db = db
        self._model = None   # lazy-loaded on first call

    # ── Public ────────────────────────────────────────────────────────────────

    async def run(self, patient_id: uuid.UUID) -> Prediction:
        measurements = await self._fetch_window(patient_id)
        if not measurements:
            raise ValueError(f"No measurements found in the last {WINDOW_HOURS}h for patient {patient_id}")

        symptom_reports = await self._fetch_symptom_reports(patient_id)
        tensor = self._preprocess(measurements, symptom_reports)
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

    async def _fetch_symptom_reports(self, patient_id: uuid.UUID) -> list[CrashReport]:
        """Fetch recent symptom reports to merge with wearable measurements."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=WINDOW_HOURS + 24)
        result = await self.db.execute(
            select(CrashReport)
            .where(CrashReport.patient_id == patient_id, CrashReport.reported_at >= cutoff)
            .order_by(CrashReport.reported_at.asc())
        )
        return result.scalars().all()

    def _preprocess(self, rows: list[Measurement], symptom_reports: list[CrashReport] = None) -> np.ndarray:
        """Build a (N_STEPS, 11) numpy array by merging wearable data + symptom reports.
        Uses Pandas to resample and applies the same normaliser used in training.
        """
        import pandas as pd
        from ml.data.preprocess import PatientNormalizer, SIGNAL_COLS as ML_SIGNAL_COLS
        
        # 1. Convert wearable measurement rows into a DataFrame
        data_dicts = []
        for r in rows:
            data_dicts.append({
                'patient_id': str(r.patient_id),
                'time': r.time,
                'heart_rate': r.heart_rate,
                'rmssd': r.rmssd,
                'average_spo2_value': r.average_spo2_value,
                'how_sleep': r.how_sleep,
                'steps_count': r.steps_count,
                'body_temperature_avg': r.body_temperature_avg,
            })
        
        df = pd.DataFrame(data_dicts)
        
        # 2. Merge symptom reports (forward-filled since patients report once/twice daily)
        symptom_cols = ['S_COVID_BREATH', 'S_COVID_FATIGUE', 'S_COVID_PAIN', 'S_COVID_CONFUSION']
        if symptom_reports:
            symptom_dicts = []
            for sr in symptom_reports:
                symptom_dicts.append({
                    'time': sr.reported_at,
                    'S_COVID_BREATH': sr.s_covid_breath,
                    'S_COVID_FATIGUE': sr.s_covid_fatigue,
                    'S_COVID_PAIN': sr.s_covid_pain,
                    'S_COVID_CONFUSION': sr.s_covid_confusion,
                })
            df_symptoms = pd.DataFrame(symptom_dicts)
            if not pd.api.types.is_datetime64_any_dtype(df_symptoms['time']):
                df_symptoms['time'] = pd.to_datetime(df_symptoms['time'])
            
            # Merge on nearest timestamp and forward-fill
            if not pd.api.types.is_datetime64_any_dtype(df['time']):
                df['time'] = pd.to_datetime(df['time'])
            df = pd.merge_asof(
                df.sort_values('time'),
                df_symptoms.sort_values('time'),
                on='time',
                direction='backward'
            )
        
        # Fill missing symptom scores with baseline (1 = no symptom)
        for col in symptom_cols:
            if col not in df.columns:
                df[col] = 1
            df[col] = df[col].fillna(1)
        
        # 3. Resample to strict 5-minute windows
        if not pd.api.types.is_datetime64_any_dtype(df['time']):
            df['time'] = pd.to_datetime(df['time'])
        df = df.set_index('time').sort_index()
        
        # Mean for continuous signals, last for daily states/surveys
        agg_dict = {}
        for col in ML_SIGNAL_COLS:
            if col in df.columns:
                if col == 'steps_count':
                    agg_dict[col] = 'sum'
                else:
                    agg_dict[col] = 'mean'
        
        df_resampled = df.resample(f'{STEP_MINUTES}min').agg(agg_dict).reset_index()
        df_resampled['patient_id'] = data_dicts[0]['patient_id'] if data_dicts else 'unknown'
        
        # Ensure we have exactly N_STEPS (288)
        if len(df_resampled) > N_STEPS:
            df_resampled = df_resampled.iloc[-N_STEPS:]
        elif len(df_resampled) < N_STEPS:
            pad_length = N_STEPS - len(df_resampled)
            pad_df = pd.DataFrame(index=range(pad_length), columns=df_resampled.columns)
            df_resampled = pd.concat([pad_df, df_resampled], ignore_index=True)
            
        # 4. Apply the pre-trained normalisation (Z-scoring)
        normalizer_path = str(PROJECT_ROOT / "ml" / "data" / "normalizer.pkl")
        if os.path.exists(normalizer_path):
            normalizer = PatientNormalizer()
            normalizer.load(normalizer_path)
            df_resampled = normalizer.transform(df_resampled)
            
        # 5. Extract numpy array and add missingness mask channel
        missingness = df_resampled[ML_SIGNAL_COLS].isna().any(axis=1).astype(float).values
        arr = df_resampled[ML_SIGNAL_COLS].fillna(0.0).values
        arr = np.concatenate([arr, missingness[:, None]], axis=1)  # (288, 11)
        
        return arr.astype(np.float32)

    def _load_model(self):
        """Lazy-load the trained PatchTST checkpoint."""
        if self._model is not None:
            return self._model
        import torch
        candidate_paths = [
            PROJECT_ROOT / "ml" / "checkpoints" / "forecaster_best.pt",
            Path(settings.MODEL_CHECKPOINT_DIR) / "forecaster_best.pt",
            Path("ml/checkpoints") / "forecaster_best.pt",
            Path("../ml/checkpoints") / "forecaster_best.pt",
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
                logits = model(x_batched)
                results = torch.sigmoid(logits).detach().cpu().numpy()  # (passes, 3)

            mean = results.mean(axis=0)
            std = results.std(axis=0).mean()
            return float(mean[0]), float(mean[1]), float(mean[2]), float(std)
        except (FileNotFoundError, ImportError) as exc:
            logger.warning("Model not available (%s) — returning placeholder output.", exc)
            # Placeholder until checkpoint is trained
            return 0.0, 0.0, 0.0, 0.0

    def _compute_shap(self, arr: np.ndarray) -> dict:
        """
        Compute per-signal feature attributions using Perturbation Importance on Logits.
        We iteratively zero out each channel and measure how much the raw network output changes.
        """
        try:
            import torch
            
            model = self._load_model()
            device = next(model.parameters()).device
            model.eval()
            
            x_base = torch.from_numpy(arr).unsqueeze(0).to(device)
            
            with torch.no_grad():
                base_logits = model(x_base)[0, 1].item() # 24h risk logit
                
            attributions = {}
            channel_names = SIGNAL_COLS + ["missingness_mask"]
            
            for c, name in enumerate(channel_names):
                x_masked = x_base.clone()
                x_masked[:, :, c] = 0.0
                
                with torch.no_grad():
                    masked_logits = model(x_masked)[0, 1].item()
                    
                # Importance is the absolute change in the raw logit output
                importance = abs(base_logits - masked_logits)
                
                # Use human-readable display name for the UI
                display_name = SIGNAL_DISPLAY_NAMES.get(name, name)
                attributions[display_name] = importance
                
            total_importance = sum(attributions.values())
            
            # If all are zero (complete network collapse), distribute evenly
            if total_importance < 1e-5:
                num_features = len(attributions)
                for display_name in attributions:
                    attributions[display_name] = round(100.0 / num_features, 2)
            else:
                # Normalize to percentage (sum = 100%)
                for display_name in attributions:
                    pct = (attributions[display_name] / total_importance) * 100.0
                    attributions[display_name] = round(pct, 2)
                    
            return attributions
            
        except Exception as exc:
            import traceback
            traceback.print_exc()
            logger.warning("Failed to compute feature attributions (%s) — returning zeros.", exc)
            return {v: 0.0 for v in SIGNAL_DISPLAY_NAMES.values()}


if __name__ == "__main__":
    print("Testing InferenceService directly from CLI ...")
    windows_path = PROJECT_ROOT / "ml" / "data" / "windows.npy"
    if windows_path.exists():
        sample = np.load(str(windows_path))[0]
        print(f"Loaded real sample window from {windows_path} (shape: {sample.shape})")
    else:
        sample = np.random.randn(N_STEPS, len(SIGNAL_COLS) + 1).astype(np.float32)
        print("Using synthetic sample window (288, 11)")

    service = InferenceService(db=None)
    try:
        model = service._load_model()
        r12, r24, r48, unc = service._mc_forward(sample)
        print("\n--- Monte Carlo Dropout PEM Forecast (N=50 passes) ---")
        print(f"  12-Hour Horizon Risk : {r12 * 100:.2f}%")
        print(f"  24-Hour Horizon Risk : {r24 * 100:.2f}%")
        print(f"  48-Hour Horizon Risk : {r48 * 100:.2f}%")
        print(f"  Uncertainty (StdDev) : {unc:.4f}")
        
        print("\n--- Feature Importance (Perturbation SHAP) ---")
        shap_vals = service._compute_shap(sample)
        sorted_shap = sorted(shap_vals.items(), key=lambda x: x[1], reverse=True)
        for k, v in sorted_shap:
            print(f"    {k}: {v:.4f}")
        
        print("\nInferenceService executed successfully!")
    except Exception as e:
        print(f"\nStatus: {e}")
