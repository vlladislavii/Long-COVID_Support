"""
ml/data/ingest.py
=================
Reads the raw wearable CSV, preprocesses it, generates synthetic PEM labels,
and saves windows.npy + labels.npy ready for model training.

Usage
-----
    cd Long-COVID Support/
    python ml/data/ingest.py

Outputs (written to ml/data/)
------------------------------
    windows.npy  — float32, shape (N_windows, 288, 8)
    labels.npy   — float32, shape (N_windows, 3)  [12h, 24h, 48h PEM flags]
    normalizer.pkl — PatientNormalizer fitted on train split only

PEM Label Definition (synthetic heuristic)
-------------------------------------------
Since the dataset has no ground-truth PEM labels, we derive them from
physiological crash patterns well-documented in Long COVID literature:

A 5-minute time step is flagged as a "PEM event" when ≥ 3 of 4 signals
are simultaneously in their personal distress zone:

  1. HRV < patient 15th percentile  (autonomic dysfunction)
  2. HR  > patient 85th percentile  (elevated resting HR)
  3. body_battery < 20              (absolute exhaustion threshold)
  4. respirations_per_minute > patient 85th percentile  (laboured breathing)

A 24h INPUT window carries a PEM label for horizon H if any step in the
NEXT H hours is flagged as a PEM event.

Expected prevalence: ~8–15% of windows (consistent with clinical estimates).

References
----------
- Proal & VanElzakker (2021) Long COVID or Post-Acute Sequelae of COVID-19.
- Raj et al. (2022) Post-COVID syndrome - autonomic aspects.
- Garmin body battery documentation.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Allow running from project root
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.data.preprocess import (
    SIGNAL_COLS,
    SUM_COLS,
    load_raw,
    resample_patient,
    PatientNormalizer,
)
from ml.data.imputation import apply_imputation

# ── Config ────────────────────────────────────────────────────────────────────
RAW_PATH       = ROOT / "util" / "user_health_data_per_minute.csv.gz"
OUT_DIR        = ROOT / "ml" / "data"
WINDOW_HOURS   = 24
STEP_MINUTES   = 5
N_STEPS        = (WINDOW_HOURS * 60) // STEP_MINUTES   # 288 steps per window
WINDOW_STRIDE  = 12   # stride in steps (12 × 5 min = 1h between windows)
HORIZONS_H     = [12, 24, 48]                          # forecast horizons
TRAIN_RATIO    = 0.70

# PEM heuristic thresholds (applied per-patient using their own percentiles)
HRV_LOW_PCTILE   = 10   # HRV below this → crash signal (stricter: 10th pctile)
HR_HIGH_PCTILE   = 90   # HR above this  → crash signal (stricter: 90th pctile)
RESP_HIGH_PCTILE = 90   # resp above this → crash signal (stricter: 90th pctile)
BATTERY_ABS_LOW  = 20   # absolute body_battery threshold (0–100 scale)
MIN_SIGNALS_FLAGGED = 3  # need ≥ this many signals AND body_battery must be one of them


# ── PEM labelling ─────────────────────────────────────────────────────────────

def compute_pem_flags(df: pd.DataFrame) -> pd.Series:
    """
    Return a boolean Series (indexed like df) flagging each 5-min step
    that meets the PEM heuristic criterion.

    Applied per patient using that patient's own signal percentiles.
    """
    flags = pd.Series(False, index=df.index)

    for pid in df["patient_id"].unique():
        mask = df["patient_id"] == pid
        pdf = df.loc[mask].copy()

        hrv_thresh  = np.nanpercentile(pdf["heart_rate_variability"].dropna(), HRV_LOW_PCTILE)
        hr_thresh   = np.nanpercentile(pdf["heart_rate"].dropna(),              HR_HIGH_PCTILE)
        resp_thresh = np.nanpercentile(pdf["respirations_per_minute"].dropna(), RESP_HIGH_PCTILE)

        cond_hrv  = pdf["heart_rate_variability"] < hrv_thresh
        cond_hr   = pdf["heart_rate"]              > hr_thresh
        cond_resp = pdf["respirations_per_minute"] > resp_thresh
        cond_bat  = pdf["body_battery"]            < BATTERY_ABS_LOW

        n_flagged = cond_hrv.astype(int) + cond_hr.astype(int) + \
                    cond_resp.astype(int) + cond_bat.astype(int)

        # Require battery to be low AND at least 2 other signals in distress
        flags.loc[mask] = cond_bat & (n_flagged >= MIN_SIGNALS_FLAGGED)

    return flags


def build_labels_for_patient(
    pem_flags: np.ndarray,
    n_steps: int,
    stride: int,
    horizons_steps: list[int],
) -> np.ndarray:
    """
    For each window starting position (strided), check if any PEM event
    occurs within each horizon after the window ends.

    Returns
    -------
    np.ndarray of shape (N_windows, 3) — binary labels per horizon.
    """
    T = len(pem_flags)
    max_horizon = max(horizons_steps)
    starts = range(0, T - n_steps - max_horizon + 1, stride)
    labels = []
    for start in starts:
        end = start + n_steps            # window end index
        row = []
        for h in horizons_steps:
            future_slice = pem_flags[end: end + h]
            row.append(1.0 if future_slice.any() else 0.0)
        labels.append(row)
    return np.array(labels, dtype=np.float32)   # (N_windows, 3)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load raw data ──────────────────────────────────────────────────────
    print("Loading raw data …")
    df_raw = load_raw(str(RAW_PATH))
    patients = sorted(df_raw["patient_id"].unique())
    print(f"  {len(patients)} patients, {len(df_raw):,} rows")

    # ── 2. Resample + impute per patient ──────────────────────────────────────
    print("Resampling to 5-min grid …")
    resampled_parts = []
    for pid in tqdm(patients):
        pdf = df_raw[df_raw["patient_id"] == pid].copy()
        rdf = resample_patient(pdf, step_minutes=STEP_MINUTES)
        rdf["patient_id"] = pid
        rdf, _ = apply_imputation(rdf, step_minutes=STEP_MINUTES)
        resampled_parts.append(rdf)
    df = pd.concat(resampled_parts, ignore_index=True)
    print(f"  After resampling: {len(df):,} rows")

    # ── 3. Generate PEM flags ─────────────────────────────────────────────────
    print("Generating synthetic PEM labels …")
    df["pem_flag"] = compute_pem_flags(df)
    prevalence = df["pem_flag"].mean() * 100
    print(f"  PEM prevalence across all steps: {prevalence:.1f}%")

    # ── 4. Chronological train split → fit normalizer on train only ───────────
    print("Fitting per-patient normalizer on train split …")
    normalizer = PatientNormalizer()
    train_parts = []
    for pid in patients:
        pdf = df[df["patient_id"] == pid].sort_values("time")
        n_train = int(len(pdf) * TRAIN_RATIO)
        train_parts.append(pdf.iloc[:n_train])
    df_train_all = pd.concat(train_parts, ignore_index=True)
    normalizer.fit(df_train_all)

    # ── 5. Transform all data ─────────────────────────────────────────────────
    df = normalizer.transform(df)

    # ── 6. Build windows + labels per patient, then concatenate ───────────────
    print("Building sliding windows …")
    horizons_steps = [h * 60 // STEP_MINUTES for h in HORIZONS_H]   # h hours → steps

    all_windows = []
    all_labels  = []

    for pid in tqdm(patients):
        pdf = df[df["patient_id"] == pid].sort_values("time").reset_index(drop=True)

        # Signal array (T, 7) + missingness channel → (T, 8)
        missingness = pdf[SIGNAL_COLS].isna().any(axis=1).astype(float).values
        data = pdf[SIGNAL_COLS].fillna(0.0).values
        data = np.concatenate([data, missingness[:, None]], axis=1).astype(np.float32)

        pem_flags = pdf["pem_flag"].values.astype(bool)
        T = len(data)
        max_horizon = max(horizons_steps)

        # Extract windows with stride
        starts = list(range(0, T - N_STEPS - max_horizon + 1, WINDOW_STRIDE))
        if not starts:
            continue

        pat_windows = np.stack([data[s: s + N_STEPS] for s in starts])   # (N, 288, 8)
        pat_labels  = build_labels_for_patient(pem_flags, N_STEPS, WINDOW_STRIDE, horizons_steps)

        all_windows.append(pat_windows)
        all_labels.append(pat_labels)

    windows = np.concatenate(all_windows, axis=0)   # (N_total, 288, 8)
    labels  = np.concatenate(all_labels,  axis=0)   # (N_total, 3)

    # ── 7. Report and save ────────────────────────────────────────────────────
    print(f"\nDataset summary:")
    print(f"  Total windows : {len(windows):,}")
    print(f"  Window shape  : {windows.shape[1:]}")
    print(f"  Label shape   : {labels.shape[1:]}")
    print(f"  PEM prevalence (12h): {labels[:, 0].mean()*100:.1f}%")
    print(f"  PEM prevalence (24h): {labels[:, 1].mean()*100:.1f}%")
    print(f"  PEM prevalence (48h): {labels[:, 2].mean()*100:.1f}%")

    windows_path   = OUT_DIR / "windows.npy"
    labels_path    = OUT_DIR / "labels.npy"
    norm_path      = OUT_DIR / "normalizer.pkl"

    np.save(str(windows_path), windows)
    np.save(str(labels_path),  labels)
    normalizer.save(str(norm_path))

    print(f"\nSaved:")
    print(f"  {windows_path}  ({windows.nbytes / 1e6:.1f} MB)")
    print(f"  {labels_path}")
    print(f"  {norm_path}")
    print("\nDone! You can now run:")
    print("  python ml/training/pretrain.py")
    print("  python ml/training/finetune.py")


if __name__ == "__main__":
    main()
