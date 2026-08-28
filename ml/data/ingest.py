import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Allow running from project root
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.data.preprocess import (
    SIGNAL_COLS,
    load_raw,
    PatientNormalizer,
)

# Configuration
RAW_PATH       = ROOT / "util" / "welltory_perfect_dataset.csv.gz"
OUT_DIR        = ROOT / "ml" / "data"
WINDOW_HOURS   = 24
STEP_MINUTES   = 5
N_STEPS        = (WINDOW_HOURS * 60) // STEP_MINUTES   # 288 steps per window
WINDOW_STRIDE  = 12   # 1 hour stride
HORIZONS_H     = [12, 24, 48]                          # forecast horizons
TRAIN_RATIO    = 0.70

def compute_pem_flags(df: pd.DataFrame) -> pd.Series:
    """
    Ground-Truth Labels: Flags a step as a PEM Crash if ANY self-reported
    symptom score reaches moderate severity (>= 4 on the 1-6 scale).
    Symptoms: fatigue, chest pain, shortness of breath, confusion.
    """
    return (
        (df["S_COVID_FATIGUE"] >= 4.0) |
        (df["S_COVID_PAIN"] >= 4.0) |
        (df["S_COVID_BREATH"] >= 4.0) |
        (df["S_COVID_CONFUSION"] >= 4.0)
    )

def build_labels_for_patient(
    pem_flags: np.ndarray,
    n_steps: int,
    stride: int,
    horizons_steps: list[int],
) -> np.ndarray:
    """
    Checks if a PEM event occurs within each horizon after the window ends.
    Returns np.ndarray of shape (N_windows, 3)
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
    return np.array(labels, dtype=np.float32)

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    print("Loading engineered dataset...")
    df = load_raw(str(RAW_PATH))
    patients = sorted(df["patient_id"].unique())
    print(f"  {len(patients)} patients, {len(df):,} continuous rows")

    # 2. Generate PEM flags
    print("Extracting clinical PEM labels...")
    df["pem_flag"] = compute_pem_flags(df)
    print(f"  Overall PEM prevalence: {df['pem_flag'].mean() * 100:.2f}%")

    # 3. Fit Normalizer
    print("Fitting Normalizer on train split...")
    normalizer = PatientNormalizer()
    train_parts = []
    for pid in patients:
        pdf = df[df["patient_id"] == pid].sort_values("time")
        n_train = int(len(pdf) * TRAIN_RATIO)
        train_parts.append(pdf.iloc[:n_train])
    df_train_all = pd.concat(train_parts, ignore_index=True)
    normalizer.fit(df_train_all)

    # 4. Transform all data
    print("Applying z-score normalization...")
    df = normalizer.transform(df)

    # 5. Build windows & labels
    print("Building sliding 24-hour windows and target horizons...")
    horizons_steps = [h * 60 // STEP_MINUTES for h in HORIZONS_H]

    all_windows = []
    all_labels  = []

    for pid in tqdm(patients):
        pdf = df[df["patient_id"] == pid].sort_values("time").reset_index(drop=True)

        missingness = np.zeros((len(pdf), 1), dtype=np.float32) # Already 100% imputed!
        data = pdf[SIGNAL_COLS].values
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        data = np.concatenate([data, missingness], axis=1).astype(np.float32)

        pem_flags = pdf["pem_flag"].values.astype(bool)
        T = len(data)
        max_horizon = max(horizons_steps)

        starts = list(range(0, T - N_STEPS - max_horizon + 1, WINDOW_STRIDE))
        if not starts:
            continue

        pat_windows = np.stack([data[s: s + N_STEPS] for s in starts])
        pat_labels  = build_labels_for_patient(pem_flags, N_STEPS, WINDOW_STRIDE, horizons_steps)

        all_windows.append(pat_windows)
        all_labels.append(pat_labels)

    windows = np.concatenate(all_windows, axis=0)
    labels  = np.concatenate(all_labels,  axis=0)

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    labels  = np.nan_to_num(labels, nan=0.0, posinf=0.0, neginf=0.0)

    # 6. Save outputs
    print(f"\nDataset summary:")
    print(f"  Total Windows : {len(windows):,}")
    print(f"  Window Shape  : {windows.shape[1:]} (288 steps, 11 channels)")
    print(f"  Label Shape   : {labels.shape[1:]}")
    print(f"  Values Range  : [{windows.min():.2f}, {windows.max():.2f}] (mean: {windows.mean():.4f}, std: {windows.std():.4f})")
    print(f"  Crash Likelihood (12h): {labels[:, 0].mean()*100:.1f}%")
    print(f"  Crash Likelihood (24h): {labels[:, 1].mean()*100:.1f}%")
    print(f"  Crash Likelihood (48h): {labels[:, 2].mean()*100:.1f}%")

    windows_path = OUT_DIR / "windows.npy"
    labels_path  = OUT_DIR / "labels.npy"
    norm_path    = OUT_DIR / "normalizer.pkl"

    np.save(str(windows_path), windows)
    np.save(str(labels_path),  labels)
    normalizer.save(str(norm_path))

    print(f"\nSaved perfectly to {OUT_DIR}")
    print("READY FOR TRAINING: python ml/training/finetune.py")

if __name__ == "__main__":
    main()
