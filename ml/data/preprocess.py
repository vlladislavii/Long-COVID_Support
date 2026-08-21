"""
Preprocessing pipeline for Long-COVID physiological time-series.

Source dataset: util/user_health_data_per_minute.csv.gz
Columns: user_id, received_date, heart_rate, heart_rate_variability,
         spo2, steps, respirations_per_minute, distance, body_battery

Pipeline (must match inference-time transform in backend/app/services/inference.py):
  1. Load raw DataFrame; rename columns to canonical names
  2. Resample to 5-minute grid (sum for steps/distance, mean for all others)
  3. Per-patient z-score normalisation (fit on train split only)
  4. Add binary missingness indicator channel
  5. Return np.ndarray of shape (N_steps, 8)  — 7 signals + missingness

Input channels (C=8):
  0: heart_rate
  1: heart_rate_variability
  2: spo2
  3: steps
  4: respirations_per_minute
  5: distance
  6: body_battery
  7: missingness_mask  (1 = any channel was NaN before imputation)

Dropped (not in dataset):
  skin_temp, sleep_stage, sleep_duration,
  fatigue_lag1d, pain_lag1d, brain_fog_lag1d
"""
import pandas as pd
import numpy as np
import pickle

# Canonical signal column names - match CSV exactly
SIGNAL_COLS = [
    'heart_rate',
    'rmssd',
    'average_spo2_value',
    'how_sleep',
    'steps_count',
    'body_temperature_avg',
    'S_COVID_BREATH',
    'S_COVID_FATIGUE',
    'S_COVID_PAIN',
    'S_COVID_CONFUSION'
]

# Columns aggregated by sum over a 5-min window (counts/totals)
SUM_COLS = {'steps_count'}


def load_raw(path: str) -> pd.DataFrame:
    """Load the gzipped CSV and parse timestamps."""
    df = pd.read_csv(path, parse_dates=['datetime'])
    df = df.rename(columns={'datetime': 'time', 'user_code': 'patient_id'})
    return df


def resample_patient(df: pd.DataFrame, step_minutes: int = 5) -> pd.DataFrame:
    """Resample a single patient's DataFrame to a fixed-frequency grid.

    - Sum columns: steps, distance (aggregate totals per window)
    - Mean columns: heart_rate, hrv, spo2, resp_rate, body_battery
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df['time']):
        df['time'] = pd.to_datetime(df['time'])
    df = df.set_index('time').sort_index()

    agg_dict = {
        col: ('sum' if col in SUM_COLS else 'mean')
        for col in SIGNAL_COLS
        if col in df.columns
    }
    resampled = df.resample(f'{step_minutes}min').agg(agg_dict)
    return resampled.reset_index()


class PatientNormalizer:
    """Per-patient z-score normalizer.

    Fit only on the training split to prevent data leakage.
    Persists patient statistics to disk for use at inference time.
    """

    def __init__(self):
        self.patient_stats: dict = {}

    def fit(self, df: pd.DataFrame) -> None:
        """Compute per-patient mean and std for each signal channel."""
        for pid in df['patient_id'].unique():
            pdf = df[df['patient_id'] == pid].sort_values('time')
            self.patient_stats[pid] = {}
            for col in SIGNAL_COLS:
                if col in pdf.columns and pd.api.types.is_numeric_dtype(pdf[col]):
                    m = float(pdf[col].mean())
                    s = float(pdf[col].std())
                    # Guard against NaN, zero, or near-zero floating point precision std (e.g. 1e-16)
                    if np.isnan(s) or s <= 1e-4:
                        s = 1.0
                    if np.isnan(m):
                        m = 0.0
                    self.patient_stats[pid][col] = {
                        'mean': m,
                        'std': s,
                    }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply z-score normalisation using fitted statistics."""
        df_out = df.copy()
        
        # Calculate population averages as fallback for new patients (e.g. UUIDs from Mobile App)
        pop_stats = {}
        for col in SIGNAL_COLS:
            means = [self.patient_stats[p][col]['mean'] for p in self.patient_stats if col in self.patient_stats[p] and not np.isnan(self.patient_stats[p][col]['mean'])]
            stds = [self.patient_stats[p][col]['std'] for p in self.patient_stats if col in self.patient_stats[p] and not np.isnan(self.patient_stats[p][col]['std']) and self.patient_stats[p][col]['std'] > 1e-4]
            pop_mean = float(np.mean(means)) if means else 0.0
            pop_std = float(np.mean(stds)) if stds else 1.0
            if pop_std <= 1e-4 or np.isnan(pop_std):
                pop_std = 1.0
            pop_stats[col] = {'mean': pop_mean, 'std': pop_std}

        # Ensure all signal columns are float so assignment never hits dtype mismatch
        for col in SIGNAL_COLS:
            if col in df_out.columns:
                df_out[col] = df_out[col].astype(float)
                
        for pid in df_out['patient_id'].unique():
            # Choose specific patient stats or fallback to population average
            if pid not in self.patient_stats:
                stats_to_use = pop_stats
            else:
                stats_to_use = self.patient_stats[pid]
                
            idx = df_out['patient_id'] == pid
            for col in SIGNAL_COLS:
                if col in stats_to_use:
                    mean = stats_to_use[col]['mean']
                    std = stats_to_use[col]['std']
                    if std <= 1e-4 or np.isnan(std):
                        std = 1.0
                    if np.isnan(mean):
                        mean = 0.0
                    vals = (df_out.loc[idx, col] - mean) / std
                    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
                    vals = np.clip(vals, -10.0, 10.0)
                    df_out.loc[idx, col] = vals
        return df_out

    def save(self, path: str) -> None:
        with open(path, 'wb') as f:
            pickle.dump(self.patient_stats, f)

    def load(self, path: str) -> None:
        with open(path, 'rb') as f:
            self.patient_stats = pickle.load(f)


def build_windows(
    df: pd.DataFrame,
    window_hours: int = 24,
    step_minutes: int = 5,
) -> np.ndarray:
    """Extract sliding windows from a preprocessed, normalised DataFrame.

    Returns
    -------
    np.ndarray of shape (N_windows, N_steps=288, C=8)
    Last channel is the binary missingness indicator.
    """
    steps_per_window = (window_hours * 60) // step_minutes   # 288

    # Add missingness channel before extracting values
    missingness = df[SIGNAL_COLS].isna().any(axis=1).astype(float).values

    # Fill remaining NaNs with 0 (short gaps handled by imputation upstream)
    data = df[SIGNAL_COLS].fillna(0.0).values
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    data = np.concatenate([data, missingness[:, None]], axis=1)   # (T, 11)

    windows = []
    for i in range(len(data) - steps_per_window + 1):
        windows.append(data[i: i + steps_per_window])

    return np.array(windows, dtype=np.float32)
