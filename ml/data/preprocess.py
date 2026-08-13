"""
Preprocessing pipeline for Long-COVID physiological time-series.

Pipeline (must match inference-time transform in backend/app/services/inference.py):
  1. Load raw DataFrame with columns: time, patient_id, heart_rate, hrv_rmssd,
     spo2, skin_temp, resp_rate, steps, activity_level, sleep_stage, sleep_duration,
     fatigue_lag1d, pain_lag1d, brain_fog_lag1d
  2. Resample to 5-minute grid (forward-fill sleep, symptom columns; mean-agg wearable signals)
  3. Encode sleep_stage: wake=0, light=1, deep=2, rem=3
  4. Per-patient rolling 7-day z-score normalisation (fit on train split only)
  5. Add binary missingness indicator channel
  6. Return np.ndarray of shape (N_steps, 13)
"""
import pandas as pd
import numpy as np
import pickle

SIGNAL_COLS = [
    'heart_rate', 'hrv_rmssd', 'spo2', 'skin_temp', 'resp_rate', 'steps',
    'activity_level', 'sleep_stage', 'sleep_duration', 'fatigue_lag1d',
    'pain_lag1d', 'brain_fog_lag1d'
]

SLEEP_STAGE_MAP = {
    'wake': 0,
    'light': 1,
    'deep': 2,
    'rem': 3
}

def resample_patient(df: pd.DataFrame, step_minutes: int = 5) -> pd.DataFrame:
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df['time']):
        df['time'] = pd.to_datetime(df['time'])
    df = df.set_index('time')
    
    agg_dict = {}
    for col in SIGNAL_COLS:
        if col in ['sleep_stage', 'sleep_duration', 'fatigue_lag1d', 'pain_lag1d', 'brain_fog_lag1d']:
            pass
        elif col in ['steps', 'activity_level']:
            agg_dict[col] = 'sum'
        else:
            agg_dict[col] = 'mean'
            
    resampled = df.resample(f'{step_minutes}T').agg(agg_dict)
    
    for col in ['sleep_stage', 'sleep_duration', 'fatigue_lag1d', 'pain_lag1d', 'brain_fog_lag1d']:
        if col in df.columns:
            resampled[col] = df[col].resample(f'{step_minutes}T').ffill()
            
    return resampled.reset_index()

def encode_sleep_stage(series: pd.Series) -> pd.Series:
    return series.map(SLEEP_STAGE_MAP).fillna(-1)

class PatientNormalizer:
    def __init__(self):
        self.patient_stats = {}
        self.rolling_window = 7 * 24 * 12
        
    def fit(self, df: pd.DataFrame):
        for pid in df['patient_id'].unique():
            pdf = df[df['patient_id'] == pid].sort_values('time')
            self.patient_stats[pid] = {
                col: {
                    'mean': pdf[col].mean(),
                    'std': pdf[col].std() if pdf[col].std() > 0 else 1.0
                } for col in SIGNAL_COLS if col in pdf.columns and pd.api.types.is_numeric_dtype(pdf[col])
            }
            
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_out = df.copy()
        for pid in df_out['patient_id'].unique():
            if pid not in self.patient_stats:
                continue
            idx = df_out['patient_id'] == pid
            for col in SIGNAL_COLS:
                if col in self.patient_stats[pid] and col not in ['sleep_stage', 'missingness_mask']:
                    mean = self.patient_stats[pid][col]['mean']
                    std = self.patient_stats[pid][col]['std']
                    df_out.loc[idx, col] = (df_out.loc[idx, col] - mean) / std
        return df_out

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self.patient_stats, f)
            
    def load(self, path: str):
        with open(path, 'rb') as f:
            self.patient_stats = pickle.load(f)

def build_windows(df: pd.DataFrame, window_hours: int = 24, step_minutes: int = 5) -> np.ndarray:
    steps_per_window = (window_hours * 60) // step_minutes
    windows = []
    
    if 'missingness_mask' not in df.columns:
        df['missingness_mask'] = df[SIGNAL_COLS].isna().any(axis=1).astype(float)
        
    cols_to_extract = SIGNAL_COLS + ['missingness_mask']
    data_arr = df[cols_to_extract].to_numpy()
    
    for i in range(len(data_arr) - steps_per_window + 1):
        windows.append(data_arr[i:i+steps_per_window])
        
    return np.array(windows)
