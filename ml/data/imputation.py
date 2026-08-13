import pandas as pd
import numpy as np

def impute_short_gaps(series: pd.Series, max_gap_minutes: int = 5, step_minutes: int = 5) -> pd.Series:
    limit = max_gap_minutes // step_minutes
    return series.interpolate(method='linear', limit=limit)

def impute_medium_gaps(series: pd.Series, max_gap_minutes: int = 60, step_minutes: int = 5) -> pd.Series:
    limit = max_gap_minutes // step_minutes
    return series.ffill(limit=limit)

def add_missingness_channel(arr: np.ndarray) -> np.ndarray:
    missing = np.isnan(arr).any(axis=1).astype(float)[:, np.newaxis]
    return np.hstack((arr, missing))

def apply_imputation(df: pd.DataFrame, step_minutes: int = 5) -> tuple[pd.DataFrame, np.ndarray]:
    df_imputed = df.copy()
    
    missingness = df_imputed.drop(columns=['time', 'patient_id'], errors='ignore').isna().any(axis=1).astype(float).to_numpy()
    
    for col in df_imputed.columns:
        if col not in ['time', 'patient_id']:
            df_imputed[col] = impute_short_gaps(df_imputed[col], max_gap_minutes=5, step_minutes=step_minutes)
            df_imputed[col] = impute_medium_gaps(df_imputed[col], max_gap_minutes=60, step_minutes=step_minutes)
            
    df_imputed['missingness_mask'] = missingness
    return df_imputed, missingness
