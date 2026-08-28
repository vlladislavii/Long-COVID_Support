import pickle
import numpy as np
from pathlib import Path

_normalizer_cache = None

def get_patient_baseline(patient_id: str) -> dict:
    global _normalizer_cache
    if _normalizer_cache is None:
        normalizer_path = Path(__file__).parent.parent.parent.parent / "ml" / "data" / "normalizer.pkl"
        if normalizer_path.exists():
            with open(normalizer_path, 'rb') as f:
                _normalizer_cache = pickle.load(f)
        else:
            _normalizer_cache = {}

    baseline = {}
    SIGNAL_COLS = [
        'heart_rate', 'rmssd', 'average_spo2_value', 'steps_count', 'how_sleep',
        'body_temperature_avg'
    ]
    
    for col in SIGNAL_COLS:
        db_key = col.lower()
        if patient_id in _normalizer_cache and col in _normalizer_cache[patient_id]:
            mean_val = _normalizer_cache[patient_id][col]['mean']
            if not np.isnan(mean_val):
                baseline[db_key] = mean_val
                continue
                
        # Population mean fallback
        means = [_normalizer_cache[p][col]['mean'] for p in _normalizer_cache if col in _normalizer_cache[p] and not np.isnan(_normalizer_cache[p][col]['mean'])]
        baseline[db_key] = float(np.mean(means)) if means else 0.0
            
    return baseline
