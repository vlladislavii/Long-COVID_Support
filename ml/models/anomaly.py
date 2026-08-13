import torch
import numpy as np
import pickle

class AnomalyDetector:
    """
    Reconstruction-error anomaly detector using the pre-trained PatchTST MAE.
    
    Threshold: patient-specific mu + 3*sigma computed on their first 14 days baseline.
    Anomaly score: per-channel reconstruction MSE.
    """
    def __init__(self):
        self.thresholds = {}
        
    def fit_patient_baseline(self, model, baseline_windows: torch.Tensor):
        model.eval()
        with torch.no_grad():
            reconstruction, _, _ = model(baseline_windows)
            mse = ((baseline_windows - reconstruction) ** 2).mean(dim=1)
            self.mu = mse.mean(dim=0).cpu().numpy()
            self.sigma = mse.std(dim=0).cpu().numpy()
            self.threshold = self.mu + 3 * self.sigma
            
    def score(self, model, window: torch.Tensor) -> dict[str, float]:
        model.eval()
        with torch.no_grad():
            if window.dim() == 2:
                window = window.unsqueeze(0)
            reconstruction, _, _ = model(window)
            mse = ((window - reconstruction) ** 2).mean(dim=1).squeeze(0).cpu().numpy()
            
            from ml.data.preprocess import SIGNAL_COLS
            cols = SIGNAL_COLS + ['missingness_mask']
            return {cols[i]: float(mse[i]) for i in range(len(cols))}
            
    def detect(self, model, window: torch.Tensor) -> dict[str, bool]:
        scores = self.score(model, window)
        from ml.data.preprocess import SIGNAL_COLS
        cols = SIGNAL_COLS + ['missingness_mask']
        return {cols[i]: scores[cols[i]] > self.threshold[i] for i in range(len(cols))}
        
    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({'mu': getattr(self, 'mu', None), 'sigma': getattr(self, 'sigma', None), 'threshold': getattr(self, 'threshold', None)}, f)
            
    def load(self, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.mu = data['mu']
            self.sigma = data['sigma']
            self.threshold = data['threshold']
