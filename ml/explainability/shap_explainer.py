import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from ml.data.preprocess import SIGNAL_COLS

class SHAPExplainer:
    def __init__(self, model, background_data):
        self.model = model
        self.model.eval()
        self.explainer = shap.GradientExplainer(self.model, background_data)
        
    def explain(self, x: torch.Tensor) -> dict[str, float]:
        shap_values = self.explainer.shap_values(x)
        if isinstance(shap_values, list):
            shap_values = np.array([np.abs(sv) for sv in shap_values]) # shape (3, B, T, C)
            shap_values = shap_values.mean(axis=0) # shape (B, T, C)
        
        # shap_values shape from PyTorch GradientExplainer is (B, T, C, num_outputs)
        # We want to mean over B(0), T(1), and num_outputs(3) to get C(2)
        if len(shap_values.shape) == 4:
            mean_abs_shap = np.abs(shap_values).mean(axis=(0, 1, 3))
        else:
            # fallback
            mean_abs_shap = np.abs(shap_values).mean(axis=tuple(i for i in range(len(shap_values.shape)) if i != 2))
        
        cols = SIGNAL_COLS + ['missingness_mask']
        return {cols[i]: float(mean_abs_shap[i]) for i in range(len(cols))}
        
    def explain_temporal(self, x: torch.Tensor) -> np.ndarray:
        shap_values = self.explainer.shap_values(x)
        if isinstance(shap_values, list):
            shap_values = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        return np.abs(shap_values).mean(axis=0)
        
    def global_feature_importance(self, dataset) -> pd.Series:
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32)
        all_shap = []
        for x, _ in dataloader:
            all_shap.append(self.explain_temporal(x))
        all_shap = np.mean(all_shap, axis=0)
        mean_c = all_shap.mean(axis=0)
        
        cols = SIGNAL_COLS + ['missingness_mask']
        return pd.Series(mean_c, index=cols).sort_values(ascending=False)
        
    def plot_importance_bar(self, importance_series: pd.Series):
        importance_series.sort_values(ascending=True).plot(kind='barh', figsize=(8, 6))
        plt.title('Global Feature Importance (|SHAP|)')
        plt.xlabel('Mean |SHAP|')
        plt.tight_layout()
        plt.show()
