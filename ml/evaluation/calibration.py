import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.calibration import calibration_curve

def compute_ece(y_true, y_pred, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=n_bins)
    bin_totals = np.histogram(y_pred, bins=np.linspace(0, 1, n_bins+1))[0]
    weights = bin_totals[bin_totals > 0] / len(y_pred)
    return np.sum(weights * np.abs(prob_true - prob_pred))

def compute_mce(y_true, y_pred, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=n_bins)
    return np.max(np.abs(prob_true - prob_pred))

def plot_reliability_diagram(y_true, y_pred, ax=None, title=''):
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=10)
    ax.plot(prob_pred, prob_true, marker='o', label='Model')
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title(title)
    ax.legend()
    return ax

def temperature_scale(logits, temperature):
    return torch.sigmoid(logits / temperature)

def fit_temperature(val_logits, val_labels):
    temperature = nn.Parameter(torch.ones(1))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    
    def eval():
        optimizer.zero_grad()
        loss = criterion(val_logits / temperature, val_labels)
        loss.backward()
        return loss
        
    optimizer.step(eval)
    return temperature.item()
