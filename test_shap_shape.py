import torch
import numpy as np
import shap
import sys
sys.path.insert(0, ".")
from ml.models.forecaster import PEMForecaster

model = PEMForecaster.load_from_checkpoint("ml/checkpoints/forecaster_best.pt")
background = torch.zeros((1, 288, 8))
explainer = shap.GradientExplainer(model, background)
x = torch.zeros((1, 288, 8))
shap_values = explainer.shap_values(x)
if isinstance(shap_values, list):
    print("It is a list of length:", len(shap_values))
    print("First element shape:", shap_values[0].shape)
else:
    print("It is not a list. Type:", type(shap_values))
    if hasattr(shap_values, 'shape'):
        print("Shape:", shap_values.shape)
