import torch
import torch.nn as nn
from ml.models.forecaster import PEMForecaster

class PersonalizedAdapter:
    """
    Manages per-patient fine-tuning with Elastic Weight Consolidation (EWC)
    to prevent catastrophic forgetting of population priors.
    
    Workflow:
      1. Start from population-pretrained PatchTSTMAE backbone
      2. Freeze first n_frozen_layers Transformer layers
      3. Fine-tune remaining layers + PEMForecaster head on patient data
      4. EWC regularisation: penalise deviation from population weights
    """
    def __init__(self, backbone, n_frozen_layers: int = 4, ewc_lambda: float = 0.4):
        self.model = PEMForecaster(backbone, n_frozen_layers)
        self.n_frozen_layers = n_frozen_layers
        self.ewc_lambda = ewc_lambda
        self.fisher = {}
        self.optpar = {}
        self._freeze_layers()
        
    def _freeze_layers(self):
        for i in range(self.n_frozen_layers):
            if i < len(self.model.backbone.encoder.transformer_encoder.layers):
                for param in self.model.backbone.encoder.transformer_encoder.layers[i].parameters():
                    param.requires_grad = False
                    
    def compute_fisher(self, dataloader):
        self.model.eval()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.fisher[name] = torch.zeros_like(param.data)
                self.optpar[name] = param.data.clone()
                
        criterion = nn.BCELoss()
        for x, y in dataloader:
            self.model.zero_grad()
            out = self.model(x)
            loss = criterion(out, y)
            loss.backward()
            
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher[name] += param.grad.data ** 2 / len(dataloader)
                    
    def ewc_loss(self, model):
        loss = 0
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.fisher:
                loss += (self.fisher[name] * (param - self.optpar[name]) ** 2).sum()
        return self.ewc_lambda * loss
        
    def adapt(self, patient_dataset, n_epochs: int = 20, lr: float = 1e-4) -> PEMForecaster:
        dataloader = torch.utils.data.DataLoader(patient_dataset, batch_size=16, shuffle=True)
        self.compute_fisher(dataloader)
        
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr)
        criterion = nn.BCELoss()
        
        self.model.train()
        for epoch in range(n_epochs):
            for x, y in dataloader:
                optimizer.zero_grad()
                out = self.model(x)
                loss = criterion(out, y) + self.ewc_loss(self.model)
                loss.backward()
                optimizer.step()
                
        return self.model
