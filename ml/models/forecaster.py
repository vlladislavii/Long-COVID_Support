import torch
import torch.nn as nn
from ml.models.patch_tst import PatchTSTMAE

class PEMForecaster(nn.Module):
    """
    Forecasting head on top of the frozen PatchTST backbone.
    Predicts PEM risk at 12h, 24h, 48h horizons.
    
    Architecture:
      PatchTSTEncoder (frozen layers 0-3, trainable layers 4-5)
        -> mean pool over patch dimension -> (B, D)
        -> FC(D -> 64) -> ReLU -> Dropout(p=0.3)  [MC Dropout]
        -> FC(64 -> 3) -> Sigmoid
        -> (B, 3) risk scores in [0, 1]
    """
    def __init__(self, backbone: PatchTSTMAE, n_frozen_layers: int = 4):
        super().__init__()
        self.backbone = backbone
        
        for i in range(n_frozen_layers):
            if i < len(self.backbone.encoder.transformer_encoder.layers):
                for param in self.backbone.encoder.transformer_encoder.layers[i].parameters():
                    param.requires_grad = False
                    
        d_model = self.backbone.encoder.pos_encoder.pe.shape[-1]
        
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(64, 3)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.backbone.encode(x)
        pooled = encoded.mean(dim=(1, 2))
        return self.head(pooled)

    @classmethod
    def load_from_checkpoint(cls, path: str):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        backbone = PatchTSTMAE()
        model = cls(backbone)
        # strict=False: tolerate missing LayerNorm keys from older checkpoints
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        return model
        
    def save_checkpoint(self, path: str):
        torch.save({
            'model_state_dict': self.state_dict()
        }, path)
