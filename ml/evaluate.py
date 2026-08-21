import os
import sys
from pathlib import Path

# Ensure project root is in sys.path for direct script execution
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ROOT_PARENT = ROOT.parent
if str(ROOT_PARENT) not in sys.path:
    sys.path.insert(0, str(ROOT_PARENT))

import torch
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from torch.utils.data import DataLoader
import numpy as np

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster
from ml.data.dataset import create_splits
from ml.evaluation.metrics import evaluate_all_horizons

@hydra.main(version_base="1.3", config_path="configs", config_name="default")
def main(cfg: DictConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Resolving data_dir
    data_dir_candidates = [
        to_absolute_path('data'),
        to_absolute_path('ml/data'),
        str(ROOT / 'data'),
    ]
    data_dir = None
    for d in data_dir_candidates:
        if os.path.exists(os.path.join(d, 'windows.npy')):
            data_dir = d
            break
            
    if data_dir is None:
        print("Data files not found.")
        return
        
    print(f"Loading data from {data_dir} ...")
    windows = np.load(os.path.join(data_dir, 'windows.npy'))
    labels = np.load(os.path.join(data_dir, 'labels.npy'))
    
    _, _, test_ds = create_splits(windows, labels, cfg.data.train_ratio, cfg.data.val_ratio, device=device if device.type=='cuda' else None)
    test_loader = DataLoader(test_ds, batch_size=cfg.finetune.batch_size, shuffle=False)
    
    backbone = PatchTSTMAE(
        patch_size=cfg.model.patch_size,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_encoder_layers=cfg.model.n_encoder_layers,
        n_decoder_layers=cfg.model.n_decoder_layers,
        dropout=cfg.model.dropout,
        mask_ratio=cfg.data.mask_ratio
    )
    
    model = PEMForecaster(backbone, n_frozen_layers=cfg.finetune.n_frozen_layers).to(device)
    
    checkpoint_path = str(ROOT / "checkpoints" / "forecaster_best.pt")
    if not os.path.exists(checkpoint_path):
        checkpoint_path = to_absolute_path('checkpoints/forecaster_best.pt')
        if not os.path.exists(checkpoint_path):
            print("Checkpoint not found!")
            return
            
    print(f"Loading model from {checkpoint_path}...")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
    except Exception as e:
        print("Loading failed:", e)
        return
        
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            if x.device != device:
                x, y = x.to(device), y.to(device)
            out = model(x)
            probs = torch.sigmoid(out)
            all_preds.append(probs.cpu().numpy())
            all_labels.append(y.cpu().numpy())
            
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    res = evaluate_all_horizons(all_labels, all_preds)
    
    print("\n--- Test Results ---")
    for h, metrics in res.items():
        print(f"Horizon {h}:")
        for m, v in metrics.items():
            print(f"  {m}: {v:.4f}")
            
if __name__ == '__main__':
    main()
