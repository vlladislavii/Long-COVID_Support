import os
import sys
from pathlib import Path

# Ensure project root is in sys.path for direct script execution
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster
from ml.data.dataset import LongCOVIDDataset, create_splits
from ml.evaluation.metrics import compute_pr_auc


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True
        
    # Robust data path resolution
    data_dir_candidates = [
        to_absolute_path('ml/data'),
        to_absolute_path('data'),
        str(Path(__file__).resolve().parents[1] / 'data'),
    ]
    data_dir = None
    for d in data_dir_candidates:
        if os.path.exists(os.path.join(d, 'windows.npy')) and os.path.exists(os.path.join(d, 'labels.npy')):
            data_dir = d
            break
            
    if data_dir is None:
        print("Error: Data files (windows.npy, labels.npy) not found in ml/data/.")
        print("Please run data preprocessing first: python ml/data/ingest.py")
        return
        
    print(f"Loading datasets from {data_dir} ...")
    windows = np.load(os.path.join(data_dir, 'windows.npy'))
    labels = np.load(os.path.join(data_dir, 'labels.npy'))
    
    # Preload splits directly into GPU VRAM if CUDA is available
    if device.type == 'cuda':
        print(f"Preloading splits into GPU VRAM ...")
    train_ds, val_ds, _ = create_splits(windows, labels, cfg.data.train_ratio, cfg.data.val_ratio, device=device if device.type == 'cuda' else None)
    train_loader = DataLoader(train_ds, batch_size=cfg.finetune.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.finetune.batch_size, shuffle=False)
    
    backbone = PatchTSTMAE(
        patch_size=cfg.model.patch_size,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_encoder_layers=cfg.model.n_encoder_layers,
        n_decoder_layers=cfg.model.n_decoder_layers,
        dropout=cfg.model.dropout,
        mask_ratio=cfg.data.mask_ratio
    )
    
    checkpoint_dir = str(ROOT / "ml" / cfg.finetune.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    pretrain_path = os.path.join(checkpoint_dir, 'pretrain_best.pt')

    if os.path.exists(pretrain_path):
        backbone.load_state_dict(torch.load(pretrain_path, map_location='cpu'))
        print(f"Loaded pretrained backbone from {pretrain_path}")
    else:
        print(f"Notice: Pretrained checkpoint not found at {pretrain_path}. Training from scratch.")
        
    model = PEMForecaster(backbone, n_frozen_layers=cfg.finetune.n_frozen_layers).to(device)
    
    pos_weight = torch.tensor([9.0, 9.0, 9.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.finetune.lr, fused=(device.type == 'cuda'))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.finetune.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    
    best_val_pr = 0.0
    patience_counter = 0
    
    for epoch in range(cfg.finetune.epochs):
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            if x.device != device:
                x, y = x.to(device), y.to(device)
                
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == 'cuda')):
                out = model(x)
                loss = criterion(out, y)
                
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            
        scheduler.step()
        
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == 'cuda')):
                for x, y in val_loader:
                    if x.device != device:
                        x, y = x.to(device), y.to(device)
                    out = model(x)
                    probs = torch.sigmoid(out)
                    val_preds.append(probs.float().cpu().numpy())
                    val_labels.append(y.float().cpu().numpy())
                
        val_preds = np.vstack(val_preds)
        val_labels = np.vstack(val_labels)
        
        val_pr = compute_pr_auc(val_labels[:, 1], val_preds[:, 1])
        avg_train_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch+1}: Train Loss {avg_train_loss:.4f} | Val PR-AUC (24h) {val_pr:.4f}")
        
        if val_pr > best_val_pr and not np.isnan(val_pr):
            best_val_pr = val_pr
            patience_counter = 0
            out_ckpt = os.path.join(checkpoint_dir, 'forecaster_best.pt')
            model.save_checkpoint(out_ckpt)
            print(f"  Saved best forecaster model to {out_ckpt} (PR-AUC: {best_val_pr:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.finetune.early_stopping_patience:
                print("Early stopping triggered.")
                break

if __name__ == '__main__':
    main()


