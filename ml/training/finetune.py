import os
import torch
import torch.nn as nn
import hydra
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
    
    if not os.path.exists('data/windows.npy') or not os.path.exists('data/labels.npy'):
        print("Data files not found.")
        return
        
    windows = np.load('data/windows.npy')
    labels = np.load('data/labels.npy')
    
    train_ds, val_ds, _ = create_splits(windows, labels, cfg.data.train_ratio, cfg.data.val_ratio)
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
    pretrain_path = os.path.join(cfg.pretrain.checkpoint_dir, 'pretrain_best.pt')
    if os.path.exists(pretrain_path):
        backbone.load_state_dict(torch.load(pretrain_path, map_location='cpu'))
        
    model = PEMForecaster(backbone, n_frozen_layers=cfg.finetune.n_frozen_layers).to(device)
    
    pos_weight = torch.tensor([9.0, 9.0, 9.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.finetune.lr)
    
    best_val_pr = 0.0
    patience_counter = 0
    os.makedirs(cfg.finetune.checkpoint_dir, exist_ok=True)
    
    for epoch in range(cfg.finetune.epochs):
        model.train()
        train_loss = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                val_preds.append(out.cpu().numpy())
                val_labels.append(y.cpu().numpy())
                
        val_preds = np.vstack(val_preds)
        val_labels = np.vstack(val_labels)
        
        val_pr = compute_pr_auc(val_labels[:, 1], val_preds[:, 1])
        print(f"Epoch {epoch+1}: Train Loss {train_loss/len(train_loader):.4f} | Val PR-AUC {val_pr:.4f}")
        
        if val_pr > best_val_pr:
            best_val_pr = val_pr
            patience_counter = 0
            model.save_checkpoint(os.path.join(cfg.finetune.checkpoint_dir, 'forecaster_best.pt'))
        else:
            patience_counter += 1
            if patience_counter >= cfg.finetune.early_stopping_patience:
                print("Early stopping triggered.")
                break

if __name__ == '__main__':
    main()
