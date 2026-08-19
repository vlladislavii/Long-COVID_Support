import os
import sys
from pathlib import Path

# Ensure project root is in sys.path for direct script execution
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
from ml.models.patch_tst import PatchTSTMAE


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True

    # Robust path resolution (handles Hydra working directory shifts)
    possible_paths = [
        to_absolute_path('ml/data/windows.npy'),
        to_absolute_path('data/windows.npy'),
        str(Path(__file__).resolve().parents[1] / 'data' / 'windows.npy'),
    ]
    data_path = None
    for p in possible_paths:
        if os.path.exists(p):
            data_path = p
            break
            
    if data_path is None:
        print(f"Error: Pre-training data not found at ml/data/windows.npy.")
        print("Please run data preprocessing first: python ml/data/ingest.py")
        return
        
    print(f"Loading pre-training data from {data_path} ...")
    windows = np.load(data_path)
    
    # Preload entire dataset directly into GPU VRAM if CUDA is available (~770 MB)
    if device.type == 'cuda':
        print(f"Preloading dataset ({windows.nbytes / 1e6:.1f} MB) directly into GPU VRAM ...")
        windows_tensor = torch.from_numpy(windows).to(device)
    else:
        windows_tensor = torch.FloatTensor(windows)
        
    N_samples = len(windows_tensor)
    batch_size = cfg.pretrain.batch_size
    num_batches = (N_samples + batch_size - 1) // batch_size
    
    model = PatchTSTMAE(
        patch_size=cfg.model.patch_size,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_encoder_layers=cfg.model.n_encoder_layers,
        n_decoder_layers=cfg.model.n_decoder_layers,
        dropout=cfg.model.dropout,
        mask_ratio=cfg.data.mask_ratio
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.pretrain.lr, fused=(device.type == 'cuda'))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.pretrain.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    
    checkpoint_dir = str(ROOT / "ml" / cfg.pretrain.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)

    
    best_loss = float('inf')
    
    for epoch in range(cfg.pretrain.epochs):
        model.train()
        epoch_loss = 0.0
        
        # Fast GPU permutation and chunking (zero Python collation overhead)
        if device.type == 'cuda':
            perm = torch.randperm(N_samples, device=device)
        else:
            perm = torch.randperm(N_samples)
            
        pbar = tqdm(range(0, N_samples, batch_size), desc=f"Epoch {epoch+1}/{cfg.pretrain.epochs}", total=num_batches)
        for i in pbar:
            batch_idx = perm[i : i + batch_size]
            x = windows_tensor[batch_idx]
            if x.device != device:
                x = x.to(device)
                
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == 'cuda')):
                _, _, loss = model(x)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            
        scheduler.step()
        
        avg_loss = epoch_loss / num_batches
        print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            ckpt_file = os.path.join(checkpoint_dir, 'pretrain_best.pt')
            torch.save(model.state_dict(), ckpt_file)
            print(f"  Saved best model to {ckpt_file}")

if __name__ == '__main__':
    main()



