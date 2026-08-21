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
        windows_tensor = torch.nan_to_num(torch.from_numpy(windows).float(), 0.0).to(device)
    else:
        windows_tensor = torch.nan_to_num(torch.FloatTensor(windows), 0.0)
        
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
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.pretrain.lr, weight_decay=1e-4, fused=(device.type == 'cuda'))
    warmup_epochs = getattr(cfg.pretrain, 'warmup_epochs', 5)
    main_epochs = max(1, cfg.pretrain.epochs - warmup_epochs)
    
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=main_epochs, eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    
    checkpoint_dir = str(ROOT / "ml" / cfg.pretrain.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_loss = float('inf')
    
    for epoch in range(cfg.pretrain.epochs):
        model.train()
        epoch_loss_accum = 0.0
        
        # Fast contiguous permutation per epoch
        if device.type == 'cuda':
            perm = torch.randperm(N_samples, device=device)
            shuffled_tensor = windows_tensor[perm]
        else:
            perm = torch.randperm(N_samples)
            shuffled_tensor = windows_tensor[perm]
            
        pbar = tqdm(range(0, N_samples, batch_size), desc=f"Epoch {epoch+1}/{cfg.pretrain.epochs}", total=num_batches)
        for batch_num, i in enumerate(pbar):
            x = shuffled_tensor[i : i + batch_size]
            if x.device != device:
                x = x.to(device)
                
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == 'cuda')):
                _, _, loss = model(x)
                
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            loss_val = loss.item()
            epoch_loss_accum += loss_val
            if (batch_num + 1) % 10 == 0 or (batch_num + 1) == num_batches:
                pbar.set_postfix(loss=f"{loss_val:.4f}")
            
        scheduler.step()
        
        avg_loss = epoch_loss_accum / num_batches
        print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss and not np.isnan(avg_loss):
            best_loss = avg_loss
            ckpt_file = os.path.join(checkpoint_dir, 'pretrain_best.pt')
            torch.save(model.state_dict(), ckpt_file)
            print(f"  Saved best model to {ckpt_file}")

if __name__ == '__main__':
    main()



