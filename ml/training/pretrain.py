import os
import torch
import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
from ml.models.patch_tst import PatchTSTMAE

@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data_path = 'data/windows.npy'
    if not os.path.exists(data_path):
        print(f"Error: Pre-training data not found at {data_path}.")
        print("Please run data preprocessing first to generate numpy arrays.")
        return
        
    windows = np.load(data_path)
    dataset = TensorDataset(torch.FloatTensor(windows))
    dataloader = DataLoader(dataset, batch_size=cfg.pretrain.batch_size, shuffle=True)
    
    model = PatchTSTMAE(
        patch_size=cfg.model.patch_size,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_encoder_layers=cfg.model.n_encoder_layers,
        n_decoder_layers=cfg.model.n_decoder_layers,
        dropout=cfg.model.dropout,
        mask_ratio=cfg.data.mask_ratio
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.pretrain.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.pretrain.epochs)
    
    os.makedirs(cfg.pretrain.checkpoint_dir, exist_ok=True)
    
    best_loss = float('inf')
    
    for epoch in range(cfg.pretrain.epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.pretrain.epochs}"):
            x = batch[0].to(device)
            optimizer.zero_grad()
            _, _, loss = model(x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        scheduler.step()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(cfg.pretrain.checkpoint_dir, 'pretrain_best.pt'))

if __name__ == '__main__':
    main()
