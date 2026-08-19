import torch
from torch.utils.data import Dataset
import numpy as np

class LongCOVIDDataset(Dataset):
    """
    PyTorch Dataset for Long-COVID physiological windows.
    
    Each item: (x, y) where
      x: FloatTensor of shape (N_steps=288, n_channels=8) — normalised input window
      y: FloatTensor of shape (3,) — binary PEM labels for [12h, 24h, 48h] horizons
    """
    def __init__(self, windows: np.ndarray | torch.Tensor, labels: np.ndarray | torch.Tensor, device=None):
        if isinstance(windows, np.ndarray):
            windows = torch.from_numpy(windows)
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels)
        if device is not None:
            windows = windows.to(device)
            labels = labels.to(device)
        self.windows = torch.nan_to_num(windows.float(), 0.0)
        self.labels = labels.float()
        
    def __len__(self):
        return len(self.windows)
        
    def __getitem__(self, idx):
        return self.windows[idx], self.labels[idx]

def create_splits(
    windows: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    device=None,
) -> tuple[LongCOVIDDataset, LongCOVIDDataset, LongCOVIDDataset]:
    n = len(windows)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_ds = LongCOVIDDataset(windows[:train_end], labels[:train_end], device=device)
    val_ds = LongCOVIDDataset(windows[train_end:val_end], labels[train_end:val_end], device=device)
    test_ds = LongCOVIDDataset(windows[val_end:], labels[val_end:], device=device)
    
    return train_ds, val_ds, test_ds

