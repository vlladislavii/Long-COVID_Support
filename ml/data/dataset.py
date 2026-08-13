import torch
from torch.utils.data import Dataset
import numpy as np

class LongCOVIDDataset(Dataset):
    """
    PyTorch Dataset for Long-COVID physiological windows.
    
    Each item: (x, y) where
      x: FloatTensor of shape (N_steps=288, n_channels=13) — normalised input window
      y: FloatTensor of shape (3,) — binary PEM labels for [12h, 24h, 48h] horizons
    """
    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        self.windows = torch.FloatTensor(windows)
        self.labels = torch.FloatTensor(labels)
        
    def __len__(self):
        return len(self.windows)
        
    def __getitem__(self, idx):
        x = torch.nan_to_num(self.windows[idx], 0.0)
        y = self.labels[idx]
        return x, y

def create_splits(windows: np.ndarray, labels: np.ndarray, train_ratio: float = 0.70, val_ratio: float = 0.15) -> tuple[LongCOVIDDataset, LongCOVIDDataset, LongCOVIDDataset]:
    n = len(windows)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_ds = LongCOVIDDataset(windows[:train_end], labels[:train_end])
    val_ds = LongCOVIDDataset(windows[train_end:val_end], labels[train_end:val_end])
    test_ds = LongCOVIDDataset(windows[val_end:], labels[val_end:])
    
    return train_ds, val_ds, test_ds
