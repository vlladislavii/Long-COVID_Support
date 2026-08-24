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
from ml.evaluation.formal_metrics import run_formal_metrics

@hydra.main(version_base="1.3", config_path="configs", config_name="default")
def main(cfg: DictConfig):
    # Run full formal metrics evaluation and generate publication-quality plots
    output_dir = ROOT / "evaluation" / "plots"
    checkpoint_path = ROOT / "checkpoints" / "forecaster_best.pt"
    data_dir = ROOT / "data"

    ckpt_arg = str(checkpoint_path) if checkpoint_path.exists() else None
    data_arg = str(data_dir) if (data_dir / "windows.npy").exists() else None

    run_formal_metrics(
        data_dir=data_arg,
        checkpoint_path=ckpt_arg,
        output_dir=output_dir,
        n_bootstrap=1000,
        device_str="auto"
    )

if __name__ == '__main__':
    main()
