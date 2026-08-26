import os
import sys
from pathlib import Path
import argparse
import json
import yaml

# Ensure project root is in sys.path for direct script execution
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
import optuna
from optuna.trial import TrialState

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster


def train_and_eval_forecaster(
    trial: optuna.Trial,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    pos_weight: torch.Tensor,
    device: torch.device,
    epochs: int = 10,
    pretrain_ckpt_path: str = None,
) -> float:
    """
    Evaluates a single hyperparameter configuration for the PEMForecaster.
    """
    # 1. Sample Hyperparameters
    lr = trial.suggest_float("lr", 1e-4, 2e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [128, 256])
    n_frozen_layers = trial.suggest_int("n_frozen_layers", 0, 4)
    head_hidden_dim = trial.suggest_categorical("head_hidden_dim", [32, 64, 128])
    head_dropout = trial.suggest_float("head_dropout", 0.1, 0.5, step=0.1)

    # 2. Build Backbone & Forecaster Head
    backbone = PatchTSTMAE(
        patch_size=12,
        d_model=128,
        n_heads=8,
        n_encoder_layers=6,
        n_decoder_layers=2,
        dropout=0.0,
        mask_ratio=0.75,
    )
    if pretrain_ckpt_path and os.path.exists(pretrain_ckpt_path):
        backbone.load_state_dict(
            torch.load(pretrain_ckpt_path, map_location="cpu", weights_only=True),
            strict=False,
        )

    model = PEMForecaster(backbone, n_frozen_layers=n_frozen_layers).to(device)
    
    # Custom head configuration
    d_model = backbone.encoder.pos_encoder.pe.shape[-1]
    model.head = nn.Sequential(
        nn.Linear(d_model, head_hidden_dim),
        nn.ReLU(),
        nn.Dropout(p=head_dropout),
        nn.Linear(head_hidden_dim, 3),
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda")
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

    N_train = len(X_train)
    N_val = len(X_val)
    best_mean_pr_auc = 0.0

    # 3. Epoch Loop
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(N_train, device=device)
        shuffled_x = X_train[perm]
        shuffled_y = y_train[perm]

        for i in range(0, N_train, batch_size):
            bx = shuffled_x[i : i + batch_size]
            by = shuffled_y[i : i + batch_size]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")
            ):
                logits = model(bx)
                loss = criterion(logits, by)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        # 4. Validation Evaluation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for i in range(0, N_val, 256):
                bx = X_val[i : i + 256]
                by = y_val[i : i + 256]
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")
                ):
                    logits = model(bx)
                val_preds.append(torch.sigmoid(logits).cpu().numpy())
                val_targets.append(by.cpu().numpy())

        val_preds = np.vstack(val_preds)
        val_targets = np.vstack(val_targets)

        pr_aucs = [
            average_precision_score(val_targets[:, h], val_preds[:, h])
            if np.sum(val_targets[:, h]) > 0
            else 0.0
            for h in range(3)
        ]
        mean_pr_auc = float(np.mean(pr_aucs))
        if mean_pr_auc > best_mean_pr_auc:
            best_mean_pr_auc = mean_pr_auc

        # Optuna pruning check
        trial.report(mean_pr_auc, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_mean_pr_auc


def run_optimization(
    n_trials: int = 20,
    epochs_per_trial: int = 10,
    timeout: int = 3600,
    storage: str = None,
    study_name: str = "pem_forecaster_tuning",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print("HYPERPARAMETER OPTIMIZATION (OPTUNA)")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Number of trials: {n_trials}")
    print(f"Epochs per trial: {epochs_per_trial}")
    print(f"Timeout: {timeout} seconds")

    # Path resolution
    data_dir = str(ROOT / "ml" / "data")
    windows_path = os.path.join(data_dir, "windows.npy")
    labels_path = os.path.join(data_dir, "labels.npy")

    if not os.path.exists(windows_path) or not os.path.exists(labels_path):
        print(f"Error: Missing dataset files in {data_dir}. Run ml/data/ingest.py first.")
        sys.exit(1)

    print(f"Loading dataset from {data_dir} ...")
    windows = np.load(windows_path)
    labels = np.load(labels_path)

    # Train / Val split (70% train, 15% val)
    N_total = len(windows)
    train_end = int(N_total * 0.70)
    val_end = int(N_total * 0.85)

    X_train = windows[:train_end]
    y_train = labels[:train_end]
    X_val = windows[train_end:val_end]
    y_val = labels[train_end:val_end]

    # Preload directly to GPU
    print("Preloading tensors to GPU memory ...")
    X_train_t = torch.nan_to_num(torch.from_numpy(X_train).float(), 0.0).to(device)
    y_train_t = torch.from_numpy(y_train).float().to(device)
    X_val_t = torch.nan_to_num(torch.from_numpy(X_val).float(), 0.0).to(device)
    y_val_t = torch.from_numpy(y_val).float().to(device)

    # Calculate positive weights
    pos_counts = np.sum(y_train, axis=0)
    neg_counts = len(y_train) - pos_counts
    pos_weight = torch.FloatTensor(neg_counts / np.clip(pos_counts, 1, None))

    pretrain_ckpt = str(ROOT / "ml" / "checkpoints" / "pretrain_best.pt")

    # Define objective wrapper
    def objective(trial: optuna.Trial) -> float:
        return train_and_eval_forecaster(
            trial=trial,
            X_train=X_train_t,
            y_train=y_train_t,
            X_val=X_val_t,
            y_val=y_val_t,
            pos_weight=pos_weight,
            device=device,
            epochs=epochs_per_trial,
            pretrain_ckpt_path=pretrain_ckpt,
        )

    # Create Optuna study with TPE Sampler and Median Pruner
    sampler = optuna.samplers.TPESampler(seed=42)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2)

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=True,
    )

    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)

    # Print summary
    pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

    print("\n" + "=" * 80)
    print("OPTIMIZATION STUDY SUMMARY")
    print("=" * 80)
    print(f"Study statistics:")
    print(f"  Total trials:    {len(study.trials)}")
    print(f"  Complete trials: {len(complete_trials)}")
    print(f"  Pruned trials:   {len(pruned_trials)}")

    best_trial = study.best_trial
    print(f"\nBest Trial (Trial #{best_trial.number}):")
    print(f"  Target Metric (Mean PR-AUC): {best_trial.value:.4f}")
    print("  Optimal Hyperparameters:")
    for key, val in best_trial.params.items():
        print(f"    - {key}: {val}")

    # Save best parameters to config
    config_dir = str(ROOT / "ml" / "configs")
    os.makedirs(config_dir, exist_ok=True)
    out_yaml = os.path.join(config_dir, "best_hyperparameters.yaml")
    
    save_data = {
        "best_mean_pr_auc": float(best_trial.value),
        "best_trial_number": int(best_trial.number),
        "hyperparameters": best_trial.params,
    }
    with open(out_yaml, "w") as f:
        yaml.dump(save_data, f, default_flow_style=False)
    print(f"\nSaved best hyperparameters to: {out_yaml}")
    print("=" * 80)

    return study


def parse_args():
    parser = argparse.ArgumentParser(description="Optuna Hyperparameter Search for PEM Forecaster")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna optimization trials (default: 20)")
    parser.add_argument("--epochs", type=int, default=8, help="Epochs per trial (default: 8)")
    parser.add_argument("--timeout", type=int, default=3600, help="Maximum search timeout in seconds (default: 3600)")
    parser.add_argument("--study-name", type=str, default="pem_forecaster_tuning", help="Optuna study name")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_optimization(
        n_trials=args.n_trials,
        epochs_per_trial=args.epochs,
        timeout=args.timeout,
        study_name=args.study_name,
    )
