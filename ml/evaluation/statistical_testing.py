import os
import sys
from pathlib import Path
import argparse
import json
import math

# Ensure project root is in sys.path for direct script execution
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss
import scipy.stats as stats
from tqdm import tqdm

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster
from ml.evaluation.metrics import (
    compute_auroc,
    compute_pr_auc,
    compute_far,
    compute_precision_at_recall,
    compute_sensitivity_at_specificity,
)


def set_seed(seed: int):
    """Set random seed across all libraries for deterministic reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_single_seed(
    seed: int,
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    X_test_t: torch.Tensor,
    y_test_t: torch.Tensor,
    pos_weight: torch.Tensor,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 5e-4,
    n_frozen_layers: int = 4,
    pretrain_ckpt: str = None,
) -> dict:
    """Trains a PEMForecaster with a fixed random seed and evaluates on the test set."""
    set_seed(seed)
    
    backbone = PatchTSTMAE(
        patch_size=12,
        d_model=128,
        n_heads=8,
        n_encoder_layers=6,
        n_decoder_layers=2,
        dropout=0.0,
        mask_ratio=0.75,
    )
    if pretrain_ckpt and os.path.exists(pretrain_ckpt):
        backbone.load_state_dict(
            torch.load(pretrain_ckpt, map_location="cpu", weights_only=True),
            strict=False,
        )

    model = PEMForecaster(backbone, n_frozen_layers=n_frozen_layers).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

    N_train = len(X_train_t)
    N_val = len(X_val_t)
    N_test = len(X_test_t)
    
    best_val_pr_auc = 0.0
    best_state_dict = None

    # Training Loop
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(N_train, device=device)
        shuffled_x = X_train_t[perm]
        shuffled_y = y_train_t[perm]

        for i in range(0, N_train, batch_size):
            bx = shuffled_x[i : i + batch_size]
            by = shuffled_y[i : i + batch_size]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(bx)
                loss = criterion(logits, by)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        # Validation Check
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for i in range(0, N_val, batch_size):
                bx = X_val_t[i : i + batch_size]
                by = y_val_t[i : i + batch_size]
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits = model(bx)
                val_preds.append(torch.sigmoid(logits).cpu().numpy())
                val_targets.append(by.cpu().numpy())

        val_preds = np.vstack(val_preds)
        val_targets = np.vstack(val_targets)
        
        pr_aucs = [
            average_precision_score(val_targets[:, h], val_preds[:, h]) if np.sum(val_targets[:, h]) > 0 else 0.0
            for h in range(3)
        ]
        mean_val_pr_auc = float(np.mean(pr_aucs))
        if mean_val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = mean_val_pr_auc
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Load best validation checkpoint for final test evaluation
    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    model.eval()
    test_preds, test_targets = [], []
    with torch.no_grad():
        for i in range(0, N_test, batch_size):
            bx = X_test_t[i : i + batch_size]
            by = y_test_t[i : i + batch_size]
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(bx)
            test_preds.append(torch.sigmoid(logits).cpu().numpy())
            test_targets.append(by.cpu().numpy())

    test_preds = np.vstack(test_preds)
    test_targets = np.vstack(test_targets)

    horizons = ["12h", "24h", "48h"]
    seed_metrics = {}
    
    for h_idx, h_name in enumerate(horizons):
        y_t = test_targets[:, h_idx]
        y_p = test_preds[:, h_idx]
        
        auroc = float(compute_auroc(y_t, y_p))
        pr_auc = float(compute_pr_auc(y_t, y_p))
        far = float(compute_far(y_t, y_p, threshold=0.5))
        prec_at_rec = float(compute_precision_at_recall(y_t, y_p, target_recall=0.80))
        sens_at_spec = float(compute_sensitivity_at_specificity(y_t, y_p, target_specificity=0.80))
        brier = float(brier_score_loss(y_t, y_p))

        seed_metrics[h_name] = {
            "auroc": auroc,
            "pr_auc": pr_auc,
            "far": far,
            "prec_at_rec80": prec_at_rec,
            "sens_at_spec80": sens_at_spec,
            "brier_score": brier,
        }

    seed_metrics["mean"] = {
        "auroc": float(np.mean([seed_metrics[h]["auroc"] for h in horizons])),
        "pr_auc": float(np.mean([seed_metrics[h]["pr_auc"] for h in horizons])),
        "far": float(np.mean([seed_metrics[h]["far"] for h in horizons])),
        "brier_score": float(np.mean([seed_metrics[h]["brier_score"] for h in horizons])),
    }
    return seed_metrics


def run_statistical_testing(
    seeds: list = None,
    epochs_per_seed: int = 10,
    batch_size: int = 256,
    lr: float = 5e-4,
    n_frozen_layers: int = 4,
):
    if seeds is None:
        seeds = [42, 123, 456, 789, 2026]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 85, flush=True)
    print(f"MULTI-SEED STATISTICAL SIGNIFICANCE TESTING ({len(seeds)} Random Seeds)", flush=True)
    print("=" * 85, flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Seeds: {seeds}", flush=True)
    print(f"Epochs per seed: {epochs_per_seed}", flush=True)

    # Path resolution
    data_dir = str(ROOT / "ml" / "data")
    windows_path = os.path.join(data_dir, "windows.npy")
    labels_path = os.path.join(data_dir, "labels.npy")

    if not os.path.exists(windows_path) or not os.path.exists(labels_path):
        print(f"Error: Dataset files missing in {data_dir}. Run ml/data/ingest.py first.")
        sys.exit(1)

    print(f"Loading datasets from {data_dir} ...", flush=True)
    windows = np.load(windows_path)
    labels = np.load(labels_path)

    # Global 70 / 15 / 15 Split
    N_total = len(windows)
    train_end = int(N_total * 0.70)
    val_end = int(N_total * 0.85)

    X_train, y_train = windows[:train_end], labels[:train_end]
    X_val, y_val = windows[train_end:val_end], labels[train_end:val_end]
    X_test, y_test = windows[val_end:], labels[val_end:]

    print(f"Preloading tensors into GPU VRAM ...", flush=True)
    X_train_t = torch.nan_to_num(torch.from_numpy(X_train).float(), 0.0).to(device)
    y_train_t = torch.from_numpy(y_train).float().to(device)
    X_val_t = torch.nan_to_num(torch.from_numpy(X_val).float(), 0.0).to(device)
    y_val_t = torch.from_numpy(y_val).float().to(device)
    X_test_t = torch.nan_to_num(torch.from_numpy(X_test).float(), 0.0).to(device)
    y_test_t = torch.from_numpy(y_test).float().to(device)

    # Positive Class Weighting
    pos_counts = np.sum(y_train, axis=0)
    neg_counts = len(y_train) - pos_counts
    pos_weight = torch.FloatTensor(neg_counts / np.clip(pos_counts, 1, None))

    pretrain_ckpt = str(ROOT / "ml" / "checkpoints" / "pretrain_best.pt")
    
    per_seed_results = []
    horizons = ["12h", "24h", "48h"]

    print("\nStarting Multi-Seed Training Runs...", flush=True)
    print("-" * 85, flush=True)

    for idx, seed in enumerate(seeds, 1):
        print(f"--> [Run {idx}/{len(seeds)}] Training with Seed = {seed} ...", flush=True)
        res = train_single_seed(
            seed=seed,
            X_train_t=X_train_t,
            y_train_t=y_train_t,
            X_val_t=X_val_t,
            y_val_t=y_val_t,
            X_test_t=X_test_t,
            y_test_t=y_test_t,
            pos_weight=pos_weight,
            device=device,
            epochs=epochs_per_seed,
            batch_size=batch_size,
            lr=lr,
            n_frozen_layers=n_frozen_layers,
            pretrain_ckpt=pretrain_ckpt,
        )
        per_seed_results.append({"seed": seed, "metrics": res})
        print(
            f"    Result (Seed {seed:5d}) | Mean AUROC: {res['mean']['auroc']:.4f} | "
            f"Mean PR-AUC: {res['mean']['pr_auc']:.4f} | "
            f"PR-AUC (12h/24h/48h): {res['12h']['pr_auc']:.4f}/{res['24h']['pr_auc']:.4f}/{res['48h']['pr_auc']:.4f}",
            flush=True,
        )

    # Compute Statistical Aggregates (Mean, Std, 95% CI)
    N = len(seeds)
    t_crit = stats.t.ppf(0.975, df=N - 1) if N > 1 else 1.96

    stat_summary = {}
    all_sections = horizons + ["mean"]
    metric_keys = ["auroc", "pr_auc", "far", "brier_score"]

    for sec in all_sections:
        stat_summary[sec] = {}
        for m in metric_keys:
            vals = [r["metrics"][sec][m] for r in per_seed_results]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if N > 1 else 0.0
            sem_val = std_val / math.sqrt(N) if N > 1 else 0.0
            ci_val = t_crit * sem_val
            
            stat_summary[sec][m] = {
                "mean": mean_val,
                "std": std_val,
                "sem": sem_val,
                "ci95_lower": mean_val - ci_val,
                "ci95_upper": mean_val + ci_val,
                "ci95_margin": ci_val,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

    # Print Summary Table
    print("\n" + "=" * 85, flush=True)
    print("STATISTICAL TESTING SUMMARY (Mean +/- Std [95% Confidence Interval])", flush=True)
    print("=" * 85, flush=True)
    print(f"{'Horizon':<10} | {'AUROC':<22} | {'PR-AUC':<22} | {'FAR':<22}", flush=True)
    print("-" * 85, flush=True)

    for h in horizons + ["mean"]:
        auroc_str = f"{stat_summary[h]['auroc']['mean']:.4f} +/- {stat_summary[h]['auroc']['std']:.4f}"
        prauc_str = f"{stat_summary[h]['pr_auc']['mean']:.4f} +/- {stat_summary[h]['pr_auc']['std']:.4f}"
        far_str = f"{stat_summary[h]['far']['mean']:.4f} +/- {stat_summary[h]['far']['std']:.4f}"
        label = h.upper() if h == "mean" else f"Horizon {h}"
        print(f"{label:<10} | {auroc_str:<22} | {prauc_str:<22} | {far_str:<22}", flush=True)

    print("-" * 85, flush=True)
    print("95% Confidence Intervals (CI):", flush=True)
    for h in horizons + ["mean"]:
        label = h.upper() if h == "mean" else f"{h}"
        print(
            f"  * {label:>5s} Horizon: AUROC [{stat_summary[h]['auroc']['ci95_lower']:.4f}, {stat_summary[h]['auroc']['ci95_upper']:.4f}] | "
            f"PR-AUC [{stat_summary[h]['pr_auc']['ci95_lower']:.4f}, {stat_summary[h]['pr_auc']['ci95_upper']:.4f}]",
            flush=True,
        )

    # Save to JSON
    out_dir = str(ROOT / "ml" / "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "statistical_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "summary": stat_summary, "per_seed": per_seed_results}, f, indent=2)
    print(f"\nSaved statistical JSON results to: {json_path}", flush=True)

    # Save to Markdown Report
    md_path = os.path.join(out_dir, "statistical_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Multi-Seed Statistical Significance Report\n\n")
        f.write(f"**Model:** PEMForecaster (PatchTST Backbone)\n")
        f.write(f"**Number of Random Seeds:** {len(seeds)} (`{seeds}`)\n")
        f.write(f"**Confidence Level:** 95% (Student's t-distribution, df = {N - 1})\n\n")
        f.write("## 1. Aggregate Performance Metrics\n\n")
        f.write("| Horizon | AUROC (Mean \u00b1 Std) | AUROC (95% CI) | PR-AUC (Mean \u00b1 Std) | PR-AUC (95% CI) | FAR (Mean \u00b1 Std) |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for h in horizons:
            f.write(
                f"| **{h}** | {stat_summary[h]['auroc']['mean']:.4f} \u00b1 {stat_summary[h]['auroc']['std']:.4f} | "
                f"[{stat_summary[h]['auroc']['ci95_lower']:.4f}, {stat_summary[h]['auroc']['ci95_upper']:.4f}] | "
                f"{stat_summary[h]['pr_auc']['mean']:.4f} \u00b1 {stat_summary[h]['pr_auc']['std']:.4f} | "
                f"[{stat_summary[h]['pr_auc']['ci95_lower']:.4f}, {stat_summary[h]['pr_auc']['ci95_upper']:.4f}] | "
                f"{stat_summary[h]['far']['mean']:.4f} \u00b1 {stat_summary[h]['far']['std']:.4f} |\n"
            )
        f.write(
            f"| **Overall Mean** | **{stat_summary['mean']['auroc']['mean']:.4f} \u00b1 {stat_summary['mean']['auroc']['std']:.4f}** | "
            f"**[{stat_summary['mean']['auroc']['ci95_lower']:.4f}, {stat_summary['mean']['auroc']['ci95_upper']:.4f}]** | "
            f"**{stat_summary['mean']['pr_auc']['mean']:.4f} \u00b1 {stat_summary['mean']['pr_auc']['std']:.4f}** | "
            f"**[{stat_summary['mean']['pr_auc']['ci95_lower']:.4f}, {stat_summary['mean']['pr_auc']['ci95_upper']:.4f}]** | "
            f"**{stat_summary['mean']['far']['mean']:.4f} \u00b1 {stat_summary['mean']['far']['std']:.4f}** |\n\n"
        )
        f.write("## 2. Per-Seed Individual Runs\n\n")
        f.write("| Seed | 12h AUROC / PR-AUC | 24h AUROC / PR-AUC | 48h AUROC / PR-AUC | Mean AUROC / PR-AUC |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for r in per_seed_results:
            s = r["seed"]
            m = r["metrics"]
            f.write(
                f"| `{s}` | {m['12h']['auroc']:.4f} / {m['12h']['pr_auc']:.4f} | "
                f"{m['24h']['auroc']:.4f} / {m['24h']['pr_auc']:.4f} | "
                f"{m['48h']['auroc']:.4f} / {m['48h']['pr_auc']:.4f} | "
                f"**{m['mean']['auroc']:.4f} / {m['mean']['pr_auc']:.4f}** |\n"
            )
    print(f"Saved statistical Markdown report to: {md_path}", flush=True)
    print("=" * 85, flush=True)

    return stat_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Seed Statistical Testing for PEM Forecaster")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 2026], help="List of random seeds (default: 42 123 456 789 2026)")
    parser.add_argument("--epochs", type=int, default=8, help="Epochs per seed (default: 8)")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size (default: 256)")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate (default: 5e-4)")
    parser.add_argument("--n-frozen-layers", type=int, default=4, help="Frozen backbone layers (default: 4)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_statistical_testing(
        seeds=args.seeds,
        epochs_per_seed=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_frozen_layers=args.n_frozen_layers,
    )
