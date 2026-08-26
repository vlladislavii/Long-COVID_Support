"""
Robustness & Sensor Failure Stress Testing Suite for Long-COVID PEM Forecaster.

Evaluates model resilience under realistic physiological wearable failure modes:
  1. SpO2 Sensor Dropouts (30%, 50%, 70% random loss)
  2. Heart Rate Gaussian Noise (Additive sensor noise sigma in [0.5, 1.0, 2.0])
  3. Continuous Sensor Outage / Blackouts (Consecutive 2h, 4h, 8h outages)
  4. Multi-Sensor Missingness (10%, 25%, 50% global missingness)

Outputs:
  - JSON Metrics: ml/experiments/outputs/robustness_results.json
  - Publication Curves: ml/experiments/outputs/robustness_curves.png
"""

import os
import sys
from pathlib import Path
import argparse
import json
import time

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Computes multi-horizon AUROC and PR-AUC."""
    horizons = ["12h", "24h", "48h"]
    res = {}
    for h_idx, h in enumerate(horizons):
        yt = y_true[:, h_idx]
        yp = y_pred[:, h_idx]
        auroc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
        pr_auc = float(average_precision_score(yt, yp)) if np.sum(yt) > 0 else 0.0
        res[h] = {"auroc": round(auroc, 4), "pr_auc": round(pr_auc, 4)}
    res["mean"] = {
        "auroc": round(float(np.mean([res[h]["auroc"] for h in horizons])), 4),
        "pr_auc": round(float(np.mean([res[h]["pr_auc"] for h in horizons])), 4),
    }
    return res


def run_inference(model: nn.Module, X_test: torch.Tensor, device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Runs batched inference on corrupted inputs."""
    model.eval()
    preds = []
    N = len(X_test)
    with torch.no_grad():
        for i in range(0, N, batch_size):
            bx = X_test[i : i + batch_size].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(bx)
            probs = torch.sigmoid(logits)
            preds.append(probs.cpu().numpy())
    return np.vstack(preds)


def test_robustness_suite(
    checkpoint_path: str = None,
    data_dir: str = None,
    output_dir: str = None,
    batch_size: int = 256,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 85)
    print("ROBUSTNESS & SENSOR FAILURE EXPERIMENTAL SUITE")
    print("=" * 85)
    print(f"Device: {device}")

    # Path resolution
    if data_dir is None:
        data_dir = str(ROOT / "ml" / "data")
    if output_dir is None:
        output_dir = str(ROOT / "ml" / "experiments" / "outputs")
    os.makedirs(output_dir, exist_ok=True)

    if checkpoint_path is None:
        checkpoint_path = str(ROOT / "ml" / "checkpoints" / "forecaster_best.pt")

    print(f"Loading test dataset from {data_dir} ...")
    windows = np.load(os.path.join(data_dir, "windows.npy"))
    labels = np.load(os.path.join(data_dir, "labels.npy"))

    # Test split (last 15%)
    val_end = int(len(windows) * 0.85)
    X_test_orig = windows[val_end:]
    y_test = labels[val_end:]
    print(f"Test samples: {len(X_test_orig):,} windows")

    # Load Model
    backbone = PatchTSTMAE()
    model = PEMForecaster(backbone).to(device)
    if os.path.exists(checkpoint_path):
        print(f"Loading trained forecaster from {checkpoint_path} ...")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)
    else:
        print("Warning: No checkpoint found, using active initialization.")

    results = {}

    # ------------------------------------------------------------------------
    # 0. Clean Baseline
    # ------------------------------------------------------------------------
    print("\n[0] Evaluating Clean Baseline (No Corruption)...")
    X_clean = torch.nan_to_num(torch.from_numpy(X_test_orig).float(), 0.0)
    preds_clean = run_inference(model, X_clean, device, batch_size)
    clean_metrics = evaluate_predictions(y_test, preds_clean)
    results["clean_baseline"] = clean_metrics
    print(f"  Clean 24h AUROC: {clean_metrics['24h']['auroc']:.4f} | PR-AUC: {clean_metrics['24h']['pr_auc']:.4f}")

    # ------------------------------------------------------------------------
    # 1. SpO2 Sensor Dropouts (Channel 2: average_spo2_value)
    # ------------------------------------------------------------------------
    print("\n[1] Stress Testing SpO2 Sensor Dropouts (30%, 50%, 70% missingness)...")
    spo2_channel = 2
    spo2_results = {}
    for drop_rate in [0.1, 0.3, 0.5, 0.7, 0.9]:
        X_corrupt = X_test_orig.copy()
        mask = np.random.rand(X_corrupt.shape[0], X_corrupt.shape[1]) < drop_rate
        X_corrupt[:, :, spo2_channel][mask] = 0.0  # zero-fill (missing)
        preds = run_inference(model, torch.nan_to_num(torch.from_numpy(X_corrupt).float(), 0.0), device, batch_size)
        m = evaluate_predictions(y_test, preds)
        spo2_results[f"drop_{int(drop_rate*100)}%"] = m
        print(f"  -> SpO2 Drop {int(drop_rate*100):2d}% | 24h AUROC: {m['24h']['auroc']:.4f} | PR-AUC: {m['24h']['pr_auc']:.4f}")
    results["spo2_dropouts"] = spo2_results

    # ------------------------------------------------------------------------
    # 2. Heart Rate Additive Gaussian Noise (Channel 0: heart_rate)
    # ------------------------------------------------------------------------
    print("\n[2] Stress Testing Heart Rate Noise Injection (sigma in [0.2, 0.5, 1.0, 2.0])...")
    hr_channel = 0
    hr_results = {}
    for sigma in [0.2, 0.5, 1.0, 1.5, 2.0]:
        X_corrupt = X_test_orig.copy()
        noise = np.random.normal(0.0, sigma, size=(X_corrupt.shape[0], X_corrupt.shape[1]))
        X_corrupt[:, :, hr_channel] += noise
        preds = run_inference(model, torch.nan_to_num(torch.from_numpy(X_corrupt).float(), 0.0), device, batch_size)
        m = evaluate_predictions(y_test, preds)
        hr_results[f"noise_sigma_{sigma}"] = m
        print(f"  -> HR Noise sigma={sigma:.1f} | 24h AUROC: {m['24h']['auroc']:.4f} | PR-AUC: {m['24h']['pr_auc']:.4f}")
    results["heart_rate_noise"] = hr_results

    # ------------------------------------------------------------------------
    # 3. Continuous Sensor Outage / Blackout (Consecutive chunks)
    # ------------------------------------------------------------------------
    print("\n[3] Stress Testing Continuous Outage Blackouts (2h, 4h, 8h, 12h chunks)...")
    outage_results = {}
    steps_per_hour = 12  # 5 min steps
    for outage_hours in [2, 4, 8, 12]:
        outage_steps = outage_hours * steps_per_hour
        X_corrupt = X_test_orig.copy()
        # Zero out the most recent `outage_steps` across all channels
        X_corrupt[:, -outage_steps:, :] = 0.0
        preds = run_inference(model, torch.nan_to_num(torch.from_numpy(X_corrupt).float(), 0.0), device, batch_size)
        m = evaluate_predictions(y_test, preds)
        outage_results[f"outage_{outage_hours}h"] = m
        print(f"  -> Outage {outage_hours:2d}h ({outage_steps:3d} steps) | 24h AUROC: {m['24h']['auroc']:.4f} | PR-AUC: {m['24h']['pr_auc']:.4f}")
    results["sensor_outages"] = outage_results

    # ------------------------------------------------------------------------
    # 4. Multi-Sensor Random Missingness
    # ------------------------------------------------------------------------
    print("\n[4] Stress Testing Global Multi-Sensor Missingness (10%, 25%, 50%)...")
    multi_results = {}
    for global_drop in [0.10, 0.25, 0.50, 0.75]:
        X_corrupt = X_test_orig.copy()
        mask = np.random.rand(*X_corrupt.shape) < global_drop
        X_corrupt[mask] = 0.0
        preds = run_inference(model, torch.nan_to_num(torch.from_numpy(X_corrupt).float(), 0.0), device, batch_size)
        m = evaluate_predictions(y_test, preds)
        multi_results[f"global_missing_{int(global_drop*100)}%"] = m
        print(f"  -> Global Missing {int(global_drop*100):2d}% | 24h AUROC: {m['24h']['auroc']:.4f} | PR-AUC: {m['24h']['pr_auc']:.4f}")
    results["global_missingness"] = multi_results

    # Save JSON Results
    json_path = os.path.join(output_dir, "robustness_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] Robustness metrics JSON -> {json_path}")

    # Generate Publication Figure
    plot_path = os.path.join(output_dir, "robustness_curves.png")
    generate_robustness_plot(results, plot_path)
    print(f"[Saved] Robustness degradation plot -> {plot_path}")
    print("=" * 85)

    return results


def generate_robustness_plot(results: dict, output_path: str):
    """Plots multi-panel robustness degradation curves."""
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)

    clean_auroc = results["clean_baseline"]["24h"]["auroc"]
    clean_prauc = results["clean_baseline"]["24h"]["pr_auc"]

    # 1. SpO2 Dropouts
    ax = axes[0, 0]
    drops = [10, 30, 50, 70, 90]
    aurocs = [results["spo2_dropouts"][f"drop_{d}%"]["24h"]["auroc"] for d in drops]
    praucs = [results["spo2_dropouts"][f"drop_{d}%"]["24h"]["pr_auc"] for d in drops]
    ax.plot(drops, aurocs, marker="o", linewidth=2.2, color="#4e79a7", label="24h AUROC")
    ax.plot(drops, praucs, marker="s", linewidth=2.2, color="#e15759", label="24h PR-AUC")
    ax.axhline(clean_auroc, color="#4e79a7", linestyle="--", alpha=0.5, label="Clean AUROC")
    ax.axhline(clean_prauc, color="#e15759", linestyle="--", alpha=0.5, label="Clean PR-AUC")
    ax.set_title("A. SpO2 Sensor Dropout Resilience", fontweight="bold")
    ax.set_xlabel("SpO2 Missingness Ratio (%)")
    ax.set_ylabel("Metric Score")
    ax.legend(loc="lower left", fontsize=8.5)

    # 2. HR Noise
    ax = axes[0, 1]
    sigmas = [0.2, 0.5, 1.0, 1.5, 2.0]
    aurocs = [results["heart_rate_noise"][f"noise_sigma_{s}"]["24h"]["auroc"] for s in sigmas]
    praucs = [results["heart_rate_noise"][f"noise_sigma_{s}"]["24h"]["pr_auc"] for s in sigmas]
    ax.plot(sigmas, aurocs, marker="o", linewidth=2.2, color="#59a14f", label="24h AUROC")
    ax.plot(sigmas, praucs, marker="s", linewidth=2.2, color="#f28e2b", label="24h PR-AUC")
    ax.set_title("B. Heart Rate Sensor Noise Resilience", fontweight="bold")
    ax.set_xlabel("Noise Std Dev (Sigma)")
    ax.set_ylabel("Metric Score")
    ax.legend(loc="lower left", fontsize=8.5)

    # 3. Continuous Outages
    ax = axes[1, 0]
    hours = [2, 4, 8, 12]
    aurocs = [results["sensor_outages"][f"outage_{h}h"]["24h"]["auroc"] for h in hours]
    praucs = [results["sensor_outages"][f"outage_{h}h"]["24h"]["pr_auc"] for h in hours]
    ax.plot(hours, aurocs, marker="o", linewidth=2.2, color="#76b7b2", label="24h AUROC")
    ax.plot(hours, praucs, marker="s", linewidth=2.2, color="#b07aa1", label="24h PR-AUC")
    ax.set_title("C. Continuous Sensor Blackout / Outage", fontweight="bold")
    ax.set_xlabel("Consecutive Outage Duration (Hours)")
    ax.set_ylabel("Metric Score")
    ax.legend(loc="lower left", fontsize=8.5)

    # 4. Multi-Sensor Missingness
    ax = axes[1, 1]
    g_drops = [10, 25, 50, 75]
    aurocs = [results["global_missingness"][f"global_missing_{d}%"]["24h"]["auroc"] for d in g_drops]
    praucs = [results["global_missingness"][f"global_missing_{d}%"]["24h"]["pr_auc"] for d in g_drops]
    ax.plot(g_drops, aurocs, marker="o", linewidth=2.2, color="#edc948", label="24h AUROC")
    ax.plot(g_drops, praucs, marker="s", linewidth=2.2, color="#9c755f", label="24h PR-AUC")
    ax.set_title("D. Global Multi-Sensor Missingness", fontweight="bold")
    ax.set_xlabel("Global Missingness Ratio (%)")
    ax.set_ylabel("Metric Score")
    ax.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("PatchTST Robustness & Sensor Failure Stress Testing", fontweight="bold", fontsize=15, y=0.99)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Robustness & Noise Stress Testing Suite")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to forecaster_best.pt")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to ml/data directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save output plots/json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    test_robustness_suite(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
