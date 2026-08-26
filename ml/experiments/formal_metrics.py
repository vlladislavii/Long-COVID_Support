"""
Formal Metrics & Calibration Evaluation Suite for Long-COVID PEM Forecaster.

Generates:
  1. Multi-Horizon ROC Curves (12h, 24h, 48h)
  2. Precision-Recall Curves with baseline prevalence markers
  3. Reliability Calibration Diagrams & Expected Calibration Error (ECE)
  4. Predicted Risk Score Distribution Histograms

Outputs:
  - JSON Metrics: ml/experiments/outputs/formal_metrics.json
  - Publication Figure: ml/experiments/outputs/formal_evaluation_curves.png
"""

import os
import sys
from pathlib import Path
import argparse
import json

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
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE)."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        bin_mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if np.sum(bin_mask) > 0:
            bin_acc = np.mean(y_true[bin_mask])
            bin_conf = np.mean(y_prob[bin_mask])
            bin_weight = np.sum(bin_mask) / n
            ece += bin_weight * np.abs(bin_acc - bin_conf)
    return float(ece)


def run_formal_evaluation(
    checkpoint_path: str = None,
    data_dir: str = None,
    output_dir: str = None,
    batch_size: int = 256,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 85)
    print("FORMAL METRICS & CALIBRATION EVALUATION SUITE")
    print("=" * 85)
    print(f"Device: {device}")

    if data_dir is None:
        data_dir = str(ROOT / "ml" / "data")
    if output_dir is None:
        output_dir = str(ROOT / "ml" / "experiments" / "outputs")
    os.makedirs(output_dir, exist_ok=True)

    if checkpoint_path is None:
        checkpoint_path = str(ROOT / "ml" / "checkpoints" / "forecaster_best.pt")

    print(f"Loading test set from {data_dir} ...")
    windows = np.load(os.path.join(data_dir, "windows.npy"))
    labels = np.load(os.path.join(data_dir, "labels.npy"))

    # Test split (last 15%)
    val_end = int(len(windows) * 0.85)
    X_test = torch.nan_to_num(torch.from_numpy(windows[val_end:]).float(), 0.0)
    y_test = labels[val_end:]
    print(f"Test samples: {len(X_test):,} windows")

    # Load Model
    backbone = PatchTSTMAE()
    model = PEMForecaster(backbone).to(device)
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path} ...")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)

    # Batched Inference
    model.eval()
    preds_list = []
    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            bx = X_test[i : i + batch_size].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(bx)
            probs = torch.sigmoid(logits)
            preds_list.append(probs.cpu().numpy())

    y_pred = np.vstack(preds_list)
    horizons = ["12h", "24h", "48h"]
    results = {}

    for h_idx, h in enumerate(horizons):
        yt = y_test[:, h_idx]
        yp = y_pred[:, h_idx]

        auroc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
        pr_auc = float(average_precision_score(yt, yp)) if np.sum(yt) > 0 else 0.0
        brier = float(brier_score_loss(yt, yp))
        ece = compute_ece(yt, yp, n_bins=10)
        pos_prevalence = float(np.mean(yt))

        results[h] = {
            "auroc": round(auroc, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4),
            "ece": round(ece, 4),
            "positive_prevalence": round(pos_prevalence, 4),
        }
        print(f"  * Horizon {h:3s}: AUROC = {auroc:.4f} | PR-AUC = {pr_auc:.4f} | Brier = {brier:.4f} | ECE = {ece:.4f}")

    results["macro_avg"] = {
        "auroc": round(float(np.mean([results[h]["auroc"] for h in horizons])), 4),
        "pr_auc": round(float(np.mean([results[h]["pr_auc"] for h in horizons])), 4),
        "brier_score": round(float(np.mean([results[h]["brier_score"] for h in horizons])), 4),
        "ece": round(float(np.mean([results[h]["ece"] for h in horizons])), 4),
    }

    # Save JSON
    json_path = os.path.join(output_dir, "formal_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] Formal metrics JSON -> {json_path}")

    # Generate Publication Figure
    plot_path = os.path.join(output_dir, "formal_evaluation_curves.png")
    generate_formal_curves_plot(y_test, y_pred, results, plot_path)
    print(f"[Saved] Publication evaluation curves -> {plot_path}")
    print("=" * 85)

    return results


def generate_formal_curves_plot(y_true: np.ndarray, y_pred: np.ndarray, metrics: dict, output_path: str):
    """Generates 4-panel publication evaluation curves (ROC, PR, Calibration, Distribution)."""
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=300)
    horizons = ["12h", "24h", "48h"]
    colors = {"12h": "#4e79a7", "24h": "#e15759", "48h": "#59a14f"}

    # Panel A: ROC Curves
    ax_roc = axes[0, 0]
    for h_idx, h in enumerate(horizons):
        fpr, tpr, _ = roc_curve(y_true[:, h_idx], y_pred[:, h_idx])
        auroc = metrics[h]["auroc"]
        ax_roc.plot(fpr, tpr, color=colors[h], linewidth=2.2, label=f"{h} (AUROC = {auroc:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax_roc.set_title("A. Multi-Horizon ROC Discrimination", fontweight="bold", fontsize=12)
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.legend(loc="lower right")

    # Panel B: Precision-Recall Curves
    ax_pr = axes[0, 1]
    for h_idx, h in enumerate(horizons):
        prec, rec, _ = precision_recall_curve(y_true[:, h_idx], y_pred[:, h_idx])
        pr_auc = metrics[h]["pr_auc"]
        ax_pr.plot(rec, prec, color=colors[h], linewidth=2.2, label=f"{h} (PR-AUC = {pr_auc:.3f})")
        prev = metrics[h]["positive_prevalence"]
        ax_pr.axhline(prev, color=colors[h], linestyle=":", alpha=0.4)
    ax_pr.set_title("B. Precision-Recall Curves (PEM Event Detection)", fontweight="bold", fontsize=12)
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (Positive Predictive Value)")
    ax_pr.legend(loc="upper right")

    # Panel C: Reliability Calibration Curves
    ax_cal = axes[1, 0]
    for h_idx, h in enumerate(horizons):
        frac_pos, mean_pred = calibration_curve(y_true[:, h_idx], y_pred[:, h_idx], n_bins=10)
        ece = metrics[h]["ece"]
        ax_cal.plot(mean_pred, frac_pos, "s-", color=colors[h], linewidth=2.0, label=f"{h} (ECE = {ece:.3f})")
    ax_cal.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    ax_cal.set_title("C. Probability Calibration & Reliability", fontweight="bold", fontsize=12)
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Empirical Crash Frequency")
    ax_cal.legend(loc="upper left")

    # Panel D: Predicted Risk Distributions
    ax_dist = axes[1, 1]
    for h_idx, h in enumerate(horizons):
        sns.kdeplot(y_pred[:, h_idx], ax=ax_dist, color=colors[h], linewidth=2.0, label=f"{h} Horizon", fill=True, alpha=0.15)
    ax_dist.set_title("D. Predicted Risk Score Distribution", fontweight="bold", fontsize=12)
    ax_dist.set_xlabel("Predicted Probability of PEM Crash")
    ax_dist.set_ylabel("Density")
    ax_dist.legend(loc="upper right")

    fig.suptitle("PatchTST Formal Evaluation & Calibration Analysis", fontweight="bold", fontsize=15, y=0.99)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Formal Metrics and Calibration Analysis")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to forecaster checkpoint")
    parser.add_argument("--data-dir", type=str, default=None, help="Data directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_formal_evaluation(checkpoint_path=args.checkpoint, data_dir=args.data_dir, output_dir=args.output_dir)
