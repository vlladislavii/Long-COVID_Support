"""
Complete Baseline Benchmarking Suite for Long-COVID PEM Risk Forecasting.

Evaluates:
  1. Logistic Regression (Tabular Summary Statistics)
  2. Random Forest (Tabular Summary Statistics)
  3. XGBoost (Tabular Summary Statistics)
  4. 1D-CNN (Multi-Channel Temporal Convolutions)
  5. LSTM (Multi-Channel Recurrent Network)
  6. GRU (Multi-Channel Recurrent Network)
  7. PatchTST Foundation Model (Loaded from ml/checkpoints/forecaster_best.pt)

Across Horizons:
  - 12 Hours
  - 24 Hours
  - 48 Hours

Metrics Computed:
  - AUROC (Area Under Receiver Operating Characteristic Curve)
  - PR-AUC (Area Under Precision-Recall Curve / Average Precision)
  - Brier Score (Mean Squared Probability Calibration Error)
  - Training Time (Seconds)
  - Inference Latency (Milliseconds per sample & Total Seconds)

Outputs:
  - CSV Comparison Table: ml/experiments/outputs/baseline_comparison.csv
  - JSON Comprehensive Metrics: ml/experiments/outputs/baseline_comparison.json
  - Publication-Quality Figure: ml/experiments/outputs/baselines_comparison_plot.png
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
)
import xgboost as xgb

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ML_DIR = ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster
from ml.data.dataset import create_splits, LongCOVIDDataset


HORIZONS = [12, 24, 48]
HORIZON_NAMES = ["12h", "24h", "48h"]


# ============================================================================
# 1. Feature Extraction for Tabular Baselines
# ============================================================================

def extract_tabular_features(windows: np.ndarray) -> np.ndarray:
    """
    Extracts comprehensive summary statistics and temporal aggregations
    from multivariate physiological time series windows.

    Parameters
    ----------
    windows : np.ndarray of shape (N, T=288, C=11)
        Input physiological windows.

    Returns
    -------
    features : np.ndarray of shape (N, num_features)
        Engineered tabular feature matrix.
    """
    N, T, C = windows.shape

    # 1. Global summary statistics across full 24h window
    f_mean = np.mean(windows, axis=1)           # (N, C)
    f_std = np.std(windows, axis=1)             # (N, C)
    f_min = np.min(windows, axis=1)             # (N, C)
    f_max = np.max(windows, axis=1)             # (N, C)
    f_median = np.median(windows, axis=1)       # (N, C)
    f_p25 = np.percentile(windows, 25, axis=1)  # (N, C)
    f_p75 = np.percentile(windows, 75, axis=1)  # (N, C)
    f_iqr = f_p75 - f_p25                       # (N, C)

    # 2. Boundary & overall trajectory metrics
    f_first = windows[:, 0, :]                  # (N, C)
    f_last = windows[:, -1, :]                  # (N, C)
    f_delta = f_last - f_first                  # (N, C)

    # 3. Sub-window aggregations (Recent dynamics)
    # Last 4 hours (48 steps of 5 min)
    f_rec4h_mean = np.mean(windows[:, -48:, :], axis=1)
    f_rec4h_std = np.std(windows[:, -48:, :], axis=1)
    # Last 12 hours (144 steps of 5 min)
    f_rec12h_mean = np.mean(windows[:, -144:, :], axis=1)
    f_rec12h_std = np.std(windows[:, -144:, :], axis=1)
    # First 4 hours baseline
    f_early4h_mean = np.mean(windows[:, :48, :], axis=1)
    # Shift from baseline to recent
    f_shift = f_rec4h_mean - f_early4h_mean

    # Concatenate all channel-wise engineered features (16 features * C channels)
    engineered = np.concatenate([
        f_mean, f_std, f_min, f_max, f_median, f_p25, f_p75, f_iqr,
        f_first, f_last, f_delta,
        f_rec4h_mean, f_rec4h_std, f_rec12h_mean, f_rec12h_std, f_shift
    ], axis=1)

    engineered = np.nan_to_num(engineered, nan=0.0, posinf=0.0, neginf=0.0)
    return engineered.astype(np.float32)


# ============================================================================
# 2. Deep Learning Baseline Architectures
# ============================================================================

class BaselineCNN1D(nn.Module):
    """
    Multi-channel 1D Temporal Convolutional Network baseline for multi-horizon PEM forecasting.
    Input: (B, T=288, C=11) -> Permuted to (B, C=11, T=288)
    """
    def __init__(self, in_channels: int = 11, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # T -> 144
            nn.Dropout(0.15)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # T -> 72
            nn.Dropout(0.2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),      # T -> 1
            nn.Dropout(0.25)
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> permute to (B, C, T)
        x = x.transpose(1, 2)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.squeeze(-1)
        return self.classifier(x)


class BaselineRNN(nn.Module):
    """
    Multi-channel Recurrent Neural Network baseline (LSTM or GRU) for multi-horizon PEM forecasting.
    Input: (B, T=288, C=11)
    """
    def __init__(
        self,
        in_channels: int = 11,
        hidden_size: int = 64,
        num_layers: int = 2,
        rnn_type: str = "lstm",
        bidirectional: bool = True,
        num_classes: int = 3,
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        num_directions = 2 if bidirectional else 1

        if self.rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=in_channels,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=0.2 if num_layers > 1 else 0.0,
            )
        elif self.rnn_type == "gru":
            self.rnn = nn.GRU(
                input_size=in_channels,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=0.2 if num_layers > 1 else 0.0,
            )
        else:
            raise ValueError(f"Unknown rnn_type: {rnn_type}")

        feat_dim = hidden_size * num_directions
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        out, _ = self.rnn(x)  # (B, T, hidden_size * directions)
        pooled = out.mean(dim=1)  # (B, hidden_size * directions)
        return self.classifier(pooled)


# ============================================================================
# 3. Training & Evaluation Utility Functions
# ============================================================================

def compute_metrics_per_horizon(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Dict[str, float]]:
    """
    Computes AUROC, PR-AUC, and Brier score per horizon for ground truth and predictions.
    """
    results = {}
    for i, h_name in enumerate(HORIZON_NAMES):
        yt = y_true[:, i]
        yp = y_pred[:, i]

        # AUROC
        try:
            if len(np.unique(yt)) > 1:
                auroc = float(roc_auc_score(yt, yp))
            else:
                auroc = 0.5
        except Exception:
            auroc = 0.5

        # PR-AUC
        try:
            if len(np.unique(yt)) > 1:
                pr_auc = float(average_precision_score(yt, yp))
            else:
                pr_auc = float(np.mean(yt)) if len(yt) > 0 else 0.0
        except Exception:
            pr_auc = 0.0

        # Brier Score
        try:
            brier = float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0)))
        except Exception:
            brier = float(np.mean((yp - yt) ** 2))

        results[h_name] = {
            "auroc": round(auroc, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4),
        }

    # Macro-Average across all 3 horizons
    results["macro_avg"] = {
        "auroc": round(float(np.mean([results[h]["auroc"] for h in HORIZON_NAMES])), 4),
        "pr_auc": round(float(np.mean([results[h]["pr_auc"] for h in HORIZON_NAMES])), 4),
        "brier_score": round(float(np.mean([results[h]["brier_score"] for h in HORIZON_NAMES])), 4),
    }
    return results


def train_deep_learning_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
) -> Tuple[nn.Module, float]:
    """
    Trains a PyTorch baseline model using AdamW with validation early checkpointing.
    Returns (best_model, train_time_seconds).
    """
    start_time = time.perf_counter()
    model = model.to(device)
    pos_weight = torch.tensor([8.0, 8.0, 8.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    best_val_loss = float("inf")
    best_state = None
    no_improve_epochs = 0

    for epoch in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        scheduler.step()

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss += loss.item()
                val_batches += 1

        avg_val_loss = val_loss / max(1, val_batches)
        if avg_val_loss < best_val_loss or best_state is None:
            best_val_loss = avg_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience and epochs > 2:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_time = time.perf_counter() - start_time
    return model, train_time


def evaluate_torch_inference(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    """
    Runs inference on the test set and measures inference latency.

    Returns
    -------
    y_probs : np.ndarray of shape (N_test, 3)
    total_time_sec : float
    latency_ms_per_sample : float
    """
    model.eval()
    probs_list = []
    start_time = time.perf_counter()

    with torch.no_grad():
        for bx, _ in test_loader:
            bx = bx.to(device)
            logits = model(bx)
            probs = torch.sigmoid(logits)
            probs_list.append(probs.cpu().numpy())

    total_time = time.perf_counter() - start_time
    y_probs = np.vstack(probs_list)
    n_samples = len(y_probs)
    latency_ms = (total_time / max(1, n_samples)) * 1000.0

    return y_probs, total_time, latency_ms


# ============================================================================
# 4. Baseline Model Runners
# ============================================================================

def run_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    dry_run: bool = False,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Trains and evaluates Logistic Regression with StandardScaler.
    """
    start_train = time.perf_counter()
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    max_iter = 20 if dry_run else 500
    models = []
    for h in range(3):
        yt_h = y_train[:, h]
        if len(np.unique(yt_h)) > 1:
            clf = LogisticRegression(
                max_iter=max_iter,
                class_weight="balanced",
                solver="lbfgs",
                random_state=42 + h,
            )
            clf.fit(X_tr_sc, yt_h)
        else:
            clf = None
        models.append(clf)

    train_time = time.perf_counter() - start_train

    # Inference timing
    start_infer = time.perf_counter()
    preds = []
    for h in range(3):
        clf = models[h]
        if clf is not None:
            p = clf.predict_proba(X_te_sc)[:, 1]
        else:
            p = np.full(len(X_test), float(np.mean(y_train[:, h])))
        preds.append(p)

    total_infer = time.perf_counter() - start_infer
    y_pred = np.column_stack(preds)
    latency_ms = (total_infer / max(1, len(X_test))) * 1000.0

    return y_pred, train_time, total_infer, latency_ms


def run_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    dry_run: bool = False,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Trains and evaluates Random Forest Classifier.
    """
    start_train = time.perf_counter()
    n_estimators = 10 if dry_run else 100
    max_depth = 4 if dry_run else 12

    models = []
    for h in range(3):
        yt_h = y_train[:, h]
        if len(np.unique(yt_h)) > 1:
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=5,
                class_weight="balanced",
                random_state=42 + h,
                n_jobs=-1,
            )
            clf.fit(X_train, yt_h)
        else:
            clf = None
        models.append(clf)

    train_time = time.perf_counter() - start_train

    # Inference timing
    start_infer = time.perf_counter()
    preds = []
    for h in range(3):
        clf = models[h]
        if clf is not None:
            p = clf.predict_proba(X_test)[:, 1]
        else:
            p = np.full(len(X_test), float(np.mean(y_train[:, h])))
        preds.append(p)

    total_infer = time.perf_counter() - start_infer
    y_pred = np.column_stack(preds)
    latency_ms = (total_infer / max(1, len(X_test))) * 1000.0

    return y_pred, train_time, total_infer, latency_ms


def run_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    dry_run: bool = False,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Trains and evaluates XGBoost Classifier.
    """
    start_train = time.perf_counter()
    n_estimators = 10 if dry_run else 100
    max_depth = 3 if dry_run else 5

    models = []
    for h in range(3):
        yt_h = y_train[:, h]
        if len(np.unique(yt_h)) > 1:
            n_pos = np.sum(yt_h == 1)
            n_neg = np.sum(yt_h == 0)
            scale_pos_weight = float(n_neg / max(1, n_pos))

            clf = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42 + h,
                eval_metric="logloss",
                n_jobs=-1,
            )
            clf.fit(X_train, yt_h)
        else:
            clf = None
        models.append(clf)

    train_time = time.perf_counter() - start_train

    # Inference timing
    start_infer = time.perf_counter()
    preds = []
    for h in range(3):
        clf = models[h]
        if clf is not None:
            p = clf.predict_proba(X_test)[:, 1]
        else:
            p = np.full(len(X_test), float(np.mean(y_train[:, h])))
        preds.append(p)

    total_infer = time.perf_counter() - start_infer
    y_pred = np.column_stack(preds)
    latency_ms = (total_infer / max(1, len(X_test))) * 1000.0

    return y_pred, train_time, total_infer, latency_ms


# ============================================================================
# 5. Publication-Quality Plotting Routines
# ============================================================================

def generate_publication_comparison_plot(
    results_dict: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Generates a 3-panel publication-grade figure:
      Panel A: AUROC comparison across horizons (12h, 24h, 48h)
      Panel B: PR-AUC comparison across horizons (12h, 24h, 48h)
      Panel C: Predictive Performance (24h PR-AUC) vs. Inference Latency (ms/sample)
    """
    sns.set_theme(style="whitegrid", font_scale=1.05)
    model_names = list(results_dict.keys())
    horizons = ["12h", "24h", "48h"]

    # Distinct high-contrast color map
    colors = [
        "#4e79a7",  # Logistic Regression
        "#59a14f",  # Random Forest
        "#edc948",  # XGBoost
        "#f28e2b",  # 1D-CNN
        "#e15759",  # LSTM
        "#76b7b2",  # GRU
        "#b07aa1",  # PatchTST
    ]
    model_color_map = {m: colors[i % len(colors)] for i, m in enumerate(model_names)}

    fig = plt.figure(figsize=(18, 11), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.32, wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    bar_width = 0.11
    x = np.arange(len(horizons))

    # Panel A: AUROC
    for idx, m_name in enumerate(model_names):
        scores = [results_dict[m_name]["metrics"][h]["auroc"] for h in horizons]
        offset = (idx - len(model_names) / 2) * bar_width + bar_width / 2
        bars = ax1.bar(
            x + offset,
            scores,
            bar_width,
            label=m_name,
            color=model_color_map[m_name],
            edgecolor="black",
            linewidth=0.7,
            alpha=0.92,
        )
        for bar in bars:
            height = bar.get_height()
            if height > 0.05:
                ax1.annotate(
                    f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    rotation=45,
                )

    ax1.axhline(0.5, color="#777777", linestyle="--", linewidth=1.2, label="Chance (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["12 Hours", "24 Hours", "48 Hours"], fontweight="bold", fontsize=11)
    ax1.set_ylabel("AUROC", fontweight="bold", fontsize=12)
    ax1.set_title("A. AUROC Discrimination Across Forecast Horizons", fontweight="bold", fontsize=13, pad=12)
    ax1.set_ylim([0.35, 1.22])
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8.0, framealpha=0.92, ncol=2)

    # Panel B: PR-AUC
    for idx, m_name in enumerate(model_names):
        scores = [results_dict[m_name]["metrics"][h]["pr_auc"] for h in horizons]
        offset = (idx - len(model_names) / 2) * bar_width + bar_width / 2
        bars = ax2.bar(
            x + offset,
            scores,
            bar_width,
            label=m_name,
            color=model_color_map[m_name],
            edgecolor="black",
            linewidth=0.7,
            alpha=0.92,
        )
        for bar in bars:
            height = bar.get_height()
            if height > 0.02:
                ax2.annotate(
                    f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    rotation=45,
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["12 Hours", "24 Hours", "48 Hours"], fontweight="bold", fontsize=11)
    ax2.set_ylabel("PR-AUC (Average Precision)", fontweight="bold", fontsize=12)
    ax2.set_title("B. Precision-Recall Performance (Rare Event Detection)", fontweight="bold", fontsize=13, pad=12)
    ax2.set_ylim([0.0, 1.22])
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8.0, framealpha=0.92, ncol=2)

    # Panel C: Performance vs. Inference Latency Efficiency Frontier
    latencies = [results_dict[m]["inference_latency_ms"] for m in model_names]
    prauc_24s = [results_dict[m]["metrics"]["24h"]["pr_auc"] for m in model_names]

    for idx, m_name in enumerate(model_names):
        lat = latencies[idx]
        pr = prauc_24s[idx]
        col = model_color_map[m_name]
        m_type = results_dict[m_name]["type"]
        ax3.scatter(
            lat, pr,
            s=220,
            color=col,
            edgecolors="black",
            linewidth=1.2,
            zorder=5,
            label=f"{m_name} ({m_type})"
        )
        ax3.annotate(
            f" {m_name}\n (PR: {pr:.3f}, Lat: {lat:.2f}ms)",
            xy=(lat, pr),
            xytext=(8, -4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    ax3.set_xscale("log")
    ax3.set_xlabel("Inference Latency per Sample (Milliseconds, Log Scale)", fontweight="bold", fontsize=12)
    ax3.set_ylabel("24h Forecast PR-AUC", fontweight="bold", fontsize=12)
    ax3.set_title("C. Predictive Accuracy vs. Computational Latency Trade-Off (Deployment Frontier)", fontweight="bold", fontsize=13, pad=10)
    ax3.grid(True, which="both", linestyle=":", alpha=0.6)
    ax3.set_ylim([-0.05, 1.22])
    ax3.legend(loc="lower left", fontsize=8.5, framealpha=0.95, ncol=2)

    fig.suptitle(
        "Complete Baseline Benchmarking Suite -- Long-COVID PEM Risk Forecasting Performance",
        fontweight="bold",
        fontsize=16,
        y=0.98,
    )
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] Publication plot -> {output_path}")


# ============================================================================
# 6. Main Benchmark Runner
# ============================================================================

def run_baseline_benchmarks(
    data_dir: Path | None = None,
    checkpoint_path: Path | None = None,
    output_dir: Path | None = None,
    device_str: str = "auto",
    dry_run: bool = False,
    epochs: int = 10,
    batch_size: int = 256,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Executes complete baseline benchmarking pipeline.
    """
    # 1. Device configuration
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # 2. Paths
    if data_dir is None:
        data_candidates = [
            ROOT / "ml" / "data",
            ROOT / "data",
            Path("ml/data"),
        ]
        data_dir = next((d for d in data_candidates if (d / "windows.npy").exists()), None)
        if data_dir is None:
            raise FileNotFoundError("Data directory containing windows.npy not found.")
    else:
        data_dir = Path(data_dir)

    if output_dir is None:
        output_dir = ROOT / "ml" / "experiments" / "outputs"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is None:
        ckpt_candidates = [
            ROOT / "ml" / "checkpoints" / "forecaster_best.pt",
            ROOT / "checkpoints" / "forecaster_best.pt",
            Path("ml/checkpoints/forecaster_best.pt"),
        ]
        checkpoint_path = next((p for p in ckpt_candidates if p.exists()), None)

    print("\n" + "=" * 80)
    print("  LONG-COVID DIGITAL PHENOTYPING: BASELINE BENCHMARKING SUITE")
    print("=" * 80)
    print(f"  Device      : {device}")
    print(f"  Data path   : {data_dir}")
    print(f"  Output path : {output_dir}")
    print(f"  Checkpoint  : {checkpoint_path}")
    print(f"  Dry Run     : {dry_run} ({'100 stratified samples, 1 epoch' if dry_run else 'Full prospective splits'})")
    print(f"  Epochs      : {1 if dry_run else epochs}")
    print(f"  Batch Size  : {32 if dry_run else batch_size}")
    print("=" * 80 + "\n")

    # 3. Load prospective datasets & splits
    print("Loading physiological time-series windows and multi-horizon PEM labels...")
    windows = np.load(str(data_dir / "windows.npy"))
    labels = np.load(str(data_dir / "labels.npy"))

    n_total = len(windows)
    train_ratio, val_ratio, test_ratio = 0.70, 0.15, 0.15
    train_end = int(n_total * train_ratio)
    val_end = train_end + int(n_total * val_ratio)

    w_train, y_train = windows[:train_end], labels[:train_end]
    w_val, y_val = windows[train_end:val_end], labels[train_end:val_end]
    w_test, y_test = windows[val_end:], labels[val_end:]

    if dry_run:
        # Stratified sampling in dry-run mode so 100 samples contain both positive & negative instances
        def sample_stratified(w: np.ndarray, y: np.ndarray, n_target: int) -> Tuple[np.ndarray, np.ndarray]:
            pos_idx = np.where(y[:, 1] == 1)[0]
            neg_idx = np.where(y[:, 1] == 0)[0]
            n_pos = min(len(pos_idx), max(1, int(n_target * 0.3)))
            n_neg = n_target - n_pos
            rng = np.random.RandomState(42)
            sel_pos = rng.choice(pos_idx, n_pos, replace=False) if len(pos_idx) > 0 else np.array([], dtype=int)
            sel_neg = rng.choice(neg_idx, n_neg, replace=False) if len(neg_idx) > 0 else np.array([], dtype=int)
            sel = np.sort(np.concatenate([sel_pos, sel_neg]))
            return w[sel], y[sel]

        w_train, y_train = sample_stratified(w_train, y_train, 70)
        w_val, y_val = sample_stratified(w_val, y_val, 15)
        w_test, y_test = sample_stratified(w_test, y_test, 15)
        epochs = 1
        batch_size = 32

    print(f"  Train windows : {len(w_train):,}")
    print(f"  Val windows   : {len(w_val):,}")
    print(f"  Test windows  : {len(w_test):,}")
    print(f"  Window shape  : {windows.shape[1:]} (Steps x Channels)")
    print(f"  Target shape  : {labels.shape[1:]} ([12h, 24h, 48h])")

    # 4. Extract Tabular Features for Linear/Tree baselines
    print("\nExtracting summary statistics & temporal aggregates for tabular models...")
    X_train_tab = extract_tabular_features(w_train)
    X_val_tab = extract_tabular_features(w_val)
    X_test_tab = extract_tabular_features(w_test)
    print(f"  Extracted tabular feature dimension: {X_train_tab.shape[1]} features per window.")

    # 5. Create PyTorch DataLoaders
    in_channels = windows.shape[2]
    train_tensor_ds = TensorDataset(torch.from_numpy(w_train).float(), torch.from_numpy(y_train).float())
    val_tensor_ds = TensorDataset(torch.from_numpy(w_val).float(), torch.from_numpy(y_val).float())
    test_tensor_ds = TensorDataset(torch.from_numpy(w_test).float(), torch.from_numpy(y_test).float())

    train_loader = DataLoader(train_tensor_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_tensor_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_tensor_ds, batch_size=batch_size, shuffle=False)

    results_all: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------------
    # Baseline 1: Logistic Regression
    # ------------------------------------------------------------------------
    print("\n[1/7] Training & Evaluating Baseline: Logistic Regression...")
    y_pred_lr, t_train_lr, t_infer_lr, lat_lr = run_logistic_regression(
        X_train_tab, y_train, X_test_tab, dry_run=dry_run
    )
    metrics_lr = compute_metrics_per_horizon(y_test, y_pred_lr)
    results_all["Logistic Regression"] = {
        "metrics": metrics_lr,
        "train_time_sec": round(t_train_lr, 4),
        "total_infer_time_sec": round(t_infer_lr, 4),
        "inference_latency_ms": round(lat_lr, 4),
        "type": "Tabular Linear",
    }
    print(f"  -> AUROC 24h: {metrics_lr['24h']['auroc']:.4f} | PR-AUC 24h: {metrics_lr['24h']['pr_auc']:.4f} | Latency: {lat_lr:.3f} ms/sample")

    # ------------------------------------------------------------------------
    # Baseline 2: Random Forest
    # ------------------------------------------------------------------------
    print("\n[2/7] Training & Evaluating Baseline: Random Forest...")
    y_pred_rf, t_train_rf, t_infer_rf, lat_rf = run_random_forest(
        X_train_tab, y_train, X_test_tab, dry_run=dry_run
    )
    metrics_rf = compute_metrics_per_horizon(y_test, y_pred_rf)
    results_all["Random Forest"] = {
        "metrics": metrics_rf,
        "train_time_sec": round(t_train_rf, 4),
        "total_infer_time_sec": round(t_infer_rf, 4),
        "inference_latency_ms": round(lat_rf, 4),
        "type": "Tabular Ensemble",
    }
    print(f"  -> AUROC 24h: {metrics_rf['24h']['auroc']:.4f} | PR-AUC 24h: {metrics_rf['24h']['pr_auc']:.4f} | Latency: {lat_rf:.3f} ms/sample")

    # ------------------------------------------------------------------------
    # Baseline 3: XGBoost
    # ------------------------------------------------------------------------
    print("\n[3/7] Training & Evaluating Baseline: XGBoost...")
    y_pred_xgb, t_train_xgb, t_infer_xgb, lat_xgb = run_xgboost(
        X_train_tab, y_train, X_test_tab, dry_run=dry_run
    )
    metrics_xgb = compute_metrics_per_horizon(y_test, y_pred_xgb)
    results_all["XGBoost"] = {
        "metrics": metrics_xgb,
        "train_time_sec": round(t_train_xgb, 4),
        "total_infer_time_sec": round(t_infer_xgb, 4),
        "inference_latency_ms": round(lat_xgb, 4),
        "type": "Tabular Gradient Boosting",
    }
    print(f"  -> AUROC 24h: {metrics_xgb['24h']['auroc']:.4f} | PR-AUC 24h: {metrics_xgb['24h']['pr_auc']:.4f} | Latency: {lat_xgb:.3f} ms/sample")

    # ------------------------------------------------------------------------
    # Baseline 4: 1D-CNN (Temporal Convolutions)
    # ------------------------------------------------------------------------
    print("\n[4/7] Training & Evaluating Baseline: 1D-CNN (Multi-Channel Convolutions)...")
    cnn_model = BaselineCNN1D(in_channels=in_channels, num_classes=3)
    trained_cnn, t_train_cnn = train_deep_learning_model(
        cnn_model, train_loader, val_loader, device=device, epochs=epochs, lr=1e-3
    )
    y_pred_cnn, t_infer_cnn, lat_cnn = evaluate_torch_inference(trained_cnn, test_loader, device=device)
    metrics_cnn = compute_metrics_per_horizon(y_test, y_pred_cnn)
    results_all["1D-CNN"] = {
        "metrics": metrics_cnn,
        "train_time_sec": round(t_train_cnn, 4),
        "total_infer_time_sec": round(t_infer_cnn, 4),
        "inference_latency_ms": round(lat_cnn, 4),
        "type": "Deep Learning (Temporal Convolutions)",
    }
    print(f"  -> AUROC 24h: {metrics_cnn['24h']['auroc']:.4f} | PR-AUC 24h: {metrics_cnn['24h']['pr_auc']:.4f} | Latency: {lat_cnn:.3f} ms/sample")

    # ------------------------------------------------------------------------
    # Baseline 5: LSTM (Multi-Channel Recurrent)
    # ------------------------------------------------------------------------
    print("\n[5/7] Training & Evaluating Baseline: LSTM (Multi-Channel Recurrent)...")
    lstm_model = BaselineRNN(in_channels=in_channels, hidden_size=64, num_layers=2, rnn_type="lstm", bidirectional=True, num_classes=3)
    trained_lstm, t_train_lstm = train_deep_learning_model(
        lstm_model, train_loader, val_loader, device=device, epochs=epochs, lr=1e-3
    )
    y_pred_lstm, t_infer_lstm, lat_lstm = evaluate_torch_inference(trained_lstm, test_loader, device=device)
    metrics_lstm = compute_metrics_per_horizon(y_test, y_pred_lstm)
    results_all["LSTM"] = {
        "metrics": metrics_lstm,
        "train_time_sec": round(t_train_lstm, 4),
        "total_infer_time_sec": round(t_infer_lstm, 4),
        "inference_latency_ms": round(lat_lstm, 4),
        "type": "Deep Learning (Recurrent)",
    }
    print(f"  -> AUROC 24h: {metrics_lstm['24h']['auroc']:.4f} | PR-AUC 24h: {metrics_lstm['24h']['pr_auc']:.4f} | Latency: {lat_lstm:.3f} ms/sample")

    # ------------------------------------------------------------------------
    # Baseline 6: GRU (Multi-Channel Recurrent)
    # ------------------------------------------------------------------------
    print("\n[6/7] Training & Evaluating Baseline: GRU (Multi-Channel Recurrent)...")
    gru_model = BaselineRNN(in_channels=in_channels, hidden_size=64, num_layers=2, rnn_type="gru", bidirectional=True, num_classes=3)
    trained_gru, t_train_gru = train_deep_learning_model(
        gru_model, train_loader, val_loader, device=device, epochs=epochs, lr=1e-3
    )
    y_pred_gru, t_infer_gru, lat_gru = evaluate_torch_inference(trained_gru, test_loader, device=device)
    metrics_gru = compute_metrics_per_horizon(y_test, y_pred_gru)
    results_all["GRU"] = {
        "metrics": metrics_gru,
        "train_time_sec": round(t_train_gru, 4),
        "total_infer_time_sec": round(t_infer_gru, 4),
        "inference_latency_ms": round(lat_gru, 4),
        "type": "Deep Learning (Recurrent)",
    }
    print(f"  -> AUROC 24h: {metrics_gru['24h']['auroc']:.4f} | PR-AUC 24h: {metrics_gru['24h']['pr_auc']:.4f} | Latency: {lat_gru:.3f} ms/sample")

    # ------------------------------------------------------------------------
    # Benchmark Target: PatchTST Foundation Forecaster
    # ------------------------------------------------------------------------
    print("\n[7/7] Evaluating Primary Architecture: PatchTST Foundation Model...")
    backbone = PatchTSTMAE(
        patch_size=12,
        d_model=128,
        n_heads=8,
        n_encoder_layers=6,
        n_decoder_layers=2,
        dropout=0.0,
        mask_ratio=0.75,
    )
    patchtst_model = PEMForecaster(backbone).to(device)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        print(f"  Loading trained checkpoint weights from {checkpoint_path}...")
        ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        patchtst_model.load_state_dict(state_dict, strict=False)
    else:
        print("  Notice: No checkpoint on disk. Evaluating active model initialization.")

    y_pred_ptst, t_infer_ptst, lat_ptst = evaluate_torch_inference(patchtst_model, test_loader, device=device)
    metrics_ptst = compute_metrics_per_horizon(y_test, y_pred_ptst)
    results_all["PatchTST (Ours)"] = {
        "metrics": metrics_ptst,
        "train_time_sec": 0.0,  # Pretrained
        "total_infer_time_sec": round(t_infer_ptst, 4),
        "inference_latency_ms": round(lat_ptst, 4),
        "type": "Self-Supervised Foundation Model",
    }
    print(f"  -> AUROC 24h: {metrics_ptst['24h']['auroc']:.4f} | PR-AUC 24h: {metrics_ptst['24h']['pr_auc']:.4f} | Latency: {lat_ptst:.3f} ms/sample")

    # ------------------------------------------------------------------------
    # Build Consolidated CSV & JSON Results
    # ------------------------------------------------------------------------
    csv_records = []
    for m_name, m_data in results_all.items():
        for h_name in HORIZON_NAMES + ["macro_avg"]:
            h_metrics = m_data["metrics"][h_name]
            csv_records.append({
                "Model": m_name,
                "Model_Type": m_data["type"],
                "Horizon": h_name,
                "AUROC": h_metrics["auroc"],
                "PR_AUC": h_metrics["pr_auc"],
                "Brier_Score": h_metrics["brier_score"],
                "Train_Time_Sec": m_data["train_time_sec"],
                "Total_Infer_Time_Sec": m_data["total_infer_time_sec"],
                "Inference_Latency_ms_per_sample": m_data["inference_latency_ms"],
            })

    results_df = pd.DataFrame(csv_records)
    csv_path = output_dir / "baseline_comparison.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\n  [Saved] Benchmark summary table -> {csv_path}")

    json_path = output_dir / "baseline_comparison.json"
    full_json_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "dry_run": dry_run,
        "dataset_split": {
            "n_train": len(w_train),
            "n_val": len(w_val),
            "n_test": len(w_test),
        },
        "models": results_all,
    }
    with open(json_path, "w") as f:
        json.dump(full_json_payload, f, indent=2)
    print(f"  [Saved] Benchmark JSON payload -> {json_path}")

    # Generate Publication Figure
    plot_path = output_dir / "baselines_comparison_plot.png"
    generate_publication_comparison_plot(results_all, plot_path)

    # Render Terminal Summary Table
    print("\n" + "=" * 96)
    print(f"{'MODEL':<20} | {'TYPE':<28} | {'AUROC (24h)':<12} | {'PR-AUC (24h)':<12} | {'LATENCY (ms)':<12}")
    print("-" * 96)
    for m_name, m_data in results_all.items():
        auroc_24 = m_data["metrics"]["24h"]["auroc"]
        prauc_24 = m_data["metrics"]["24h"]["pr_auc"]
        lat = m_data["inference_latency_ms"]
        m_type = m_data["type"][:28]
        print(f"{m_name:<20} | {m_type:<28} | {auroc_24:<12.4f} | {prauc_24:<12.4f} | {lat:<12.3f}")
    print("=" * 96 + "\n")

    return results_df, results_all


def main():
    parser = argparse.ArgumentParser(description="Baseline Benchmarking Suite for Long-COVID PEM Risk Forecasting")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing windows.npy and labels.npy")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to forecaster checkpoint .pt")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save comparison CSV, JSON, and plots")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use ('cuda' or 'cpu')")
    parser.add_argument("--dry-run", action="store_true", help="Execute rapid dry-run on 100 samples and 1 epoch")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs to train deep learning baselines")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for deep learning models")
    args = parser.parse_args()

    run_baseline_benchmarks(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        device_str=args.device,
        dry_run=args.dry_run,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
