"""
Hardware & Latency Profiling Suite for Long-COVID PEM Forecaster.

Measures:
  1. Exact per-sample inference latency (Mean, P50, P95, P99 in milliseconds)
  2. Inference Throughput (Samples / second across batch sizes [1, 16, 64, 256])
  3. Memory Footprint (Peak Host RAM in MB & Dedicated GPU VRAM in MB)
  4. Model Size on Disk (MB) & Parameter Count (Trainable vs. Frozen)
  5. CPU vs. GPU Deployment Profiling

Outputs:
  - JSON Profiling Report: ml/experiments/outputs/hardware_profile.json
  - Publication Figures: ml/experiments/outputs/latency_profiling_plot.png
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

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster


def count_parameters(model: nn.Module) -> dict:
    """Counts trainable and non-trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}


def measure_latency_distribution(
    model: nn.Module,
    device: torch.device,
    input_shape: tuple = (1, 288, 11),
    n_warmup: int = 50,
    n_runs: int = 500,
) -> dict:
    """Measures precise millisecond latency distribution for single-sample real-time inference."""
    model.eval()
    dummy_input = torch.randn(*input_shape, device=device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()

    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = model(dummy_input)
                end_event.record()
                torch.cuda.synchronize()
                latencies.append(start_event.elapsed_time(end_event))  # ms
            else:
                t0 = time.perf_counter()
                _ = model(dummy_input)
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1000.0)  # ms

    latencies = np.array(latencies)
    return {
        "mean_ms": round(float(np.mean(latencies)), 4),
        "std_ms": round(float(np.std(latencies)), 4),
        "median_p50_ms": round(float(np.percentile(latencies, 50)), 4),
        "p95_ms": round(float(np.percentile(latencies, 95)), 4),
        "p99_ms": round(float(np.percentile(latencies, 99)), 4),
        "min_ms": round(float(np.min(latencies)), 4),
        "max_ms": round(float(np.max(latencies)), 4),
    }


def measure_throughput_vs_batch(
    model: nn.Module,
    device: torch.device,
    batch_sizes: list = [1, 8, 32, 64, 128, 256],
    n_steps: int = 50,
) -> dict:
    """Measures throughput (samples/sec) across batch sizes."""
    model.eval()
    throughput_results = {}

    for bs in batch_sizes:
        dummy_input = torch.randn(bs, 288, 11, device=device)
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
                if device.type == "cuda":
                    torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_steps):
                _ = model(dummy_input)
                if device.type == "cuda":
                    torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        total_samples = bs * n_steps
        samples_per_sec = total_samples / max(1e-6, elapsed)
        latency_per_sample = (elapsed / total_samples) * 1000.0

        throughput_results[f"batch_{bs}"] = {
            "batch_size": bs,
            "samples_per_sec": round(float(samples_per_sec), 2),
            "latency_ms_per_sample": round(float(latency_per_sample), 4),
        }
    return throughput_results


def run_hardware_profiling(
    checkpoint_path: str = None,
    output_dir: str = None,
):
    print("=" * 85)
    print("HARDWARE & LATENCY SCALABILITY PROFILING SUITE")
    print("=" * 85)

    if output_dir is None:
        output_dir = str(ROOT / "ml" / "experiments" / "outputs")
    os.makedirs(output_dir, exist_ok=True)

    if checkpoint_path is None:
        checkpoint_path = str(ROOT / "ml" / "checkpoints" / "forecaster_best.pt")

    # 1. Model Initialization
    backbone = PatchTSTMAE()
    model = PEMForecaster(backbone, n_frozen_layers=4)
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)

    # Parameter Analysis
    param_counts = count_parameters(model)
    print(f"Model Parameters:")
    print(f"  * Total Parameters:     {param_counts['total']:,}")
    print(f"  * Trainable Parameters: {param_counts['trainable']:,}")
    print(f"  * Frozen Parameters:    {param_counts['frozen']:,}")

    # Model File Size
    model_size_mb = 0.0
    if os.path.exists(checkpoint_path):
        model_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
        print(f"  * Checkpoint Size:      {model_size_mb:.2f} MB")

    profile_data = {
        "parameters": param_counts,
        "checkpoint_size_mb": round(model_size_mb, 2),
        "devices": {},
    }

    # Evaluate on Available Devices
    devices_to_test = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices_to_test.append(torch.device("cuda"))

    for dev in devices_to_test:
        print(f"\n--- Profiling on {dev.type.upper()} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'Host CPU'}) ---")
        model_dev = copy_model_to_device(model, dev)

        # Single Sample Real-Time Latency
        n_runs = 200 if dev.type == "cuda" else 50
        print(f"Measuring single-sample (real-time stream) latency over {n_runs} runs...")
        single_lat = measure_latency_distribution(model_dev, dev, input_shape=(1, 288, 11), n_warmup=10, n_runs=n_runs)
        print(f"  Single-Sample Latency : Mean {single_lat['mean_ms']:.2f} ms | P50 {single_lat['median_p50_ms']:.2f} ms | P95 {single_lat['p95_ms']:.2f} ms | P99 {single_lat['p99_ms']:.2f} ms")

        # Batched Throughput
        batch_sizes = [1, 8, 32, 64, 128, 256] if dev.type == "cuda" else [1, 8, 32]
        n_steps = 20 if dev.type == "cuda" else 5
        print(f"Measuring throughput scaling across batch sizes {batch_sizes}...")
        batch_res = measure_throughput_vs_batch(model_dev, dev, batch_sizes=batch_sizes, n_steps=n_steps)
        for k, v in batch_res.items():
            print(f"  Batch {v['batch_size']:3d}: {v['samples_per_sec']:8.1f} samples/sec ({v['latency_ms_per_sample']:.3f} ms/sample)")

        # VRAM / Memory footprint
        vram_mb = 0.0
        if dev.type == "cuda":
            vram_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
            print(f"  Peak GPU VRAM Allocated: {vram_mb:.2f} MB")

        profile_data["devices"][dev.type] = {
            "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
            "single_sample_latency": single_lat,
            "throughput_by_batch": batch_res,
            "peak_memory_mb": round(vram_mb, 2),
        }

    # Save JSON Report
    json_path = os.path.join(output_dir, "hardware_profile.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(profile_data, f, indent=2)
    print(f"\n[Saved] Hardware profile JSON -> {json_path}")

    # Generate Publication Figure
    plot_path = os.path.join(output_dir, "latency_profiling_plot.png")
    generate_latency_plot(profile_data, plot_path)
    print(f"[Saved] Latency profiling plot -> {plot_path}")
    print("=" * 85)

    return profile_data


def copy_model_to_device(model: nn.Module, device: torch.device) -> nn.Module:
    import copy
    m = copy.deepcopy(model)
    return m.to(device)


def generate_latency_plot(data: dict, output_path: str):
    """Plots latency distribution and throughput scaling curves."""
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # 1. Latency Percentiles
    ax = axes[0]
    devs = list(data["devices"].keys())
    x = np.arange(len(devs))
    width = 0.2

    p50s = [data["devices"][d]["single_sample_latency"]["median_p50_ms"] for d in devs]
    p95s = [data["devices"][d]["single_sample_latency"]["p95_ms"] for d in devs]
    p99s = [data["devices"][d]["single_sample_latency"]["p99_ms"] for d in devs]

    ax.bar(x - width, p50s, width, label="Median (P50)", color="#4e79a7", edgecolor="black")
    ax.bar(x, p95s, width, label="P95 Latency", color="#f28e2b", edgecolor="black")
    ax.bar(x + width, p99s, width, label="P99 Latency", color="#e15759", edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels([d.upper() for d in devs], fontweight="bold", fontsize=11)
    ax.set_ylabel("Inference Latency (Milliseconds)", fontweight="bold")
    ax.set_title("A. Single-Sample Real-Time Latency Distribution", fontweight="bold")
    ax.legend()

    # 2. Throughput Scaling
    ax = axes[1]
    for d in devs:
        batches = [v["batch_size"] for v in data["devices"][d]["throughput_by_batch"].values()]
        throughputs = [v["samples_per_sec"] for v in data["devices"][d]["throughput_by_batch"].values()]
        ax.plot(batches, throughputs, marker="o", linewidth=2.2, label=f"{d.upper()} Throughput")

    ax.set_xlabel("Batch Size", fontweight="bold")
    ax.set_ylabel("Throughput (Samples / Second)", fontweight="bold")
    ax.set_title("B. Throughput Scalability across Batch Sizes", fontweight="bold")
    ax.legend()

    fig.suptitle("PatchTST Hardware Scalability & Latency Profiling", fontweight="bold", fontsize=14, y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Hardware and Latency Profiling")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_hardware_profiling(checkpoint_path=args.checkpoint, output_dir=args.output_dir)
