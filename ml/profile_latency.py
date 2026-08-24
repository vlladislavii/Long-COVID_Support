"""
Hardware & Scalability Profiling Script for Long-COVID Digital Phenotyping Platform.
(profile_latency.py)

Measures:
  1. Exact millisecond latency (Mean, Median, Std, Min, Max, P90, P95, P99)
  2. Component-by-component latency breakdown:
     - Preprocessing & window assembly
     - Patch Embedding
     - Transformer Encoder Backbone
     - Prediction Head
     - Monte Carlo Dropout (N=50 stochastic forward passes, vectorized)
     - Explainability (Perturbation SHAP attributions)
  3. Batch Throughput Scaling (Inferences/second across batch sizes 1 to 256)
  4. Memory & RAM Usage:
     - Baseline process RAM (RSS)
     - Loaded model memory footprint
     - Peak RAM during single & batch inference
     - Memory allocations tracked via tracemalloc
     - GPU VRAM metrics (if CUDA available)
  5. Model Size & Complexity:
     - Total / Trainable / Frozen parameters
     - Model parameter size in MB
     - Checkpoint file size on disk
  6. Edge & Mobile Feasibility Analysis:
     - On-device CPU budget evaluation (<50ms target)
     - Memory budget compliance (<50MB overhead)
     - Estimated energy consumption per inference (mJ)

Exports:
  - Formatted terminal report
  - JSON benchmark results (latency_ram_profiling_results.json)
  - CSV benchmark summary (latency_ram_summary.csv)
  - Publication-grade plots saved to ml/evaluation/plots/
"""

import os
import sys
import gc
import time
import json
import tracemalloc
import argparse
from pathlib import Path
import psutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "ml" else Path(__file__).resolve().parents[0]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ML_DIR = ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from ml.models.patch_tst import PatchTSTMAE
from ml.models.forecaster import PEMForecaster


def get_process_ram_mb() -> float:
    """Returns current process Resident Set Size (RSS) in Megabytes."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def measure_model_parameters(model: nn.Module) -> dict:
    """Computes exact parameter counts and memory footprint."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_model_mb = (param_bytes + buffer_bytes) / (1024 * 1024)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
        "param_memory_mb": round(param_bytes / (1024 * 1024), 3),
        "buffer_memory_mb": round(buffer_bytes / (1024 * 1024), 3),
        "total_model_memory_mb": round(total_model_mb, 3),
    }


def profile_single_inference_latency(
    model: nn.Module,
    device: torch.device,
    input_shape: tuple = (1, 288, 11),
    warmup_runs: int = 20,
    benchmark_runs: int = 150,
) -> tuple[dict, np.ndarray]:
    """
    Measures high-precision single-sample inference latency using time.perf_counter_ns().
    """
    dummy_input = torch.randn(*input_shape, device=device)
    model.eval()

    # Warmup runs to eliminate JIT compilation / CPU caching artifacts
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()

    # Benchmark runs
    latencies_ms = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            t_start = time.perf_counter_ns()
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_end = time.perf_counter_ns()
            latencies_ms.append((t_end - t_start) / 1e6)

    lat_arr = np.array(latencies_ms)
    stats = {
        "mean_ms": float(np.mean(lat_arr)),
        "median_ms": float(np.median(lat_arr)),
        "std_ms": float(np.std(lat_arr)),
        "min_ms": float(np.min(lat_arr)),
        "max_ms": float(np.max(lat_arr)),
        "p90_ms": float(np.percentile(lat_arr, 90)),
        "p95_ms": float(np.percentile(lat_arr, 95)),
        "p99_ms": float(np.percentile(lat_arr, 99)),
        "benchmark_runs": benchmark_runs,
    }
    return stats, lat_arr


def profile_component_breakdown(
    model: nn.Module,
    device: torch.device,
    input_shape: tuple = (1, 288, 11),
    n_runs: int = 50,
) -> dict:
    """
    Measures granular millisecond latency for each pipeline component:
      1. Preprocessing / Tensor formatting
      2. Patch Embedding
      3. Positional Encoding + Transformer Encoder
      4. Mean Pooling + Classification Head
      5. Vectorized MC Dropout (50 passes)
      6. Perturbation SHAP Attributions (11 channels)
    """
    model.eval()
    dummy_np = np.random.randn(*input_shape).astype(np.float32)

    # 1. Preprocessing latency
    prep_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        x_tensor = torch.from_numpy(dummy_np).to(device)
        t1 = time.perf_counter_ns()
        prep_times.append((t1 - t0) / 1e6)

    x_tensor = torch.from_numpy(dummy_np).to(device)

    # 2. Patch Embedding latency
    patch_times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter_ns()
            emb, _, _ = model.backbone.patch_embedding(x_tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            patch_times.append((t1 - t0) / 1e6)

    # 3. Transformer Encoder latency
    emb, _, (B, C, N) = model.backbone.patch_embedding(x_tensor)
    enc_times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter_ns()
            encoded = model.backbone.encoder(emb)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            enc_times.append((t1 - t0) / 1e6)

    # 4. Classification Head latency
    encoded = model.backbone.encode(x_tensor)
    pooled = encoded.mean(dim=(1, 2))
    head_times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter_ns()
            logits = model.head(pooled)
            probs = torch.sigmoid(logits)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            head_times.append((t1 - t0) / 1e6)

    # 5. Vectorized MC Dropout (50 stochastic passes)
    mc_times = []
    passes = 50
    x_batched = x_tensor.repeat(passes, 1, 1)
    model.train()  # activate dropout
    mc_runs = min(10, n_runs)
    with torch.no_grad():
        for _ in range(mc_runs):
            t0 = time.perf_counter_ns()
            mc_logits = model(x_batched)
            mc_probs = torch.sigmoid(mc_logits)
            mean_risk = mc_probs.mean(dim=0)
            std_risk = mc_probs.std(dim=0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            mc_times.append((t1 - t0) / 1e6)
    model.eval()

    # 6. Perturbation Feature Attribution (11 channels)
    shap_times = []
    shap_runs = min(10, max(5, n_runs // 5))
    with torch.no_grad():
        for _ in range(shap_runs):
            t0 = time.perf_counter_ns()
            base_out = model(x_tensor)[0, 1].item()
            for c in range(input_shape[2]):
                x_mod = x_tensor.clone()
                x_mod[:, :, c] = 0.0
                _ = model(x_mod)[0, 1].item()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            shap_times.append((t1 - t0) / 1e6)

    breakdown = {
        "preprocessing_ms": float(np.mean(prep_times)),
        "patch_embedding_ms": float(np.mean(patch_times)),
        "transformer_encoder_ms": float(np.mean(enc_times)),
        "classification_head_ms": float(np.mean(head_times)),
        "mc_dropout_50pass_ms": float(np.mean(mc_times)),
        "feature_attribution_shap_ms": float(np.mean(shap_times)),
    }
    return breakdown


def profile_batch_throughput(
    model: nn.Module,
    device: torch.device,
    batch_sizes: list[int] = [1, 2, 4, 8, 16, 32, 64, 128],
    n_repetitions: int = 15,
) -> pd.DataFrame:
    """
    Profiles latency and throughput scaling across various batch sizes.
    """
    model.eval()
    results = []

    for bs in batch_sizes:
        x = torch.randn(bs, 288, 11, device=device)
        # Warmup
        with torch.no_grad():
            for _ in range(2):
                _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()

        times = []
        actual_reps = min(n_repetitions, 10 if bs <= 16 else 4)
        with torch.no_grad():
            for _ in range(actual_reps):
                t0 = time.perf_counter_ns()
                _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter_ns()
                times.append((t1 - t0) / 1e6)

        avg_latency_ms = float(np.mean(times))
        inferences_per_sec = float((bs / (avg_latency_ms / 1000.0)))
        latency_per_sample_ms = float(avg_latency_ms / bs)

        results.append({
            "Batch_Size": bs,
            "Batch_Latency_ms": round(avg_latency_ms, 2),
            "Latency_Per_Sample_ms": round(latency_per_sample_ms, 3),
            "Throughput_Samples_Per_Sec": round(inferences_per_sec, 1),
        })

    return pd.DataFrame(results)


def profile_memory_lifecycle(
    model_fn,
    device: torch.device,
) -> dict:
    """
    Tracks process RSS RAM and heap allocations across model lifecycle stages:
      Stage 1: Clean baseline
      Stage 2: Model loaded into memory
      Stage 3: Single inference execution
      Stage 4: Batch-64 inference execution
      Stage 5: 50-pass MC Dropout execution
    """
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tracemalloc.start()
    ram_base = get_process_ram_mb()

    # Load model
    model = model_fn().to(device)
    model.eval()
    ram_loaded = get_process_ram_mb()

    # Single inference
    x_single = torch.randn(1, 288, 11, device=device)
    with torch.no_grad():
        _ = model(x_single)
    ram_single = get_process_ram_mb()

    # Batch 64 inference
    x_batch = torch.randn(64, 288, 11, device=device)
    with torch.no_grad():
        _ = model(x_batch)
    ram_batch = get_process_ram_mb()

    # MC Dropout (50 passes)
    x_mc = x_single.repeat(50, 1, 1)
    model.train()
    with torch.no_grad():
        _ = model(x_mc)
    ram_mc = get_process_ram_mb()
    model.eval()

    current_alloc, peak_alloc = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cuda_metrics = {}
    if device.type == "cuda":
        cuda_metrics = {
            "cuda_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
            "cuda_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
        }

    return {
        "ram_baseline_mb": round(ram_base, 2),
        "ram_model_loaded_mb": round(ram_loaded, 2),
        "ram_single_inference_mb": round(ram_single, 2),
        "ram_batch64_inference_mb": round(ram_batch, 2),
        "ram_mcdropout_mb": round(ram_mc, 2),
        "ram_model_overhead_mb": round(ram_loaded - ram_base, 2),
        "peak_heap_traced_mb": round(peak_alloc / (1024 * 1024), 2),
        **cuda_metrics,
    }


def evaluate_edge_feasibility(
    single_latency_ms: float,
    ram_overhead_mb: float,
    model_param_mb: float,
) -> dict:
    """
    Evaluates model against edge/mobile device deployment constraints:
      - Max latency budget: 50 ms (real-time interactive threshold)
      - Max RAM budget: 50 MB
      - Max model binary size: 20 MB
      - Estimated energy per inference based on 1.5W mobile CPU TDP
    """
    latency_compliant = single_latency_ms <= 50.0
    ram_compliant = ram_overhead_mb <= 50.0
    size_compliant = model_param_mb <= 20.0

    # Energy estimate: Energy (Joules) = Power (Watts) * Time (Seconds)
    # Typical mobile SoC CPU core under active ML load ≈ 1.2W
    est_energy_joules = 1.2 * (single_latency_ms / 1000.0)
    est_energy_mj = est_energy_joules * 1000.0
    # Battery drain for 24 daily inferences on a 3000mAh (11.1 Wh) smartphone battery
    daily_energy_mwh = (est_energy_joules * 24) / 3.6

    return {
        "target_latency_budget_ms": 50.0,
        "measured_latency_ms": round(single_latency_ms, 2),
        "latency_budget_met": latency_compliant,
        "target_ram_budget_mb": 50.0,
        "measured_ram_overhead_mb": round(ram_overhead_mb, 2),
        "ram_budget_met": ram_compliant,
        "target_model_size_mb": 20.0,
        "measured_model_size_mb": round(model_param_mb, 2),
        "model_size_budget_met": size_compliant,
        "edge_ready": (latency_compliant and ram_compliant and size_compliant),
        "estimated_energy_per_inference_mj": round(est_energy_mj, 3),
        "estimated_daily_battery_impact_mwh": round(daily_energy_mwh, 4),
    }


# ============================================================================
# Plotting Utilities
# ============================================================================

def plot_profiling_figures(
    single_lat_stats: dict,
    lat_array: np.ndarray,
    breakdown: dict,
    batch_df: pd.DataFrame,
    memory_info: dict,
    output_dir: Path,
) -> None:
    """Generates a comprehensive suite of hardware profiling charts."""

    # 1. Latency Breakdown Bar Chart
    plt.figure(figsize=(9, 5), dpi=300)
    components = [
        ("Preprocessing", breakdown["preprocessing_ms"]),
        ("Patch Embedding", breakdown["patch_embedding_ms"]),
        ("Transformer Backbone", breakdown["transformer_encoder_ms"]),
        ("Prediction Head", breakdown["classification_head_ms"]),
        ("MC Dropout (50-Pass)", breakdown["mc_dropout_50pass_ms"]),
        ("SHAP Attributions", breakdown["feature_attribution_shap_ms"]),
    ]
    names = [c[0] for c in components]
    times = [c[1] for c in components]
    colors = ["#4c78a8", "#72b7b2", "#54a24b", "#eeca3b", "#f58518", "#e45756"]

    bars = plt.barh(names, times, color=colors, edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, times):
        plt.text(bar.get_width() + max(times) * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f} ms",
                 va="center", fontsize=10, fontweight="bold")

    plt.xlabel("Execution Time (ms)", fontsize=11, fontweight="bold")
    plt.title("Pipeline Latency Breakdown per Component", fontsize=13, fontweight="bold")
    plt.xlim(0, max(times) * 1.25)
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_dir / "latency_breakdown.png", bbox_inches="tight")
    plt.close()

    # 2. Single-Inference Latency Distribution Histogram & Percentiles
    plt.figure(figsize=(8, 5), dpi=300)
    plt.hist(lat_array, bins=25, color="#1f77b4", edgecolor="black", alpha=0.75, density=True)
    plt.axvline(single_lat_stats["median_ms"], color="#2ca02c", linestyle="-", linewidth=2, label=f"Median: {single_lat_stats['median_ms']:.2f} ms")
    plt.axvline(single_lat_stats["p95_ms"], color="#ff7f0e", linestyle="--", linewidth=2, label=f"P95: {single_lat_stats['p95_ms']:.2f} ms")
    plt.axvline(single_lat_stats["p99_ms"], color="#d62728", linestyle=":", linewidth=2, label=f"P99: {single_lat_stats['p99_ms']:.2f} ms")
    plt.xlabel("Inference Latency (ms)", fontsize=11, fontweight="bold")
    plt.ylabel("Density", fontsize=11, fontweight="bold")
    plt.title("Single-Sample Inference Latency Distribution", fontsize=13, fontweight="bold")
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_dir / "latency_distribution.png", bbox_inches="tight")
    plt.close()

    # 3. Throughput & Latency Scaling vs Batch Size
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)
    ax2 = ax1.twinx()

    p1 = ax1.plot(batch_df["Batch_Size"], batch_df["Throughput_Samples_Per_Sec"], "o-", color="#1f77b4", linewidth=2.2, label="Throughput (Samples/sec)")
    p2 = ax2.plot(batch_df["Batch_Size"], batch_df["Latency_Per_Sample_ms"], "s--", color="#e45756", linewidth=2.0, label="Latency per Sample (ms)")

    ax1.set_xlabel("Batch Size", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Throughput (Inferences / sec)", fontsize=11, fontweight="bold", color="#1f77b4")
    ax2.set_ylabel("Per-Sample Latency (ms)", fontsize=11, fontweight="bold", color="#e45756")
    ax1.set_title("Throughput & Latency Scaling vs. Batch Size", fontsize=13, fontweight="bold")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(batch_df["Batch_Size"])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Combined legend
    lines = p1 + p2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_dir / "throughput_scaling.png", bbox_inches="tight")
    plt.close()

    # 4. RAM Usage across Lifecycle Stages
    plt.figure(figsize=(8, 5), dpi=300)
    stages = ["Baseline Process", "Model Loaded", "Single Inf", "Batch-64 Inf", "50-Pass MC Dropout"]
    ram_vals = [
        memory_info["ram_baseline_mb"],
        memory_info["ram_model_loaded_mb"],
        memory_info["ram_single_inference_mb"],
        memory_info["ram_batch64_inference_mb"],
        memory_info["ram_mcdropout_mb"],
    ]
    bars = plt.bar(stages, ram_vals, color="#3b6790", edgecolor="black", linewidth=0.8, width=0.55)
    for bar, val in zip(bars, ram_vals):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{val:.1f} MB",
                 ha="center", fontsize=9, fontweight="bold")

    plt.ylabel("Process RSS RAM (MB)", fontsize=11, fontweight="bold")
    plt.title("Memory Footprint Across Inference Lifecycle", fontsize=13, fontweight="bold")
    plt.ylim(0, max(ram_vals) * 1.25)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.xticks(rotation=15, ha="right", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "ram_usage_profile.png", bbox_inches="tight")
    plt.close()


# ============================================================================
# Main Profiling Orchestrator
# ============================================================================

def run_profiling(
    checkpoint_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    device_str: str = "auto",
    benchmark_runs: int = 150,
) -> dict:
    """
    Executes full hardware, latency, RAM, and edge feasibility profiling.
    """
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if output_dir is None:
        output_dir = ROOT / "ml" / "evaluation" / "plots"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  Hardware & Scalability Profiler -- Long-COVID Platform")
    print("=" * 70)
    print(f"  Target Device       : {device}")
    print(f"  CPU Logical Cores   : {psutil.cpu_count(logical=True)}")
    print(f"  CPU Physical Cores  : {psutil.cpu_count(logical=False)}")
    print(f"  System Total RAM    : {psutil.virtual_memory().total / (1024**3):.1f} GB")
    print(f"  Benchmark Runs      : {benchmark_runs}")

    # Step 1: Instantiate model
    def _create_model():
        backbone = PatchTSTMAE(
            patch_size=12,
            d_model=128,
            n_heads=8,
            n_encoder_layers=6,
            n_decoder_layers=2,
            dropout=0.3,
            mask_ratio=0.75,
        )
        return PEMForecaster(backbone, n_frozen_layers=4)

    model = _create_model().to(device)

    # Checkpoint size
    ckpt_file_size_mb = 0.0
    if checkpoint_path is None:
        cand = [
            ROOT / "ml" / "checkpoints" / "forecaster_best.pt",
            ROOT / "checkpoints" / "forecaster_best.pt",
            Path("ml/checkpoints/forecaster_best.pt"),
        ]
        checkpoint_path = next((p for p in cand if p.exists()), None)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt_file_size_mb = round(Path(checkpoint_path).stat().st_size / (1024 * 1024), 2)
        try:
            ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state, strict=False)
            print(f"  Loaded checkpoint from {checkpoint_path} ({ckpt_file_size_mb} MB)")
        except Exception as e:
            print(f"  Checkpoint loading warning: {e}")
    else:
        print("  Notice: Benchmarking initialized architecture weights.")

    # Step 2: Parameter count & model size
    param_info = measure_model_parameters(model)
    param_info["checkpoint_file_size_mb"] = ckpt_file_size_mb

    # Step 3: Single-inference latency
    print("\nMeasuring single-sample latency distribution...")
    single_lat_stats, lat_array = profile_single_inference_latency(
        model, device, warmup_runs=20, benchmark_runs=benchmark_runs
    )

    # Step 4: Component latency breakdown
    print("Measuring component latency breakdown...")
    breakdown = profile_component_breakdown(model, device)

    # Step 5: Batch throughput scaling
    print("Benchmarking batch size throughput scaling...")
    batch_df = profile_batch_throughput(model, device)

    # Step 6: Memory lifecycle profiling
    print("Profiling RAM and memory allocations...")
    memory_info = profile_memory_lifecycle(_create_model, device)

    # Step 7: Edge feasibility analysis
    edge_analysis = evaluate_edge_feasibility(
        single_latency_ms=single_lat_stats["mean_ms"],
        ram_overhead_mb=memory_info["ram_model_overhead_mb"],
        model_param_mb=param_info["total_model_memory_mb"],
    )

    # Step 8: Terminal Summary
    print("\n" + "=" * 70)
    print("                 BENCHMARK RESULTS SUMMARY")
    print("=" * 70)
    print(f"  Model Parameters     : {param_info['total_parameters']:,} (Trainable: {param_info['trainable_parameters']:,})")
    print(f"  Model Memory (In-RAM): {param_info['total_model_memory_mb']:.2f} MB")
    print(f"  Single Inference Lat : {single_lat_stats['mean_ms']:.2f} ms +/- {single_lat_stats['std_ms']:.2f} ms")
    print(f"  Median / P95 Latency : {single_lat_stats['median_ms']:.2f} ms / {single_lat_stats['p95_ms']:.2f} ms")
    print(f"  50-Pass MC Dropout   : {breakdown['mc_dropout_50pass_ms']:.2f} ms")
    print(f"  SHAP Attribution     : {breakdown['feature_attribution_shap_ms']:.2f} ms")
    print(f"  Process RAM Overhead : {memory_info['ram_model_overhead_mb']:.2f} MB")
    print(f"  Peak Traced Heap     : {memory_info['peak_heap_traced_mb']:.2f} MB")
    print(f"  Peak Batch-128 Tput  : {batch_df['Throughput_Samples_Per_Sec'].max():.1f} inferences/sec")
    print(f"  Edge Deployment Ready: {'[PASS] YES (Compliant)' if edge_analysis['edge_ready'] else '[FAIL] NO (Exceeds budget)'}")
    print(f"  Est. Energy per Inf  : {edge_analysis['estimated_energy_per_inference_mj']:.3f} mJ")
    print("=" * 70)

    # Step 9: Render & Save Visualizations
    print("\nGenerating hardware profiling plots...")
    plot_profiling_figures(single_lat_stats, lat_array, breakdown, batch_df, memory_info, output_dir)
    print(f"  [Saved] Plots saved to -> {output_dir}")

    # Step 10: Export JSON & CSV
    full_report = {
        "device": str(device),
        "cpu_info": {
            "logical_cores": psutil.cpu_count(logical=True),
            "physical_cores": psutil.cpu_count(logical=False),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "model_footprint": param_info,
        "single_sample_latency": single_lat_stats,
        "component_breakdown": breakdown,
        "batch_scaling": batch_df.to_dict(orient="records"),
        "memory_lifecycle": memory_info,
        "edge_feasibility": edge_analysis,
    }

    json_path = output_dir / "latency_ram_profiling_results.json"
    with open(json_path, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"  [Saved] JSON profile -> {json_path}")

    csv_path = output_dir / "latency_ram_summary.csv"
    batch_df.to_csv(csv_path, index=False)
    print(f"  [Saved] CSV summary -> {csv_path}")

    print("\nHardware and Scalability Profiling completed successfully!\n")
    return full_report


def main():
    parser = argparse.ArgumentParser(description="Hardware, Latency, and Memory Profiling for Long-COVID")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save plots and JSON/CSV reports")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu, cuda, auto)")
    parser.add_argument("--runs", type=int, default=150, help="Number of benchmark iterations")
    args = parser.parse_args()

    run_profiling(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        device_str=args.device,
        benchmark_runs=args.runs,
    )


if __name__ == "__main__":
    main()
