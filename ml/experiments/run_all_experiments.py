"""
Master Unified Experiment Orchestrator for Long-COVID PEM Forecaster.

Runs all 7 experimental benchmarking suites:
  Task 1: Privacy-Preserving Federated Training (DP-FedAvg with Flower)
  Task 2: 5 Strong Baselines (LR, RF, XGBoost, 1D-CNN, LSTM, GRU vs. PatchTST)
  Task 3: Robustness & Noise Experiments (Sensor dropouts, noise injection, outages)
  Task 4: Statistical Testing (5-seed confidence intervals and standard deviations)
  Task 5: Formal Metrics (ROC curves, PR curves, calibration reliability diagrams)
  Task 6: Hardware/Scalability Profiling (latency, RAM, VRAM, model size)
  Task 7: Hyperparameter Optimization (Optuna Bayesian search)

Usage:
  # Run all benchmarks in dry-run mode (quick verification)
  python ml/experiments/run_all_experiments.py --dry-run

  # Run specific tasks
  python ml/experiments/run_all_experiments.py --tasks 1 2 4 7

  # Run full benchmark suite
  python ml/experiments/run_all_experiments.py --tasks all
"""

import os
import sys
from pathlib import Path
import argparse
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.experiments.evaluate_baselines import run_baseline_benchmarks
from ml.experiments.test_robustness import test_robustness_suite
from ml.experiments.profile_latency import run_hardware_profiling
from ml.experiments.formal_metrics import run_formal_evaluation
from ml.evaluation.statistical_testing import run_statistical_testing
from ml.training.optuna_tune import run_optimization


def run_all(tasks: list, dry_run: bool = False, output_dir: str = None):
    if output_dir is None:
        output_dir = str(ROOT / "ml" / "experiments" / "outputs")
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 90)
    print("  LONG-COVID PEM FORECASTER -- MASTER EXPERIMENT BENCHMARKING SUITE")
    print("=" * 90)
    print(f"  Target Tasks : {tasks}")
    print(f"  Dry Run Mode : {dry_run}")
    print(f"  Outputs Dir  : {output_dir}")
    print("=" * 90 + "\n")

    start_total = time.perf_counter()

    # Task 1: Federated Learning
    if 1 in tasks:
        print("\n>>> [TASK 1/7] Running Privacy-Preserving Federated Training Simulation...")
        from ml.training.federated_sim import main as run_fed
        try:
            # Run federated simulation with Hydra
            import subprocess
            py_exe = sys.executable
            fed_script = str(ROOT / "ml" / "training" / "federated_sim.py")
            n_r = 2 if dry_run else 10
            subprocess.run([py_exe, fed_script, f"federated.n_rounds={n_r}", f"federated.local_epochs=1"], check=True)
            print("  [Done] Task 1 Completed Successfully.")
        except Exception as e:
            print(f"  [Error] Task 1 failed: {e}")

    # Task 2: 5 Strong Baselines
    if 2 in tasks:
        print("\n>>> [TASK 2/7] Running 5 Strong Baselines Benchmark...")
        try:
            run_baseline_benchmarks(
                output_dir=Path(output_dir),
                dry_run=dry_run,
                epochs=1 if dry_run else 8,
                batch_size=64 if dry_run else 256,
            )
            print("  [Done] Task 2 Completed Successfully.")
        except Exception as e:
            print(f"  [Error] Task 2 failed: {e}")

    # Task 3: Robustness & Noise Experiments
    if 3 in tasks:
        print("\n>>> [TASK 3/7] Running Robustness & Sensor Failure Stress Testing...")
        try:
            test_robustness_suite(output_dir=output_dir)
            print("  [Done] Task 3 Completed Successfully.")
        except Exception as e:
            print(f"  [Error] Task 3 failed: {e}")

    # Task 4: Statistical Testing
    if 4 in tasks:
        print("\n>>> [TASK 4/7] Running Multi-Seed Statistical Significance Testing...")
        try:
            seeds = [42, 123] if dry_run else [42, 123, 456, 789, 2026]
            epochs_s = 2 if dry_run else 8
            run_statistical_testing(seeds=seeds, epochs_per_seed=epochs_s)
            print("  [Done] Task 4 Completed Successfully.")
        except Exception as e:
            print(f"  [Error] Task 4 failed: {e}")

    # Task 5: Formal Metrics
    if 5 in tasks:
        print("\n>>> [TASK 5/7] Running Formal Metrics & Calibration Evaluation...")
        try:
            run_formal_evaluation(output_dir=output_dir)
            print("  [Done] Task 5 Completed Successfully.")
        except Exception as e:
            print(f"  [Error] Task 5 failed: {e}")

    # Task 6: Hardware/Scalability Profiling
    if 6 in tasks:
        print("\n>>> [TASK 6/7] Running Hardware & Latency Scalability Profiling...")
        try:
            run_hardware_profiling(output_dir=output_dir)
            print("  [Done] Task 6 Completed Successfully.")
        except Exception as e:
            print(f"  [Error] Task 6 failed: {e}")

    # Task 7: Hyperparameter Optimization
    if 7 in tasks:
        print("\n>>> [TASK 7/7] Running Optuna Hyperparameter Search...")
        try:
            n_t = 2 if dry_run else 15
            ep_t = 2 if dry_run else 8
            run_optimization(n_trials=n_t, epochs_per_trial=ep_t, timeout=1800)
            print("  [Done] Task 7 Completed Successfully.")
        except Exception as e:
            print(f"  [Error] Task 7 failed: {e}")

    total_time = time.perf_counter() - start_total
    print("\n" + "=" * 90)
    print(f"  ALL BENCHMARKS FINISHED IN {total_time:.2f} SECONDS ({total_time/60:.2f} MIN)")
    print(f"  All report artifacts & publication figures saved to: {output_dir}")
    print("=" * 90 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Master Experiment Orchestrator")
    parser.add_argument("--tasks", nargs="+", default=["all"], help="Tasks to run (e.g. 1 4 7, or 'all')")
    parser.add_argument("--dry-run", action="store_true", help="Quick dry-run mode for verification")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if "all" in args.tasks:
        selected_tasks = [1, 2, 3, 4, 5, 6, 7]
    else:
        selected_tasks = [int(t) for t in args.tasks]
    run_all(tasks=selected_tasks, dry_run=args.dry_run, output_dir=args.output_dir)
