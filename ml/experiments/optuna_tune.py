"""
Hyperparameter Optimization Entrypoint inside ml/experiments.
Wraps ml/training/optuna_tune.py for unified experiment execution.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.training.optuna_tune import parse_args, run_optimization

if __name__ == "__main__":
    args = parse_args()
    run_optimization(
        n_trials=args.n_trials,
        epochs_per_trial=args.epochs,
        timeout=args.timeout,
        study_name=args.study_name,
    )
