"""
Statistical Significance Testing Entrypoint inside ml/experiments.
Wraps ml/evaluation/statistical_testing.py for unified experiment execution.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.evaluation.statistical_testing import parse_args, run_statistical_testing

if __name__ == "__main__":
    args = parse_args()
    run_statistical_testing(
        seeds=args.seeds,
        epochs_per_seed=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_frozen_layers=args.n_frozen_layers,
    )
