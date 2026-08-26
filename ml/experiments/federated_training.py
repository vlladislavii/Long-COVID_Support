"""
Federated Training Entrypoint inside ml/experiments.
Wraps ml/training/federated_sim.py for unified experiment execution.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.training.federated_sim import main

if __name__ == "__main__":
    main()
