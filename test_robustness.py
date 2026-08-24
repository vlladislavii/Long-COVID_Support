"""
Root launcher for test_robustness.py
Forwarding directly to ml/evaluation/test_robustness.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ml.evaluation.test_robustness import main

if __name__ == "__main__":
    main()
