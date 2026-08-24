"""
Root launcher for profile_latency.py
Forwarding directly to ml/profile_latency.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ml.profile_latency import main

if __name__ == "__main__":
    main()
