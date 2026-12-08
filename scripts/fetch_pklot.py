"""Fetch PKLot through FiftyOne and print basic stats.

Usage: python scripts/fetch_pklot.py
Downloads ~4 GB to FiftyOne's store (not the repo) on first run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_full

ds = load_full()

print("NAME:", ds.name)
print("TOTAL:", len(ds))
print(ds)
print(ds.count_values("source"))
print(ds.count_values("weather"))
print("FETCH_OK")
