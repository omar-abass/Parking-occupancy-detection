"""Fetch PKLot into data/ and build the local FiftyOne dataset.

Thin entry point: the work lives in src/data.py, so the notebooks and this
script share one implementation.

Usage:
    python scripts/fetch_pklot.py               # subset, ~400 MB
    python scripts/fetch_pklot.py --full        # all 12,416 images (~4.2 GB)

Re-running is safe: images already on disk are skipped.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="download all 12,416 images")
    parser.add_argument("--per-lot", type=int, default=500, help="images per lot for the subset")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads")
    args = parser.parse_args()

    ds = data.fetch(per_lot=args.per_lot, full=args.full, workers=args.workers)

    print(f"\n{ds.name}: {len(ds)} images")
    print("per lot:    ", dict(ds.count_values("source")))
    print("per weather:", dict(ds.count_values("weather.label")))
    print("FETCH_OK")


if __name__ == "__main__":
    main()
