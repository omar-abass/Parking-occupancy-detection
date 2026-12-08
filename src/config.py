from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CROPS_DIR = DATA / "crops"
CROPS_CSV = DATA / "crops.csv"
RESULTS = ROOT / "results"

SEED = 42
CROP_SIZE = 64
