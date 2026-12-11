# Hand-off 2 — the crop tables

What Dev B receives after A5, the contract it follows, and how to confirm it in about a minute. Pipeline context is in [`FLOW.md`](FLOW.md); schedule and ownership in [`WORK_SPLIT.md`](../WORK_SPLIT.md).

This is a **snapshot of one build**. The SHA-256 values below identify it. If the crop table is rebuilt, the counts and hashes change; regenerate the snapshot (see the end of this page) rather than editing numbers by hand.

## What you receive

| Path | Contents | Rows / files | Size |
|---|---|---|---|
| `data/crops.csv` | one row per CLAHE crop | 75,534 | 7.1 MiB (7,466,469 B) |
| `data/crops/` | 64×64 BGR PNGs, CLAHE | 75,534 | 637 MiB (668,112,662 B) |
| `data/crops_no_clahe.csv` | the same rows without CLAHE, for E5 | 75,534 | 7.8 MiB (8,146,275 B) |
| `data/crops_no_clahe/` | 64×64 BGR PNGs, raw | 75,534 | 472 MiB (495,117,333 B) |

`data/` is gitignored. Copy these four paths to the machine that will run Dev B's code; do not commit them.

## Distribution

| Lot | Rows | Images | Dates | Empty | Occupied | Empty share |
|---|---|---|---|---|---|---|
| `pucpr` | 44,979 | 450 | 34 | 34,331 | 10,648 | 76.3% |
| `ufpr04` | 12,583 | 450 | 28 | 6,683 | 5,900 | 53.1% |
| `ufpr05` | 17,972 | 450 | 33 | 12,016 | 5,956 | 66.9% |
| **Total** | **75,534** | **1,350** | **95** | **53,030** | **22,504** | **70.2%** |

Weather: 34,281 sunny / 26,344 cloudy / 14,909 rainy crops. The class mix is the real one per lot, not artificially balanced — see the caveats below.

## The contract

Seven columns, in this order: `crop_path | lot | date | weather | label | image_id | spot_id`.

- `label` is an integer: **1 = occupied, 0 = not occupied**. No `unknown` rows exist.
- `crop_path` is relative to the **repo root**, e.g. `data/crops/pucpr_2012-10-29_16_03_23_s82.png`.
- Every crop is a **64×64 BGR PNG**. The `crops/` set has CLAHE applied; `crops_no_clahe/` does not.
- The two tables have identical rows in identical order. Their only difference is `crop_path`.
- `image_id` is the source photo. Split **by image or by day**, never by row — crops from one photo are near-duplicates.

Full details: [`FLOW.md`](FLOW.md#data-contracts-between-the-two-halves).

## Load it

Run from the repo root:

```python
import pandas as pd

df = pd.read_csv("data/crops.csv")
print(df.shape)          # (75534, 7)
print(df["lot"].value_counts())
```

Resolve `crop_path` from the repo root, not from the notebook's folder:

```python
from pathlib import Path

img = Path(df.loc[0, "crop_path"])   # data/crops/...
```

## Confirm it

This uses only pandas and OpenCV — no `src/` import — so it independently proves the hand-off is self-contained:

```python
from pathlib import Path

import cv2
import pandas as pd

clahe = pd.read_csv("data/crops.csv")
no_clahe = pd.read_csv("data/crops_no_clahe.csv")

assert len(clahe) == len(no_clahe) == 75_534
assert clahe["lot"].value_counts().to_dict() == {
    "pucpr": 44_979, "ufpr04": 12_583, "ufpr05": 17_972,
}
assert set(clahe["label"]) == {0, 1}
assert clahe["image_id"].nunique() == 1_350
assert not clahe.isna().any().any()
assert clahe.drop(columns="crop_path").equals(no_clahe.drop(columns="crop_path"))
assert all(Path(p).exists() for p in clahe["crop_path"])
assert all(Path(p).exists() for p in no_clahe["crop_path"])
for p in clahe["crop_path"].iloc[::15_000]:
    assert cv2.imread(p).shape == (64, 64, 3)

print(f"hand-off OK: {len(clahe):,} rows, both sets aligned, all files present")
```

Expected output:

```
hand-off OK: 75,534 rows, both sets aligned, all files present
```

## Fingerprint

Build settings, so the table can be traced to a run:

| | |
|---|---|
| Built by | `notebooks/02_build_crops.ipynb`, Part 2b |
| Seed | `config.SEED = 42` |
| Frames | 450 per lot, 1,350 total, over 95 lot-days |
| Selection | 45/35/20 sunny/cloudy/rainy quota, round-robin over days, frames with <25 trainable spots skipped (`data.select_frames`) |
| Crops | 64×64 BGR, `INTER_LINEAR`, no margin |
| CLAHE | LAB, L channel only, `clipLimit=2.0`, `tileGridSize=(8, 8)` |
| Dropped | 66 `unknown` spots; 40 `ufpr04` frames with empty polygons |

File fingerprints:

| Set | CSV bytes | CSV SHA-256 | PNGs | PNG bytes |
|---|---|---|---|---|
| `clahe` | 7,466,469 | `d420d7b479917a8e65808e734b1996b2bd583ee1bead2be2b6845d0897731570` | 75,534 | 668,112,662 |
| `no_clahe` | 8,146,275 | `ae429c8ad6dbac40b427b065dec66feaf09d4ac7775c2fdb1934c7b0e77f81e9` | 75,534 | 495,117,333 |

## Caveats

- **Natural imbalance.** 70.2% of crops are empty overall, and it varies by lot (76.3% / 53.1% / 66.9%). Keep it when evaluating; use class weights rather than resampling the test set.
- **450 frames per lot**, not the full 4,197 images on disk. This is the approved scope and covers 95 lot-days across three lots and three weather conditions.
- **66 `unknown` spots were dropped**, not relabelled as empty.
- **40 `ufpr04` frames have no polygons at all** (1,120 labelled spots with empty geometry). They are excluded from the selection; never treat them as empty crops.
- **E5 is only valid against this exact twin.** Comparing CLAHE against a differently sampled crop set would confound enhancement with selection.

## If something does not match

| Symptom | Cause | Fix |
|---|---|---|
| Row count or per-lot counts differ | stale or different build | rebuild with [`notebooks/02_build_crops.ipynb`](../notebooks/02_build_crops.ipynb), then regenerate the snapshot |
| Some `crop_path` files are missing | the `data/crops*` folders were not copied with the CSV | copy both folders, keep the directory names |
| CSV hashes differ | you have a different build | use this page's numbers as the reference, or rebuild and refresh them |
| `pd.read_csv` sees different columns | a hand-edited or concatenated CSV | use the delivered files unchanged |

## Regenerate this snapshot

From the repo root, after rebuilding the crops:

```python
import pandas as pd

LOTS = ["pucpr", "ufpr04", "ufpr05"]
rows = []
for name, csv_path in [("clahe", "data/crops.csv"), ("no_clahe", "data/crops_no_clahe.csv")]:
    df = pd.read_csv(csv_path)
    for lot in LOTS + ["total"]:
        part = df if lot == "total" else df[df["lot"] == lot]
        rows.append({
            "set": name,
            "lot": lot,
            "rows": len(part),
            "images": part["image_id"].nunique(),
            "dates": part["date"].nunique(),
            "empty": int((part["label"] == 0).sum()),
            "occupied": int((part["label"] == 1).sum()),
            "empty_share": round(float((part["label"] == 0).mean()), 3),
        })

pd.DataFrame(rows).to_csv("results/tables/crops_handoff.csv", index=False)
```

Then refresh the byte counts and SHA-256 values above (`Get-FileHash` on Windows, `sha256sum` elsewhere).
