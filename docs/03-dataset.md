# 3. Dataset: PKLot

## What PKLot is

12,417 images at 1280×720, taken from three camera views of two Brazilian parking lots (`parking1a`, `parking1b`, `parking2`), in sunny, cloudy and rainy weather, across many days. Each image has an XML or JSON record listing every parking space as a quadrilateral plus `occupied` / `not occupied` / `unknown`. Cropping those quadrilaterals yields roughly 695,000 individual spot images — which is why the dataset is used for occupancy classification rather than detection. Licence: CC BY 4.0, cite Almeida et al. (2015).

## The copy this project uses

`Voxel51/PKLot` on Hugging Face — a FiftyOne-format repackaging of the same images.

| | |
|---|---|
| Files in repo | 12,423 |
| Size | 4,177 MB |
| Labelled images | 12,416 |
| Spot labels | 719,528 |
| Lots (`source` field) | `pucpr` 4,473 · `ufpr04` 3,791 · `ufpr05` 4,152 |
| Label file | `samples.json`, 267 MB |

## Why we did not download all of it

Hugging Face throttles anonymous downloads, and the browser is not a way around it — a browser hits the same endpoint over the same throttled path.

Measured on this machine:

| Source | Throughput |
|---|---|
| HF, one image at a time | 30–309 KB/s, varies |
| HF, 8 parallel connections (aggregate) | **0.24–0.8 MB/s** |
| `hf-mirror.com` mirror | 54 KB/s |
| Original `PKLot.tar.gz` at UFPR (4.6 GB) | 53 KB/s |
| Cloudflare 20 MB test (the real line speed) | **1.9 MB/s** |

The line is fine; the server is the limit. A full fetch works out to 1.5–3+ hours, with the added problem that the scan is ordered by lot, so `ufpr04` arrived last and blocked the cross-lot experiments until the end.

The course plan only needs 400–500 images per lot, and the instructor approved working from a sample, so the default fetch takes a balanced subset instead. Nothing is faked: the labels and polygons are the original ones, for the images we actually hold.

## The subset

`src/data.py` → `select_subset()`:

1. **500 images per lot** (`pucpr`, `ufpr04`, `ufpr05`).
2. **Weather split** 45% sunny / 35% cloudy / 20% rainy, but capped by how many exist — `ufpr04` has only 285 rainy images in total, so rainy gets a floor rather than a proportional share.
3. **Round-robin over dates** inside each lot and weather: one image from day 1, one from day 2, … then a second pass. This is what stops the classic mistake of taking the first 500 rows, which are all one lot on one day and produce a model that only works on that day.
4. **`ufpr04` first**, because it had no images at all at that point.

Result:

| | |
|---|---|
| Images in the FiftyOne dataset | **4,197** |
| Spot labels | **322,080** — 167,686 empty, 129,193 occupied, 25,201 unknown |
| Usable polygons | **320,960** — 1,120 `ufpr04` spots are labelled but carry an empty polygon and cannot be cropped |
| Per lot | `pucpr` 2,670 · `ufpr05` 1,027 · `ufpr04` 500 |
| Days per lot | 37 / 33 / 30 |
| Per weather | sunny 3,150 · cloudy 747 · rainy 300 |
| On disk | 1.63 GB (media + `samples.json`) |

The dataset holds more than the 1,500 selected images because an earlier full-fetch attempt had already pulled some shards. Of the 2,697 extra images, 2,475 are sunny — so **do not read the overall weather split as balanced**. For the weather ablation (E5), filter with `ds.match(F("weather.label") == "rainy")` and report the count you actually used. The selected 1,500 are balanced by construction: 225 sunny / 175 cloudy / 100 rainy per lot.

**The crop set actually built (A5).** 450 frames per lot from the media on disk, chosen by `select_frames()` (45/35/20 weather quota, round-robin over days, frames with fewer than 25 trainable spots skipped): 1,350 frames over 34 / 28 / 33 days. Result: **75,534 crops**, 53,030 empty / 22,504 occupied, no `unknown`, plus a no-CLAHE copy with identical rows for E5. The class mix is the real one per lot — `pucpr` 76% empty, `ufpr04` 53%, `ufpr05` 67% — not artificially balanced.

## Layout on disk, and what `data_0 … data_12` are

```
data/huggingface/hub/Voxel51/PKLot/
├── samples.json          all labels: filepath, source, weather, date, polygons
├── fiftyone.yml          dataset config used by FiftyOne
├── metadata.json         export metadata
└── data/
    ├── data_0/ … data_12/    the images, 1000 per folder
```

**The `data_N` folders are storage chunks, not parking lots and not days.** The converter that produced this mirror splits 12,416 images into folders of 1,000, in the order it walks the original PKLot tree (all of `pucpr`, then `ufpr04`, then `ufpr05`). So the lot boundaries fall in the middle of a chunk:

| Folder | Files | Contents |
|---|---|---|
| `data_0` … `data_3` | 4,000 | `pucpr` only |
| `data_4` | 1,000 | `pucpr` 473 + `ufpr04` 527 |
| `data_5` … `data_7` | 3,000 | `ufpr04` only |
| `data_8` | 1,000 | `ufpr04` 264 + `ufpr05` 736 |
| `data_9` … `data_11` | 3,000 | `ufpr05` only |
| `data_12` | 416 | `ufpr05` only (last, partial) |

Total 12,416. Dates are interleaved inside each folder too — `data_0` spans 2012-09-11 to 2012-10-30, not one day.

**Consequence:** never treat the folder name as a label. The lot is the `source` field in `samples.json` (and on the FiftyOne sample), the day is `date`, the weather is `weather.label`. Any grouping by folder path is a bug.

## The manifest

`data/pklot_subset.json` records the selection so it can be audited or reproduced:

```json
{
 "repo_id": "Voxel51/PKLot",
 "per_lot": 500,
 "images": [
  {"filepath": "data/data_5/2012-12-07_17_12_25.jpg",
   "source": "ufpr04", "weather": "sunny",
   "date": "2012-12-07", "spots": 58}
 ]
}
```

It is not tracked by Git (`data/` is ignored) — it is regenerated by the fetch command, deterministically.

## Going full later, if ever

```bash
python scripts/fetch_pklot.py --full
```

Resumes from what is on disk and skips existing files, so it can be stopped and restarted. Expect hours at the measured rate, and about 4 GB of extra disk. After it finishes, `python scripts/fetch_pklot.py` rebuilds the dataset over all images — no code changes needed, because the loader imports whatever media is present.
