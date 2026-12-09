# 4. Loading the dataset

Everything lives in `src/data.py`. Nothing here touches the network once the files are on disk.

```python
from src import data

ds = data.load()                    # FiftyOne dataset, media already local
print(len(ds))                      # 4197
print(ds.count_values("source"))    # {'pucpr': 2670, 'ufpr05': 1027, 'ufpr04': 500}
```

## The four entry points

| Call | Does | When to use |
|---|---|---|
| `data.load()` | returns dataset `PKLot`, building it if missing | normal use, in notebooks |
| `data.build(name, overwrite)` | re-imports from disk, drops samples with missing media | after new images land |
| `data.load_sample(per_lot=100)` | view with an even slice from each lot | quick experiments |
| `data.fetch(per_lot=500, full=False)` | download + manifest + build | setup, or the CLI |
| `data.spot_polygons(sample, w, h)` | spot quadrilaterals as integer pixels + status | drawing, cropping |

`data.load_sample()` is deliberately not `ds.take(n)`: because `pucpr` has five times more images on disk, a blind random take gives you ~64% `pucpr` and quietly skews every number you compute. `load_sample(per_lot=100)` returns exactly 100 per lot.

## Why not `load_from_hub`

`fiftyone.utils.huggingface.load_from_hub()` is the obvious one-liner, and it is what we used first. It does two things: imports `samples.json` (14 seconds, fine), then downloads 11,091 media files **sequentially in batches**, which is the multi-hour part. Worse, calling it again re-checks and re-downloads anything missing, so a notebook cell silently becomes a multi-hour job.

So the split is: the fetch script owns downloading, `load()` owns reading. `load()` never adds a download to a notebook's critical path.

## How the import actually works

```python
dataset.add_dir(str(local_dir()), dataset_type=fo.types.FiftyOneDataset)
```

FiftyOne's own importer parses `samples.json`; we do not re-implement the annotation format. Sample `filepath` values inside the JSON are relative (`data/data_5/x.jpg`) and get resolved against the dataset directory, so the resulting samples hold absolute paths into `data/huggingface/`.

Because `samples.json` describes all 12,416 images while we hold 4,197, `build()` then deletes every sample whose file is not on disk:

```python
ids = dataset.values("id")
missing = [i for i, p in zip(ids, dataset.values("filepath")) if not os.path.exists(p)]
dataset.delete_samples(missing)
```

`len(ds)` therefore always equals the number of images you can actually open. That is why the import prints `4197 images with media on disk (of 12416 labelled)`.

## Fields

| Field | Type | Example |
|---|---|---|
| `filepath` | string | `…\data\huggingface\hub\Voxel51\PKLot\data\data_5\2012-12-07_17_12_25.jpg` |
| `source` | string | `pucpr` / `ufpr04` / `ufpr05` — **the parking lot** |
| `weather` | Classification | `weather.label` → `sunny` / `cloudy` / `rainy` |
| `date` | date | `2012-12-07` (the acquisition day) |
| `parking_timestamp` | datetime | `2012-12-07T17:12:25` |
| `parking_spaces` | Polylines | one polyline per parking space |

Inside `parking_spaces.polylines`, each element has:

| Attribute | Meaning |
|---|---|
| `points` | `[[[x, y], …]]` — list of rings, coordinates **normalised to 0–1** |
| `occupancy_status` | `occupied` / `not occupied` / `unknown` |
| `space_id` | stable id of the space within that lot |
| `label` | always `parking_space` |

Normalised coordinates mean you must scale by the real image size, which is 1280×720 here but should be read from the file rather than assumed. `data.spot_polygons()` does that projection for you:

```python
from src.data import spot_polygons

s = ds.first()
img = cv2.imread(s.filepath)
h, w = img.shape[:2]

for points, status in spot_polygons(s, w, h):
    colour = (0, 255, 0) if status == "not occupied" else (0, 0, 255)
    cv2.polylines(img, [np.array(points)], True, colour, 2)
```

By hand it is the same thing: `ring = np.array([(int(x * w), int(y * h)) for x, y in s.parking_spaces.polylines[0].points[0]])`.

Each lot annotates a fixed set of spaces in every frame: `pucpr` 100, `ufpr05` 40, `ufpr04` 28. So 4,197 images is 322,080 crop candidates before any filtering. Anything parked outside that set is visible in the photo but not labelled, and is not part of this project.

Of those 322,080 spots, 320,960 have a 4-point polygon and **1,120 are labelled but carry an empty `points` list**. All 1,120 are `ufpr04`, spread over 40 frames from two cloudy/rainy days, and every one of them is `not occupied`. With no geometry they cannot be cropped, so they are dropped and counted rather than silently treated as empty.

## Traps that cost time here

| Trap | Symptom | Fix |
|---|---|---|
| `weather` is a Classification, not a string | `count_values("weather")` prints `{<Classification: …>: 1}` | use `count_values("weather.label")` |
| Process killed mid-import | `ValueError: Dataset name 'PKLot' is not available` even though `list_datasets()` looks fine | `fo.delete_dataset("PKLot")`, then `data.build("PKLot")` |
| First FiftyOne call is slow | 10–60 s pause, no output | MongoDB is starting; the second run is fast |
| `DatabaseService failed to bind to port` | import aborts | run the command again |
| Missing media | sample loads but `cv2.imread` returns `None` | rebuild so the sample is dropped, or filter on `os.path.exists` |
| Coordinates look wrong | boxes shifted or tiny | they are normalised 0–1, multiply by width and height |
| A polyline has `points: [[]]` | `spot_polygons` returns a spot with zero points, and cropping it raises `needs 4 points` | 1,120 `ufpr04` spots are like this; `spot_polygons` skips them, and the table build must drop and count them |
| `len(ds)` returns 0 or a stale count while samples load fine | MongoDB's fast count does not survive a database restart or the sample deletions after import on this machine | keep the default (rebuilt per process); never set `dataset.persistent = True` here. `data.load()` compares `dataset.count("id")` with `len(dataset)` and rebuilds |

A leftover dataset document from a killed run is invisible to `list_datasets()` when it is non-persistent, which is why the error appears to come from nowhere. Deleting by name is always safe — the dataset is rebuilt from local files in under a minute.
