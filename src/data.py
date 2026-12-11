"""Dataset access: import PKLot from the local copy in data/. No network at load time.

The Hub copy holds 12,416 images (~4.2 GB) and huggingface.co throttles
anonymous downloads hard, so by default only a balanced subset is fetched
(see scripts/fetch_pklot.py). Whatever ends up on disk is what this module
imports, which means ``load()`` is fast and never starts a download.

Labels are parsed by FiftyOne's own ``FiftyOneDataset`` importer from
``samples.json``, so the annotation format is never rewritten here.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import config

REPO_ID = "Voxel51/PKLot"
META_FILES = ["fiftyone.yml", "metadata.json", "samples.json"]
MANIFEST = config.DATA / "pklot_subset.json"

# Rainy days are scarce in ufpr04/ufpr05, so they get a floor instead of a
# strictly proportional share of the images.
WEATHER_WEIGHTS = {"sunny": 0.45, "cloudy": 0.35, "rainy": 0.20}
LOT_ORDER = ["ufpr04", "ufpr05", "pucpr"]


def local_dir() -> Path:
    """Folder holding the PKLot mirror inside this project."""
    return config.DATA / "huggingface" / "hub" / "Voxel51" / "PKLot"


def _use_project_store() -> None:
    """Keep FiftyOne's own database files inside data/ instead of ~/fiftyone."""
    import fiftyone as fo

    fo.config.default_dataset_dir = str(config.DATA)


def ensure_metadata() -> Path:
    """Fetch fiftyone.yml / metadata.json / samples.json if they are missing.

    These are the label files (~270 MB); the images are separate.
    """
    root = local_dir()
    missing = [name for name in META_FILES if not (root / name).exists()]
    if missing:
        from huggingface_hub import snapshot_download

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        print(f"downloading dataset config: {', '.join(missing)}")
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=str(root),
            allow_patterns=missing,
        )
    return root


def load_labels() -> list[dict]:
    """Read samples.json: one dict per labelled image, spots included."""
    root = ensure_metadata()
    return json.loads((root / "samples.json").read_text(encoding="utf-8"))["samples"]


# --- subset selection -------------------------------------------------------


def weather_of(sample: dict) -> str:
    return (sample.get("weather") or {}).get("label") or "unknown"


def date_of(sample: dict) -> str:
    return ((sample.get("date") or {}).get("$date") or "")[:10]


def _quotas(available: dict, per_lot: int) -> dict:
    """Split ``per_lot`` across weather conditions, capped by availability."""
    quota = {
        weather: min(available.get(weather, 0), int(round(per_lot * weight)))
        for weather, weight in WEATHER_WEIGHTS.items()
    }
    remaining = per_lot - sum(quota.values())
    while remaining > 0:
        room = {w: available.get(w, 0) - quota.get(w, 0) for w in available}
        best = max(room, key=room.get)
        if room[best] <= 0:
            break
        quota[best] += 1
        remaining -= 1
    return quota


def _filepath(item) -> str:
    """Read a filepath from a label dict or a FiftyOne sample."""
    return item["filepath"] if isinstance(item, dict) else item.filepath


def _pick(by_lot, per_lot: int) -> list:
    """Apply the weather quotas and round-robin over days to grouped samples."""
    chosen: list = []
    for lot in LOT_ORDER + [name for name in by_lot if name not in LOT_ORDER]:
        if lot not in by_lot:
            continue
        available = {w: sum(len(v) for v in days.values()) for w, days in by_lot[lot].items()}
        quota = _quotas(available, per_lot)

        for weather, want in quota.items():
            days = by_lot[lot].get(weather, {})
            buckets = [sorted(days[d], key=_filepath) for d in sorted(days)]
            picked, i = [], 0
            # round-robin over days, so the picks are spread through time
            while len(picked) < want and any(i < len(b) for b in buckets):
                for bucket in buckets:
                    if i < len(bucket) and len(picked) < want:
                        picked.append(bucket[i])
                i += 1
            chosen.extend(picked)
    return chosen


def select_subset(samples: list[dict], per_lot: int = 500) -> list[dict]:
    """Pick ``per_lot`` samples per parking lot, spread over days and weather.

    Taking the first N rows instead would give you one lot on one day, which is
    the classic way to get a model that only works on that day.
    """
    by_lot = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample in samples:
        by_lot[sample["source"]][weather_of(sample)][date_of(sample)].append(sample)
    return _pick(by_lot, per_lot)


def trainable_spots(sample) -> int:
    """Count spots that have a polygon and an occupied / not occupied label."""
    spaces = getattr(sample, "parking_spaces", None)
    polylines = getattr(spaces, "polylines", None) or []

    total = 0
    for polyline in polylines:
        rings = getattr(polyline, "points", None) or []
        status = getattr(polyline, "occupancy_status", "unknown")
        if rings and rings[0] and status in ("occupied", "not occupied"):
            total += 1
    return total


def select_frames(samples, per_lot: int = 450, min_spots: int = 25) -> list:
    """Pick ``per_lot`` frames per lot, spread over days and weather.

    The selection is ``select_subset()``'s quota and round-robin over FiftyOne
    samples instead of label dicts. Frames with fewer than ``min_spots``
    trainable spots are skipped, so a mostly-``unknown`` frame cannot take a
    quota slot and contribute almost no crops.
    """
    by_lot = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample in samples:
        if trainable_spots(sample) < min_spots:
            continue
        by_lot[sample.source][sample.weather.label][str(sample.date)].append(sample)
    return _pick(by_lot, per_lot)


def fetch_subset(samples: list[dict], workers: int = 8) -> dict:
    """Download the given samples, skipping images already on disk."""
    from huggingface_hub import hf_hub_download

    root = local_dir()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    pending = [s for s in samples if not (root / s["filepath"]).exists()]
    print(f"{len(samples) - len(pending)} of {len(samples)} images already on disk")
    print(f"downloading {len(pending)} images (~{len(pending) * 0.33:.0f} MB, {workers} connections)")

    stats = {"fetched": 0, "cached": len(samples) - len(pending), "failed": 0}

    def one(sample: dict) -> None:
        hf_hub_download(
            repo_id=REPO_ID,
            filename=sample["filepath"],
            repo_type="dataset",
            local_dir=str(root),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, s): s for s in pending}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
                stats["fetched"] += 1
            except Exception as exc:  # one bad file should not kill the run
                stats["failed"] += 1
                print(f"  failed {futures[future]['filepath']}: {exc}")
            if n % 25 == 0 or n == len(pending):
                print(f"  {n}/{len(pending)}")
    return stats


def save_manifest(samples: list[dict], per_lot: int) -> Path:
    """Record which images the subset picked, so the choice is reproducible."""
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(
            {
                "repo_id": REPO_ID,
                "per_lot": per_lot,
                "images": [
                    {
                        "filepath": s["filepath"],
                        "source": s["source"],
                        "weather": weather_of(s),
                        "date": date_of(s),
                        "spots": len((s.get("parking_spaces") or {}).get("polylines", [])),
                    }
                    for s in samples
                ],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return MANIFEST


def fetch(per_lot: int = 500, full: bool = False, workers: int = 8, name: str = "PKLot"):
    """Download labels (and images), then build the local FiftyOne dataset.

    ``full=False`` keeps the download to a balanced subset; ``full=True`` pulls
    the whole mirror (~4.2 GB) and is slow on an anonymous connection. Either
    way, files already on disk are skipped.
    """
    samples = load_labels()
    print(f"{len(samples)} labelled images in the dataset")

    if full:
        from huggingface_hub import snapshot_download

        print("downloading the full image set, this is slow on an anonymous connection")
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=str(local_dir()),
            allow_patterns=["data/**"],
            max_workers=workers,
        )
    else:
        chosen = select_subset(samples, per_lot=per_lot)
        fetch_subset(chosen, workers=workers)
        print(f"manifest written to {save_manifest(chosen, per_lot)}")

    return build(name, overwrite=True)


# --- FiftyOne datasets ------------------------------------------------------


def build(name: str = "PKLot", overwrite: bool = False):
    """Import every sample whose image is on disk into a FiftyOne dataset.

    Samples whose image is missing are deleted, so ``len(ds)`` always matches
    what you can actually read.
    """
    import fiftyone as fo

    root = ensure_metadata()
    _use_project_store()

    if overwrite and name in fo.list_datasets():
        fo.delete_dataset(name)
    dataset = fo.Dataset(name)
    # The importer prints one progress line per few hundred samples; the summary
    # below is the useful part.
    prev_progress = fo.config.show_progress_bars
    fo.config.show_progress_bars = False
    try:
        dataset.add_dir(str(root), dataset_type=fo.types.FiftyOneDataset)
    finally:
        fo.config.show_progress_bars = prev_progress

    paths = dataset.values("filepath")
    ids = dataset.values("id")
    missing = [sid for sid, path in zip(ids, paths) if not os.path.exists(path)]
    if missing:
        dataset.delete_samples(missing)

    print(f"{name}: {len(dataset)} images with media on disk (of {len(paths)} labelled)")
    return dataset


def load(name: str = "PKLot"):
    """Return the local PKLot dataset, building it once if missing or stale.

    A process that is killed leaves its dataset document behind, and on this
    machine MongoDB then reports a sample count of 0 for it, so ``len(ds)``
    lies. Comparing against a real count and rebuilding is cheaper than
    debugging that, and re-importing takes about 20-50 s anyway.

    Deliberately not ``dataset.persistent = True`` for the same reason: the
    count does not survive the database restart here.
    """
    import fiftyone as fo

    _use_project_store()
    if name in fo.list_datasets():
        dataset = fo.load_dataset(name)
        rows = dataset.count("id")
        if rows and rows == len(dataset):
            return dataset
        print(f"{name}: stale document ({len(dataset)} reported, {rows} samples), rebuilding")
        return build(name, overwrite=True)
    return build(name)


def load_sample(per_lot: int = 100, seed: int = config.SEED):
    """Even slice from every parking lot, for quick experiments.

    Taking ``ds.take(n)`` instead would hand you a slice biased towards the lot
    with the most images on disk, which silently skews every number.
    """
    import fiftyone as fo

    ds = load()
    view = None
    for lot in ds.distinct("source"):
        part = ds.match(fo.ViewField("source") == lot).take(per_lot, seed=seed)
        view = part if view is None else view.concat(part)
    return view


def polygon_pixels(polyline, width: int, height: int) -> list[tuple[int, int]] | None:
    """Project one polyline's first ring from 0-1 coordinates to integer pixels.

    Returns ``None`` for a polyline without a ring. 1,120 ufpr04 spots are
    labelled but ship with an empty ``points`` list, so they cannot be cropped.

    Pure Python on purpose: ``src/data.py`` must stay importable without numpy.
    """
    rings = getattr(polyline, "points", None) or []
    if not rings or not rings[0]:
        return None
    return [(int(round(x * width)), int(round(y * height))) for x, y in rings[0]]


def spot_polygons(sample, width: int, height: int) -> list[tuple[list[tuple[int, int]], str]]:
    """Project a sample's parking-space polygons from 0-1 coordinates to pixels.

    Returns ``[(points, status), ...]``, ``points`` being integer ``(x, y)``
    pairs ready for OpenCV and ``status`` one of ``occupied``, ``not occupied``
    or ``unknown``. PKLot spaces are simple quadrilaterals, so only the first
    ring of each polyline is used. Polylines without a ring are skipped.

    Pure Python on purpose: ``src/data.py`` must stay importable without numpy.
    """
    spaces = getattr(sample, "parking_spaces", None)
    polylines = getattr(spaces, "polylines", None) or []

    spots = []
    for polyline in polylines:
        points = polygon_pixels(polyline, width, height)
        if points is None:
            continue
        spots.append((points, getattr(polyline, "occupancy_status", "unknown")))
    return spots


# --- splits -----------------------------------------------------------------


def get_split(df, train_lots, test_lots):
    """Return ``(train_df, test_df)`` from the crop table, selected by lot.

    R1-R5 in the README are presets of this call. Splitting by lot or by day is
    the whole point: consecutive frames are near-duplicates, so a random row
    split leaks and reports fake accuracy.

    TODO: also handle R5 (early days vs later days of one lot), and assert that
    no ``image_id`` appears on both sides.
    """
    raise NotImplementedError
