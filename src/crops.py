"""Region of interest: turn each spot polygon into a fixed-size crop."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from . import config
from .data import polygon_pixels

COLUMNS = ["crop_path", "lot", "date", "weather", "label", "image_id", "spot_id"]
LABELS = {"occupied": 1, "not occupied": 0}


def order_points(pts) -> list[tuple[float, float]]:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    PKLot's polygons are not consistently wound (about 12% are clockwise in
    image coordinates) and a crop warped from a mirrored order comes out
    flipped, so the winding is normalised here rather than trusted.
    """
    points = [(float(x), float(y)) for x, y in pts]
    if len(points) != 4:
        raise ValueError(f"a parking spot needs 4 points, got {len(points)}: {points!r}")
    if len(set(points)) != 4:
        raise ValueError(f"duplicate corner in parking spot: {points!r}")

    cx = sum(x for x, _ in points) / 4
    cy = sum(y for _, y in points) / 4
    # Sorting by angle gives a consistent ring order. Sorting by x + y instead
    # crosses over on strongly tilted spots, which is where crops get twisted.
    ring = sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))

    # Start at the corner closest to the top-left of the image. Tie-breaking on
    # x keeps the choice deterministic for a symmetric quad.
    start = min(range(4), key=lambda i: (ring[i][0] + ring[i][1], ring[i][0]))
    ring = ring[start:] + ring[:start]

    # Screen coordinates have y pointing down, so TL -> TR -> BR -> BL is
    # clockwise and the cross product of its first and last edge is positive.
    (x0, y0), (x1, y1), (x3, y3) = ring[0], ring[1], ring[3]
    cross = (x1 - x0) * (y3 - y0) - (y1 - y0) * (x3 - x0)
    if cross < 0:
        ring = [ring[0], ring[3], ring[2], ring[1]]
    return ring


def crop_spot(img, pts, size: int = config.CROP_SIZE):
    """Perspective-warp one spot polygon into a size x size BGR crop.

    The quad is warped exactly as annotated, with no margin, so neighbouring
    spots and painted lines are not mixed in. A bay is not square, so the warp
    stretches it to the output size on purpose.
    """
    if img is None:
        raise ValueError("crop_spot got an empty image")
    if size < 2:
        raise ValueError(f"crop size must be at least 2, got {size}")

    import cv2
    import numpy as np

    src = np.array(order_points(pts), dtype="float32")
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype="float32"
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, matrix, (size, size), flags=cv2.INTER_LINEAR)


def crop_filename(lot: str, image_name: str, spot_id: int) -> str:
    """Name a crop after its lot, source frame and parking space."""
    return f"{lot}_{Path(image_name).stem}_s{spot_id}.png"


def label_of(status: str) -> int:
    """Map a PKLot occupancy status to the 1 / 0 training label."""
    try:
        return LABELS[status]
    except KeyError:
        raise ValueError(f"not a trainable occupancy status: {status!r}") from None


def build_crops(
    samples,
    out_dir: Path = config.CROPS_DIR,
    csv_path: Path = config.CROPS_CSV,
    per_image: int | None = None,
    apply_enhance: bool = True,
    overwrite: bool = True,
) -> list[dict]:
    """Crop every trainable spot in ``samples`` and write the crop table.

    One row per spot. ``unknown`` labels are dropped, ``per_image`` optionally
    keeps at most that many spots per image, and CLAHE is applied before saving
    unless ``apply_enhance`` is false (that copy is what E5 compares against).
    The CSV columns are the contract in ``docs/FLOW.md``.

    Returns the rows in the order they were written.
    """
    import cv2

    from .preprocess import enhance

    if per_image is not None and per_image < 1:
        raise ValueError(f"per_image must be positive or None, got {per_image}")

    out_dir = Path(out_dir)
    csv_path = Path(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    existing = sorted(out_dir.glob("*.png"))
    if existing and not overwrite:
        raise ValueError(
            f"{out_dir} already holds {len(existing)} PNG files; pass overwrite=True to replace them"
        )
    for png in existing:
        png.unlink()

    rng = random.Random(config.SEED)
    rows = []
    names = set()
    skipped = {"unknown": 0, "empty polygon": 0}

    for sample in samples:
        img = cv2.imread(sample.filepath)
        if img is None:
            raise FileNotFoundError(f"cannot read sample image: {sample.filepath}")
        height, width = img.shape[:2]

        spots = []
        for polyline in sample.parking_spaces.polylines or []:
            points = polygon_pixels(polyline, width, height)
            if points is None:
                skipped["empty polygon"] += 1
                continue
            status = polyline.occupancy_status
            if status not in LABELS:
                skipped["unknown"] += 1
                continue
            spots.append((points, status, polyline.space_id))

        if per_image is not None and len(spots) > per_image:
            spots = rng.sample(spots, per_image)

        image_name = Path(sample.filepath).name
        for points, status, spot_id in spots:
            crop = crop_spot(img, points)
            if apply_enhance:
                crop = enhance(crop)

            name = crop_filename(sample.source, image_name, spot_id)
            if name in names:
                raise ValueError(f"duplicate crop filename: {name}")
            names.add(name)

            png = out_dir / name
            if not cv2.imwrite(str(png), crop):
                raise OSError(f"could not write crop: {png}")

            rows.append(
                {
                    "crop_path": _csv_path(png),
                    "lot": sample.source,
                    "date": sample.date.isoformat(),
                    "weather": sample.weather.label,
                    "label": label_of(status),
                    "image_id": image_name,
                    "spot_id": spot_id,
                }
            )

    if not rows:
        raise ValueError("no crops built: the selection has no labelled spot with a polygon")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    occupied = sum(1 for row in rows if row["label"] == 1)
    print(
        f"crops: {len(rows)} written ({occupied} occupied, {len(rows) - occupied} empty; "
        f"skipped {skipped['unknown']} unknown, {skipped['empty polygon']} empty polygons)"
    )
    print(f"table: {csv_path}")
    return rows


def _csv_path(png: Path) -> str:
    """Store crop paths relative to the repo root when possible."""
    try:
        return png.resolve().relative_to(config.ROOT).as_posix()
    except ValueError:
        return png.resolve().as_posix()
