"""Per-crop features: edge density, intensity, LBP, HSV, HOG, blob ratio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import config


def features(crop_bgr: Any) -> Any:
    """Return a 341-value float feature vector for one 64x64 BGR crop."""
    import cv2
    import numpy as np
    from skimage.feature import hog, local_binary_pattern

    if crop_bgr is None:
        raise ValueError("features got an empty crop")
    if not isinstance(crop_bgr, np.ndarray):
        raise TypeError("features expects a NumPy image array")
    if crop_bgr.size == 0:
        raise ValueError("features got an empty crop")
    if crop_bgr.ndim == 2:
        gray = crop_bgr
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif crop_bgr.ndim == 3 and crop_bgr.shape[2] in (3, 4):
        bgr = crop_bgr[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(
            f"features expects a grayscale or BGR crop, got shape {crop_bgr.shape}"
        )

    if gray.shape != (config.CROP_SIZE, config.CROP_SIZE):
        raise ValueError(
            f"features expects a {config.CROP_SIZE}x{config.CROP_SIZE} crop, "
            f"got {gray.shape}"
        )

    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    border = 6
    edge_density = float(edges[border:-border, border:-border].mean() / 255.0)

    gray_mean = float(gray.mean())
    gray_std = float(gray.std())

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    hsv_stats = np.array(
        [saturation.mean(), saturation.std(), value.std()],
        dtype=np.float32,
    )

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(edges)
    if component_count > 1:
        largest_component_area = float(stats[1:, cv2.CC_STAT_AREA].max())
    else:
        largest_component_area = 0.0
    blob_ratio = np.float32(largest_component_area / float(edges.size))

    vector = np.concatenate(
        [
            np.array([edge_density, gray_mean, gray_std], dtype=np.float32),
            lbp_hist.astype(np.float32),
            hsv_stats,
            hog_features.astype(np.float32),
            np.array([blob_ratio], dtype=np.float32),
        ]
    )
    if vector.shape != (341,) or not np.all(np.isfinite(vector)):
        raise RuntimeError(
            f"feature extraction produced shape {vector.shape} with invalid values"
        )
    return vector


def _resolve_crop_path(crop_path: str, csv_path: Path) -> Path:
    """Resolve one CSV crop path against the project root or CSV location."""
    path = Path(crop_path)
    if path.is_absolute():
        return path

    project_path = (config.ROOT / path).resolve()
    if project_path.exists():
        return project_path

    return (csv_path.parent / path).resolve()


def feature_matrix(
    crops_csv: str | Path,
    with_clahe: bool = True,
) -> tuple[Any, Any]:
    """Build float32 features and int8 labels from a crop-table CSV."""
    import cv2
    import numpy as np
    import pandas as pd

    csv_path = Path(crops_csv)
    if not with_clahe and csv_path.resolve() == config.CROPS_CSV.resolve():
        csv_path = config.CROPS_NO_CLAHE_CSV

    if not csv_path.exists():
        raise FileNotFoundError(f"crop table not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"crop_path", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"crop table {csv_path} is missing columns: {', '.join(sorted(missing))}"
        )
    if df.empty:
        raise ValueError(f"crop table has no rows: {csv_path}")
    if df["crop_path"].isna().any():
        raise ValueError(f"crop table contains a missing crop_path: {csv_path}")
    if df["label"].isna().any():
        raise ValueError(f"crop table contains a missing label: {csv_path}")

    labels = df["label"].to_numpy(dtype=np.int8)
    if not set(labels.tolist()).issubset({0, 1}):
        raise ValueError(f"crop table contains labels other than 0 or 1: {csv_path}")

    rows: list[Any] = []
    for crop_path in df["crop_path"].astype(str):
        resolved = _resolve_crop_path(crop_path, csv_path)
        crop = cv2.imread(str(resolved), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(f"cannot read crop image: {resolved}")
        rows.append(features(crop))

    X = np.vstack(rows).astype(np.float32, copy=False)
    y = labels.astype(np.int8, copy=False)
    if X.shape[0] != y.shape[0]:
        raise RuntimeError(
            f"feature/label row mismatch: {X.shape[0]} features, {y.shape[0]} labels"
        )
    if not np.all(np.isfinite(X)):
        raise RuntimeError("feature matrix contains NaN or infinite values")
    return X, y
