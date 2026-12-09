"""Region of interest: turn each spot polygon into a fixed-size crop."""

from __future__ import annotations

import math

from . import config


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
