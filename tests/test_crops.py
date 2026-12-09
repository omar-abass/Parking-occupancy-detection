"""Tests for spot ordering and cropping in src/crops.py.

`order_points` is pure Python, so those tests run in CI without OpenCV or
numpy. The warp itself is checked only where OpenCV exists, which is why the
notebook also verifies crops visually.
"""

import itertools

import pytest

from src import config, crops

# TL, TR, BR, BL, deliberately tilted so an x + y sort still works but a
# mirrored or rotated order does not.
QUAD = [(1, 2), (11, 1), (12, 9), (2, 10)]
EXPECTED = [(1.0, 2.0), (11.0, 1.0), (12.0, 9.0), (2.0, 10.0)]


@pytest.mark.parametrize("permutation", list(itertools.permutations(QUAD)))
def test_order_points_is_permutation_invariant(permutation):
    assert crops.order_points(permutation) == EXPECTED


def test_order_points_normalises_clockwise_input():
    clockwise = list(reversed(QUAD))
    assert crops.order_points(clockwise) == EXPECTED


def test_order_points_keeps_float_and_negative_coordinates():
    assert crops.order_points([(-1.5, -2.5), (8.5, -1.5), (9.5, 6.5), (-0.5, 7.5)]) == [
        (-1.5, -2.5),
        (8.5, -1.5),
        (9.5, 6.5),
        (-0.5, 7.5),
    ]


def test_order_points_rejects_wrong_point_count():
    for points in ([], [(0, 0)], [(0, 0), (1, 0), (1, 1)]):
        with pytest.raises(ValueError, match="needs 4 points"):
            crops.order_points(points)


def test_order_points_rejects_duplicate_corners():
    with pytest.raises(ValueError, match="duplicate corner"):
        crops.order_points([(0, 0), (0, 0), (1, 1), (0, 1)])


def test_crop_spot_rejects_missing_image_and_tiny_size():
    with pytest.raises(ValueError, match="empty image"):
        crops.crop_spot(None, QUAD)
    with pytest.raises(ValueError, match="at least 2"):
        crops.crop_spot(object(), QUAD, size=1)


def test_crop_spot_keeps_the_source_orientation():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:50, :50] = (0, 0, 255)      # top-left red
    img[:50, 50:] = (0, 255, 0)      # top-right green
    img[50:, 50:] = (255, 0, 0)      # bottom-right blue
    img[50:, :50] = (255, 255, 255)  # bottom-left white

    crop = crops.crop_spot(img, [(0, 0), (99, 0), (99, 99), (0, 99)])

    assert crop.shape == (config.CROP_SIZE, config.CROP_SIZE, 3)
    assert crop.dtype == np.uint8

    def patch(rows, cols):
        return crop[rows, cols].reshape(-1, 3).mean(axis=0)

    assert patch(slice(8, 24), slice(8, 24)) == pytest.approx([0, 0, 255], abs=8)
    assert patch(slice(8, 24), slice(40, 56)) == pytest.approx([0, 255, 0], abs=8)
    assert patch(slice(40, 56), slice(40, 56)) == pytest.approx([255, 0, 0], abs=8)
    assert patch(slice(40, 56), slice(8, 24)) == pytest.approx([255, 255, 255], abs=8)
