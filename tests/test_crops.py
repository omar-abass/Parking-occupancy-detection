"""Tests for spot ordering and cropping in src/crops.py.

`order_points` is pure Python, so those tests run in CI without OpenCV or
numpy. The warp itself is checked only where OpenCV exists, which is why the
notebook also verifies crops visually.
"""

import itertools
from datetime import date
from pathlib import Path
from types import SimpleNamespace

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


def test_label_of_maps_trainable_statuses():
    assert crops.label_of("occupied") == 1
    assert crops.label_of("not occupied") == 0
    with pytest.raises(ValueError, match="not a trainable"):
        crops.label_of("unknown")


def test_crop_filename_includes_lot_frame_and_spot():
    assert crops.crop_filename("pucpr", "2012-09-21_14_45_32.jpg", 12) == (
        "pucpr_2012-09-21_14_45_32_s12.png"
    )
    assert crops.crop_filename("ufpr04", "data/data_6/2012-12-29_09_55_05.jpg", 3) == (
        "ufpr04_2012-12-29_09_55_05_s3.png"
    )


def _quad(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _polyline(points, status, spot_id):
    return SimpleNamespace(points=[points], occupancy_status=status, space_id=spot_id)


def _sample(image_path, polylines):
    return SimpleNamespace(
        filepath=str(image_path),
        source="pucpr",
        date=date(2012, 9, 21),
        weather=SimpleNamespace(label="sunny"),
        parking_spaces=SimpleNamespace(polylines=polylines),
    )


def _write_image(path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    img = np.full((80, 120, 3), (90, 120, 140), dtype=np.uint8)
    img[10:30, 10:30] = (240, 240, 240)
    assert cv2.imwrite(str(path), img)
    return cv2


def test_build_crops_writes_the_contract_table(tmp_path):
    cv2 = _write_image(tmp_path / "2012-09-21_14_45_32.jpg")
    sample = _sample(
        tmp_path / "2012-09-21_14_45_32.jpg",
        [
            _polyline(_quad(0.0, 0.0, 0.5, 0.5), "occupied", 1),
            _polyline(_quad(0.5, 0.0, 1.0, 0.5), "not occupied", 2),
            _polyline(_quad(0.0, 0.5, 0.5, 1.0), "unknown", 3),
            SimpleNamespace(points=[[]], occupancy_status="not occupied", space_id=4),
        ],
    )

    rows = crops.build_crops(
        [sample], out_dir=tmp_path / "crops", csv_path=tmp_path / "crops.csv"
    )

    assert len(rows) == 2
    assert [row["label"] for row in rows] == [1, 0]
    assert [row["spot_id"] for row in rows] == [1, 2]
    assert [Path(row["crop_path"]).name for row in rows] == [
        "pucpr_2012-09-21_14_45_32_s1.png",
        "pucpr_2012-09-21_14_45_32_s2.png",
    ]
    assert all(row["lot"] == "pucpr" and row["weather"] == "sunny" for row in rows)
    assert all(row["date"] == "2012-09-21" for row in rows)

    for row in rows:
        png = Path(row["crop_path"])
        assert png.exists()
        assert cv2.imread(str(png)).shape == (config.CROP_SIZE, config.CROP_SIZE, 3)

    header = (tmp_path / "crops.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(crops.COLUMNS)


def test_build_crops_honours_per_image_and_is_deterministic(tmp_path):
    _write_image(tmp_path / "frame.jpg")
    sample = _sample(
        tmp_path / "frame.jpg",
        [
            _polyline(_quad(0.0, 0.0, 0.3, 0.3), "occupied", 1),
            _polyline(_quad(0.3, 0.0, 0.6, 0.3), "not occupied", 2),
        ],
    )

    first = crops.build_crops(
        [sample], per_image=1, out_dir=tmp_path / "a", csv_path=tmp_path / "a.csv"
    )
    second = crops.build_crops(
        [sample], per_image=1, out_dir=tmp_path / "a", csv_path=tmp_path / "a.csv"
    )

    assert len(first) == len(second) == 1
    assert first[0]["spot_id"] == second[0]["spot_id"]


def test_build_crops_refuses_to_overwrite_without_permission(tmp_path):
    _write_image(tmp_path / "frame.jpg")
    sample = _sample(
        tmp_path / "frame.jpg",
        [_polyline(_quad(0.0, 0.0, 0.3, 0.3), "occupied", 1)],
    )

    crops.build_crops([sample], out_dir=tmp_path / "c", csv_path=tmp_path / "c.csv")
    with pytest.raises(ValueError, match="overwrite=True"):
        crops.build_crops(
            [sample],
            out_dir=tmp_path / "c",
            csv_path=tmp_path / "c.csv",
            overwrite=False,
        )


def test_build_crops_raises_when_nothing_is_trainable(tmp_path):
    _write_image(tmp_path / "frame.jpg")
    sample = _sample(
        tmp_path / "frame.jpg",
        [_polyline(_quad(0.0, 0.0, 0.3, 0.3), "unknown", 1)],
    )

    with pytest.raises(ValueError, match="no crops built"):
        crops.build_crops(
            [sample], out_dir=tmp_path / "empty", csv_path=tmp_path / "empty.csv"
        )
