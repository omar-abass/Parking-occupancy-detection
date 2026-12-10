"""Tests for the CLAHE enhancement in src/preprocess.py.

The pixel test needs OpenCV, so it skips where CI has no ML stack; the input
check runs everywhere.
"""

import pytest

from src import preprocess


def test_enhance_rejects_missing_image():
    with pytest.raises(ValueError, match="empty image"):
        preprocess.enhance(None)


def test_enhance_keeps_shape_and_raises_contrast():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    # A narrow vertical gradient: CLAHE has something local to stretch.
    column = np.linspace(60, 90, 64, dtype=np.uint8)
    img = np.stack([np.tile(column, (64, 1))] * 3, axis=-1)

    out = preprocess.enhance(img)

    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, img)
    assert out.std() > img.std()
