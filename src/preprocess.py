"""Enhancement: CLAHE on the lightness channel."""

import cv2


def enhance(img):
    """Return img with CLAHE applied to L in LAB (clipLimit=2.0, tiles 8x8).

    TODO: implement per crop, before saving. Keep the originals for E5.
    """
    raise NotImplementedError
