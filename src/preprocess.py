"""Enhancement: CLAHE on the lightness channel."""


def enhance(img):
    """Return img with CLAHE applied to L in LAB (clipLimit=2.0, tiles 8x8).

    Applied per crop before saving. Pass ``apply_enhance=False`` to
    ``crops.build_crops`` to keep an unenhanced copy for experiment E5.
    """
    if img is None:
        raise ValueError("enhance got an empty image")

    import cv2

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)
