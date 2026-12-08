"""Per-crop features: edge density, intensity, LBP, HSV, HOG, blob ratio."""


def features(crop_bgr):
    """Return a 1D float vector, same length for every crop (~340-341 values).

    Planned parts: edge density (Canny + closing), gray mean/std, LBP
    histogram, HSV stats, HOG, and blob area ratio. TODO: implement.
    """
    raise NotImplementedError


def feature_matrix(crops_csv, with_clahe=True):
    """Build X (n_crops x n_features) and y from the crop table. TODO."""
    raise NotImplementedError
