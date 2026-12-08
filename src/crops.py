"""Region of interest: turn each spot polygon into a fixed-size crop."""

from . import config


def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    TODO: implement. Check on 20 random crops that nothing is mirrored.
    """
    raise NotImplementedError


def crop_spot(img, pts, size=config.CROP_SIZE):
    """Perspective-warp one spot polygon into a size x size BGR crop."""
    raise NotImplementedError
