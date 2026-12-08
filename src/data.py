"""Dataset loading and sampling: PKLot via FiftyOne."""

from . import config


def _use_project_store():
    """Keep downloaded media inside this project's data/ folder."""
    import fiftyone as fo

    fo.config.default_dataset_dir = str(config.DATA)


def _load(name, max_samples=None, overwrite=False):
    from fiftyone.utils.huggingface import load_from_hub

    _use_project_store()
    kwargs = {"name": name, "overwrite": overwrite}
    if max_samples is not None:
        kwargs["max_samples"] = max_samples
    return load_from_hub("Voxel51/PKLot", **kwargs)


def load_sample(max_samples=300, overwrite=True):
    """Load a small PKLot sample (fast, for development)."""
    return _load("PKLot-sample", max_samples=max_samples, overwrite=overwrite)


def load_full(overwrite=False):
    """Load the whole PKLot dataset (~4 GB, goes to data/huggingface/).

    Pass overwrite=True to replace a previous partially imported dataset.
    """
    return _load("PKLot", overwrite=overwrite)


def sample_images(ds, per_lot=400, seed=config.SEED):
    """Pick ~per_lot images from every lot, spread over days and weather.

    TODO: implement. Don't take the first rows (one lot, one day).
    """
    raise NotImplementedError
