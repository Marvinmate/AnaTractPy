"""AnaTractPy: diffusion MRI and streamline processing in Python."""

__version__ = "0.7.0.dev0"


def load(path, *, lazy=True):
    """Load a TCK or TRK tractogram."""
    from .api.tractogram import load as _load
    return _load(path, lazy=lazy)


def extract(source, *, mask, mode="intersection"):
    from .api.tractography import extract as operation
    return operation(source, mask=mask, mode=mode)


def filter(source, *, min_length=None, max_length=None):
    from .api.tractography import filter_length
    return filter_length(source, min_length=min_length, max_length=max_length)


def resample(source, *, points=24):
    from .api.tractography import resample as operation
    return operation(source, points=points)
