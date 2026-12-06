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

def merge(sources):
    from .api.advanced import merge as operation
    return operation(sources)


def split(source, output, *, size):
    from .api.advanced import split as operation
    return operation(source, output, size=size)


def convert(source, output, *, reference=None, drop_metadata=False, force=False):
    from .api.advanced import convert as operation
    return operation(source, output, reference=reference, drop_metadata=drop_metadata, force=force)


def transform(source, *, affine, inverse=False):
    from .api.advanced import transform as operation
    return operation(source, affine=affine, inverse=inverse)

def match(query, reference, *, mdf=4.0, endpoint=6.0, batch_size=16384):
    from .api.geometry import match as operation
    return operation(query, reference, mdf=mdf, endpoint=endpoint, batch_size=batch_size)


def compare(a, b, *, mdf=4.0, endpoint=6.0, batch_size=16384):
    from .api.geometry import compare as operation
    return operation(a, b, mdf=mdf, endpoint=endpoint, batch_size=batch_size)


def cluster(source, output, *, distance=4.0, points=24):
    from .api.geometry import cluster as operation
    return operation(source, output, distance=distance, points=points)
