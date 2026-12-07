"""AnaTractPy: diffusion MRI and streamline processing in Python."""

__version__ = "0.7.1"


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

def density_map(source, output, *, reference, force=False):
    from .api.spatial import density as operation
    return operation(source, output, reference=reference, force=force)


def endpoints(source, output, *, reference, force=False):
    from .api.spatial import endpoints as operation
    return operation(source, output, reference=reference, force=force)


def occurrence(sources, output, *, reference, pattern='*.tck', force=False):
    from .api.spatial import occurrence as operation
    return operation(sources, output, reference=reference, pattern=pattern, force=force)


def sample(source, image=None, output=None, *, maps=None, interpolation='linear', stat='mean', missing='strict', force=False):
    from .api.spatial import sample as operation
    return operation(source, image, output, maps=maps, interpolation=interpolation, stat=stat, missing=missing, force=force)

def connectome(source, atlas, output, *, force=False):
    from .api.structural_connectivity import connectome as operation
    return operation(source, atlas, output, force=force)


def connectome_mean(sources, output, *, pattern='*.csv', thresholds=(.5,.75,.9), positive_threshold=0.):
    from .api.structural_connectivity import connectome_mean as operation
    return operation(sources, output, pattern=pattern, thresholds=thresholds, positive_threshold=positive_threshold)


def connectogram(matrix, output, *, top_k=12, labels=None, force=False):
    from .api.structural_connectivity import connectogram as operation
    return operation(matrix, output, top_k=top_k, labels=labels, force=force)

def microstructure_stats(metric, density, *, mask=None, missing='strict'):
    from .api.quantitative import microstructure_stats as operation
    return operation(metric, density, mask=mask, missing=missing)


def microstructure_mean(sources, output, *, reference, pattern='*.nii*', min_coverage=.9, positive_only=False):
    from .api.quantitative import microstructure_mean as operation
    return operation(sources, output, reference=reference, pattern=pattern, min_coverage=min_coverage, positive_only=positive_only)


def density_mean(sources, output, *, reference, pattern='*.nii*'):
    from .api.quantitative import density_mean as operation
    return operation(sources, output, reference=reference, pattern=pattern)

def nuclei_connections(*args, **kwargs):
    from .api.final_workflows import nuclei_connections as operation
    return operation(*args, **kwargs)

def classify_streamlines(*args, **kwargs):
    from .api.final_workflows import classify_streamlines as operation
    return operation(*args, **kwargs)

def population_mean(*args, **kwargs):
    from .api.final_workflows import population_mean as operation
    return operation(*args, **kwargs)

def consensus_spatial(*args, **kwargs):
    from .api.final_workflows import consensus_spatial as operation
    return operation(*args, **kwargs)

def centroid_population(*args, **kwargs):
    from .api.final_workflows import centroid_population as operation
    return operation(*args, **kwargs)

def bootstrap_population(*args, **kwargs):
    from .api.final_workflows import bootstrap_population as operation
    return operation(*args, **kwargs)

def qc_tractogram(*args, **kwargs):
    from .api.final_workflows import qc_tractogram as operation
    return operation(*args, **kwargs)

def render_tractogram(*args, **kwargs):
    from .api.final_workflows import render_tractogram as operation
    return operation(*args, **kwargs)

def streamfa(*args, **kwargs):
    from .api.streamfa import streamfa as operation
    return operation(*args, **kwargs)
