"""Public high-level AnaTractPy API."""

from .tractogram import Tractogram, load

from .tractography import TractogramResult, extract, filter_length, resample, save

__all__ = ["Tractogram", "load", "TractogramResult", "extract", "filter_length", "resample", "save"]

from .advanced import merge, split, convert, transform

__all__ += ["merge", "split", "convert", "transform"]

from .geometry import MatchResult, match, compare, cluster

__all__ += ["MatchResult", "match", "compare", "cluster"]

from .spatial import density, endpoints, occurrence, sample

__all__ += ["density", "endpoints", "occurrence", "sample"]

from .structural_connectivity import connectome, connectome_mean, connectogram

__all__ += ["connectome", "connectome_mean", "connectogram"]

from .quantitative import microstructure_stats, microstructure_mean, density_mean

__all__ += ["microstructure_stats", "microstructure_mean", "density_mean"]

from .final_workflows import nuclei_connections, classify_streamlines, population_mean, consensus_spatial, centroid_population, bootstrap_population, qc_tractogram, render_tractogram

__all__ += ['nuclei_connections', 'classify_streamlines', 'population_mean', 'consensus_spatial', 'centroid_population', 'bootstrap_population', 'qc_tractogram', 'render_tractogram']

from .streamfa import streamfa

__all__ += ["streamfa"]
