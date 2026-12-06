"""High-level geometric matching and clustering in common RAS+ mm space."""
from dataclasses import dataclass
from pathlib import Path
from itertools import islice
import csv
import json
import os
import tempfile

import numpy as np
from .tractography import _source, resample_curve, TractogramResult
from .advanced import _protect
from ..population import science


def _positive(value, name, *, zero=False):
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValueError(f'Invalid {name}')
    return value


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _sample(curve, points):
    out = resample_curve(curve, points)
    if np.max(np.abs(out)) > np.finfo(np.float32).max:
        raise ValueError('Coordinates exceed float32 range')
    return out.astype(np.float32)


def _batches(obj, points, size):
    stream = iter(obj.streamlines)
    while True:
        block = list(islice(stream, size))
        if not block:
            return
        yield np.ascontiguousarray([_sample(s, points) for s in block], dtype=np.float32)


def _matrix(obj, points, size):
    blocks = list(_batches(obj, points, size))
    return np.concatenate(blocks) if blocks else np.empty((0, points, 3), dtype=np.float32)


@dataclass
class MatchResult:
    """One nearest eligible reference per query; indices are zero-based."""
    query: Path
    reference: Path
    indices: np.ndarray
    distances: np.ndarray
    flipped: np.ndarray
    reference_count: int
    mdf: float
    endpoint: float

    def summary(self):
        valid = self.indices >= 0
        n = len(valid)
        count = int(valid.sum())
        d = self.distances[valid]
        return {'query': str(self.query), 'reference': str(self.reference),
                'query_count': n, 'reference_count': self.reference_count,
                'matched_count': count, 'unmatched_count': n-count,
                'coverage': count/n if n else None,
                'mean_mdf_mm': float(d.mean()) if count else None,
                'median_mdf_mm': float(np.median(d)) if count else None,
                'mdf_threshold_mm': self.mdf, 'endpoint_cap_mm': self.endpoint,
                'resampling_points': 24}

    def save(self, output, *, force=False):
        out = _protect(output, [self.query, self.reference])
        if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
        if not force and os.path.lexists(out): raise FileExistsError(out)
        fd, name = tempfile.mkstemp(prefix='.match-', dir=out.parent)
        try:
            with os.fdopen(fd, 'w', newline='') as handle:
                writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
                writer.writerow(['query_index', 'reference_index', 'mdf_mm', 'flipped'])
                for i, (j, d, flip) in enumerate(zip(self.indices, self.distances, self.flipped)):
                    writer.writerow([i, int(j) if j >= 0 else '', float(d) if j >= 0 else '', int(flip) if j >= 0 else ''])
            if force: os.replace(name, out)
            else: os.link(name, out)
        finally:
            Path(name).unlink(missing_ok=True)
        return out


def _match_objects(query, reference, mdf, endpoint, batch_size):
    points = science.N_POINTS
    if points != 24: raise RuntimeError('Unexpected native matching contract')
    matrix = _matrix(reference, points, batch_size)
    if len(matrix) > np.iinfo(np.int32).max:
        raise ValueError('Reference exceeds native index range')
    science.load_matcher(science.matcher_path())
    indices, distances, flipped = [], [], []
    with science.Tree(matrix) as tree:
        for block in _batches(query, points, batch_size):
            i, d, f = tree.query(block, mdf, endpoint)
            indices.append(i); distances.append(d); flipped.append(f)
    def joined(values, dtype):
        return np.concatenate(values) if values else np.empty(0, dtype=dtype)
    return MatchResult(query.path, reference.path, joined(indices, np.int32),
                       joined(distances, np.float64), joined(flipped, bool), len(matrix), mdf, endpoint)


def match(query, reference, *, mdf=4.0, endpoint=6.0, batch_size=16384):
    """Directional many-to-one matching; MDF < mdf and both endpoints <= endpoint.

    Files must already be aligned. Matching uses 24 arclength samples and
    the existing native engine. No registration or biological inference.
    """
    mdf = _positive(mdf, 'MDF threshold')
    endpoint = _positive(endpoint, 'endpoint cap', zero=True)
    batch_size = _integer(batch_size, 'batch_size', 1)
    return _match_objects(_source(query), _source(reference), mdf, endpoint, batch_size)


def compare(a, b, *, mdf=4.0, endpoint=6.0, batch_size=16384):
    """Bidirectional coverage and harmonic mean (not Dice or Jaccard)."""
    ab = match(a, b, mdf=mdf, endpoint=endpoint, batch_size=batch_size).summary()
    ba = match(b, a, mdf=mdf, endpoint=endpoint, batch_size=batch_size).summary()
    x, y = ab['coverage'], ba['coverage']
    harmonic = None if x is None or y is None else (2*x*y/(x+y) if x+y else 0.0)
    return {'a_to_b': ab, 'b_to_a': ba, 'harmonic_coverage': harmonic}


def cluster(source, output, *, distance=4.0, points=24):
    """QuickBundles on arclength-resampled curves, in input order.

    Produces cluster assignments and centroid geometry, not a population-balanced
    atlas. No endpoint cap. The full resampled array is held in memory.
    """
    from dipy.segment.clustering import QuickBundles
    from dipy.segment.featurespeed import IdentityFeature
    from dipy.segment.metricspeed import AveragePointwiseEuclideanMetric
    from importlib.metadata import version
    distance = _positive(distance, 'clustering distance')
    points = _integer(points, 'points', 2)
    obj = _source(source)
    out = Path(output).expanduser().absolute()
    if os.path.lexists(out): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    matrix = _matrix(obj, points, 16384)
    metric = AveragePointwiseEuclideanMetric(feature=IdentityFeature())
    clusters = QuickBundles(threshold=distance, metric=metric).cluster(matrix) if len(matrix) else []
    labels = np.full(len(matrix), -1, dtype=np.int64)
    centroids, sizes = [], []
    for index, group in enumerate(clusters):
        ids = np.asarray(group.indices, dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= len(matrix)) or np.any(labels[ids] != -1) or len(np.unique(ids)) != len(ids):
            raise RuntimeError('Invalid cluster assignments')
        labels[ids] = index
        sizes.append(len(ids)); centroids.append(group.centroid)
    if np.any(labels < 0): raise RuntimeError('Incomplete clustering')
    report = {'input': str(obj.path), 'output': str(out), 'streamline_count': len(matrix),
              'cluster_count': len(sizes), 'distance_mm': distance, 'points': points,
              'method': 'QuickBundles', 'dipy_version': version('dipy'), 'ordering': 'input',
              'cluster_sizes': sizes}
    with tempfile.TemporaryDirectory(prefix='.cluster-', dir=out.parent) as temp:
        stage = Path(temp)
        TractogramResult(obj, lambda: iter(centroids)).save(stage/'centroids.tck')
        with (stage/'assignments.tsv').open('w', newline='') as f:
            writer = csv.writer(f, delimiter='\t', lineterminator='\n')
            writer.writerow(['streamline_index', 'cluster_id'])
            writer.writerows(enumerate(labels.tolist()))
        with (stage/'clusters.tsv').open('w', newline='') as f:
            writer = csv.writer(f, delimiter='\t', lineterminator='\n')
            writer.writerow(['cluster_id', 'streamline_count']); writer.writerows(enumerate(sizes))
        (stage/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        out.mkdir()
        published = []
        try:
            for path in stage.iterdir():
                os.replace(path, out/path.name); published.append(path.name)
        except BaseException:
            for name in published: (out/name).unlink(missing_ok=True)
            out.rmdir(); raise
    return report
