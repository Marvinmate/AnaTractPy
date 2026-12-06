"""Generic, streaming TCK geometry operations (RAS+ mm)."""
from pathlib import Path
import os
import tempfile

import nibabel as nib
import numpy as np

from .tractogram import Tractogram, load
from ..population.science import save_tck


def _source(value):
    obj = value if isinstance(value, Tractogram) else load(value)
    if obj.format != 'tck':
        raise ValueError('Phase 2 geometry operations require TCK input; TRK metadata handling is not implemented yet')
    return obj


def _curve(points):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('Invalid streamline: expected at least two finite XYZ points')
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    if not np.isfinite(length) or length <= 0:
        raise ValueError('Degenerate or non-finite streamline length')
    return p, length


class TractogramResult:
    """A re-iterable lazy geometry result; write with save()."""
    def __init__(self, source, factory):
        self.source = source
        self._factory = factory

    @property
    def streamlines(self):
        return self._factory()

    def save(self, output, *, force=False):
        out = Path(output).expanduser().absolute()
        if out.suffix.lower() != '.tck':
            raise ValueError('Output must be a .tck file')
        if out.resolve() == self.source.path or (out.exists() and out.samefile(self.source.path)):
            raise ValueError('Input and output must be different files')
        if not out.parent.is_dir():
            raise FileNotFoundError(out.parent)
        if not force and os.path.lexists(out):
            raise FileExistsError(out)
        fd, name = tempfile.mkstemp(prefix='.' + out.stem + '-', suffix='.tck', dir=out.parent)
        os.close(fd)
        tmp = Path(name)
        count = 0

        def checked():
            nonlocal count
            for points in self.streamlines:
                p, _ = _curve(points)
                if np.max(np.abs(p)) > np.finfo(np.float32).max:
                    raise ValueError('Coordinates exceed TCK float32 range')
                q = p.astype(np.float32)
                _curve(q)  # catch precision-induced degeneracy before writing
                count += 1
                yield q

        try:
            save_tck(tmp, checked())
            if force:
                os.replace(tmp, out)
            else:
                # Atomic no-clobber publication, on a supporting filesystem.
                os.link(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
        return {'output': str(out), 'streamline_count': count}


def save(source, output, *, force=False):
    obj = _source(source)
    return TractogramResult(obj, lambda: iter(obj.streamlines)).save(output, force=force)


def filter_length(source, *, min_length=None, max_length=None):
    """Select curves with inclusive length bounds, in millimetres."""
    obj = _source(source)
    if min_length is None and max_length is None:
        raise ValueError('Provide at least one length bound')
    lo = 0.0 if min_length is None else float(min_length)
    hi = float('inf') if max_length is None else float(max_length)
    if not np.isfinite(lo) or lo < 0 or (max_length is not None and not np.isfinite(hi)) or hi < lo:
        raise ValueError('Invalid length bounds')

    def generate():
        for points in obj.streamlines:
            p, length = _curve(points)
            if lo <= length <= hi:
                yield p
    return TractogramResult(obj, generate)


def resample_curve(points, n_points):
    """Piecewise-linear arclength interpolation including both endpoints."""
    p, _ = _curve(points)
    if isinstance(n_points, (bool, np.bool_)) or not isinstance(n_points, (int, np.integer)) or n_points < 2:
        raise ValueError('Number of points must be an integer >= 2')
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 0]
    locations = np.linspace(0., d[-1], n_points)
    out = np.column_stack([np.interp(locations, d[keep], p[keep, axis]) for axis in range(3)])
    out[0], out[-1] = p[0], p[-1]
    return out


def resample(source, *, points=24):
    obj = _source(source)
    if isinstance(points, (bool, np.bool_)) or not isinstance(points, (int, np.integer)) or points < 2:
        raise ValueError('Number of points must be an integer >= 2')
    return TractogramResult(obj, lambda: (resample_curve(p, points) for p in obj.streamlines))


def _hits(coords, mask):
    """Coordinates in voxel-corner convention, half-open cells."""
    shape = np.asarray(mask.shape)
    inside = np.all((coords >= 0) & (coords < shape), axis=1)
    result = np.zeros(len(coords), dtype=bool)
    idx = np.floor(coords[inside]).astype(np.int64)
    result[inside] = mask[tuple(idx.T)]
    return result


def _segment_hits(a, b, mask):
    """Test positive-length intersections after clipping to image bounds."""
    delta = b - a
    if not np.any(delta):
        return False
    lo, hi = 0.0, 1.0
    shape = mask.shape
    for axis in range(3):
        if delta[axis] == 0:
            if not 0 <= a[axis] < shape[axis]:
                return False
            continue
        t = sorted((-a[axis] / delta[axis], (shape[axis] - a[axis]) / delta[axis]))
        lo, hi = max(lo, t[0]), min(hi, t[1])
        if hi <= lo:
            return False
    cuts = [np.array([lo, hi])]
    for axis in range(3):
        if delta[axis] == 0:
            continue
        ends = sorted((a[axis] + lo * delta[axis], a[axis] + hi * delta[axis]))
        first = max(1, int(np.floor(ends[0])) + 1)
        stop = min(shape[axis], int(np.ceil(ends[1])))
        planes = np.arange(first, stop, dtype=float)
        t = (planes - a[axis]) / delta[axis]
        cuts.append(t[(t > lo) & (t < hi)])
    cuts = np.unique(np.concatenate(cuts))
    mids = cuts[:-1] + np.diff(cuts) / 2
    return bool(_hits(a + mids[:, None] * delta, mask).any())


def _intersection_python(vox, support):
    """Original phase-2 intersection predicate, retained as the oracle."""
    return _hits(vox, support).any() or any(
        _segment_hits(a, b, support) for a, b in zip(vox[:-1], vox[1:])
    )


def _intersection_native(vox, support):
    """Preserve the stored-vertex check and accelerate only segment crossings."""
    if _hits(vox, support).any():
        return True
    # Preserve the Python path for exceptional affine results or empty grids.
    if min(support.shape) < 1 or not np.isfinite(vox).all():
        return _intersection_python(vox, support)
    from . import _density
    try:
        return _density.intersects(np.ascontiguousarray(vox, dtype=np.float64), support)
    except ValueError:
        return _intersection_python(vox, support)


def extract(source, *, mask, mode='intersection'):
    """Keep TCK curves touching a positive mask voxel or meeting endpoint criteria.

    Input and mask must already share physical RAS+ mm space. Intersection
    includes stored vertices and positive-length segment crossings; isolated
    boundary contacts between vertices do not count.
    """
    obj = _source(source)
    if mode not in {'intersection', 'endpoint', 'both-endpoints'}:
        raise ValueError('Invalid extraction mode')
    image = nib.load(str(mask))
    data = np.asanyarray(image.dataobj)
    if data.ndim != 3 or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError('Mask must be a finite non-negative 3D image')
    units = image.header.get_xyzt_units()[0]
    if units not in ('mm', 'unknown'):
        raise ValueError('Mask spatial units must be mm (or unspecified)')
    affine = np.asarray(image.affine, dtype=np.float64)
    if not np.isfinite(affine).all() or not np.allclose(affine[3], [0, 0, 0, 1]):
        raise ValueError('Invalid mask affine')
    try:
        inverse = np.linalg.inv(affine)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Singular mask affine') from exc
    support = np.ascontiguousarray(data > 0)

    def generate():
        for points in obj.streamlines:
            p, _ = _curve(points)
            if mode == 'intersection':
                vox = nib.affines.apply_affine(inverse, p) + 0.5
                hit = _intersection_native(vox, support)
            else:
                vox = nib.affines.apply_affine(inverse, p[[0, -1]]) + 0.5
                flags = _hits(vox, support)
                hit = flags.any() if mode == 'endpoint' else flags.all()
            if hit:
                yield p
    return TractogramResult(obj, generate)
