"""Shared numerical methods for Population Mean, ported from the validated THALtoBRAIN run."""
import csv
import ctypes
import json
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
from numpy.ctypeslib import ndpointer


N_POINTS = 24
BLOCK = 262144
api = None


def matcher_path():
    """Return the C ABI library compiled when the platform wheel was built."""
    libraries = sorted(Path(__file__).parent.glob('_matcher*.so')) + sorted(Path(__file__).parent.glob('_matcher*.dylib'))
    if len(libraries) != 1:
        raise RuntimeError('Install the anatractpy platform wheel containing the compiled matcher')
    return libraries[0]


def load_matcher(library):
    global api
    filename = str(Path(library).resolve())
    if api is not None and api._name == filename:
        return
    api = ctypes.CDLL(filename)
    f32 = ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    f64 = ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    i64 = ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    i32 = ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    u8 = ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
    api.make_tree.argtypes = [f32, ctypes.c_int]
    api.make_tree.restype = ctypes.c_void_p
    api.destroy_tree.argtypes = [ctypes.c_void_p]
    api.destroy_tree.restype = None
    api.nearest64.argtypes = [ctypes.c_void_p, f32, ctypes.c_int, ctypes.c_double, ctypes.c_double, i32, f64, u8]
    api.nearest64.restype = None
    api.resample.argtypes = [f32, i64, ctypes.c_int, f32, f32]
    api.resample.restype = ctypes.c_int
    api.merge_runs.argtypes = [i64, i64, ctypes.c_int, i64, i64]
    api.merge_runs.restype = None


def validate_points(points):
    """Validate coordinates at the Python/C++ boundary with bounded memory."""
    if points.ndim != 3 or points.shape[1:] != (N_POINTS, 3):
        raise ValueError('Exact matching requires 24 ordered RAS+ points per streamline')
    for start in range(0, len(points), 4096):
        if not np.isfinite(points[start:start+4096]).all():
            raise ValueError('Streamline coordinates must be finite')


class Tree:
    def __init__(self, reference):
        self.reference = np.ascontiguousarray(reference, dtype=np.float32)
        validate_points(self.reference)
        self.tree = api.make_tree(self.reference, len(self.reference)) if len(self.reference) else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.tree:
            api.destroy_tree(self.tree)
            self.tree = None

    def query(self, query, radius, ends):
        query = np.ascontiguousarray(query, dtype=np.float32)
        validate_points(query)
        if not np.isfinite([radius, ends]).all() or radius <= 0 or ends < 0:
            raise ValueError('Invalid geometry, MDF radius or endpoint cap')
        n = len(query)
        ids = np.full(n, -1, np.int32)
        dist = np.full(n, np.inf, np.float64)
        flip = np.zeros(n, np.uint8)
        if self.tree and n:
            api.nearest64(self.tree, query, n, radius, ends, ids, dist, flip)
            # Final decision and reported distances use double precision.
            boundary = dist >= radius
            ids[boundary] = -1
            dist[boundary] = np.inf
            flip[boundary] = 0
        return ids, dist, flip.astype(bool)


def strata(points, lengths):
    points = np.asarray(points)
    lengths = np.asarray(lengths)
    validate_points(points)
    if lengths.shape != (len(points),) or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError('One finite positive length is required per streamline')
    ends = np.floor((points[:, [0, -1]] + 160) / 8).astype(np.int64)
    mid = np.floor((points[:, [11, 12]].mean(axis=1) + 160) / 12).astype(np.int64)
    length = np.floor(lengths / 8).astype(np.int64)
    if np.any((ends < 0) | (ends >= 64)) or np.any((mid < 0) | (mid >= 64)) or np.any(length >= 64):
        raise ValueError('A streamline lies outside the validated NIHPD stratum encoding')
    keys = (ends[..., 0] * 64 + ends[..., 1]) * 64 + ends[..., 2]
    result = np.minimum(keys[:, 0], keys[:, 1])
    for size, column in zip((18, 6, 6, 6, 6), (np.maximum(keys[:, 0], keys[:, 1]), length, *mid.T)):
        result = (result << size) + column
    return result


def mean_resample(curves):
    """Arclength reparameterization used to screen the emitted 24-vertex local means."""
    gaps = np.linalg.norm(np.diff(curves, axis=1), axis=2)
    distances = np.c_[np.zeros(len(curves)), np.cumsum(gaps, axis=1, dtype=np.float64)]
    result = np.empty_like(curves)
    for i, row in enumerate(distances):
        if row[-1] <= 0:
            raise ValueError('Degenerate local mean')
        samples = np.linspace(0, row[-1], 24)
        for axis in range(3):
            result[i, :, axis] = np.interp(samples, row, curves[i, :, axis])
    return result


def save_tck(path, curves):
    """Write ordinary float32 RAS-mm TCK, including an explicit EOF for an empty result."""
    with Path(path).open('wb') as output:
        count = 0
        def header(n):
            return f'mrtrix tracks\ncount: {n:020d}\ndatatype: Float32LE\nfile: . 128\nEND\n'.encode().ljust(128, b'\0')
        output.write(header(0))
        sep = np.full(3, np.nan, '<f4').tobytes()
        for curve in curves:
            output.write(np.asarray(curve, dtype='<f4', order='C').tobytes())
            output.write(sep)
            count += 1
        output.write(np.full(3, np.inf, '<f4').tobytes())
        output.seek(0)
        output.write(header(count))


def raw_tck(path, expected=None):
    """Read the in-file Float32 TCK encoding published by the individual NeuroLines process."""
    with Path(path).open('rb') as stream:
        if stream.readline() != b'mrtrix tracks\n':
            raise ValueError(f'Invalid TCK signature in {path}')
        header = {}
        while stream.tell() <= 1048576:
            line = stream.readline().strip()
            if line == b'END':
                break
            if b':' not in line:
                raise ValueError(f'Malformed TCK header in {path}')
            key, value = line.split(b':', 1)
            header[key] = value.strip()
        else:
            raise ValueError(f'Oversized or unterminated TCK header in {path}')
        location = header.get(b'file', b'').split()
        if len(location) != 2 or location[0] != b'.' or int(location[1]) < stream.tell():
            raise ValueError(f'Invalid or external TCK payload in {path}')
    dtype = {b'Float32LE': '<f4', b'Float32BE': '>f4'}.get(header.get(b'datatype'))
    if dtype is None:
        raise ValueError(f'Expected a NeuroLines float32 TCK in {path}')
    raw = np.memmap(path, dtype=dtype, mode='r', offset=int(location[1])).reshape(-1, 3)
    if not len(raw) or not np.isposinf(raw[-1]).all():
        raise ValueError(f'Missing end-of-file marker in {path}')
    ends = np.flatnonzero(np.isnan(raw[:, 0])).astype(np.int64)
    if (len(ends) and ends[-1] != len(raw) - 2) or (not len(ends) and len(raw) != 1):
        raise ValueError(f'Invalid final streamline in {path}')
    if not np.isnan(raw[ends]).all() or int(header.get(b'count', len(ends))) != len(ends):
        raise ValueError(f'Malformed separator or inconsistent TCK header count in {path}')
    if expected is not None and len(ends) != int(expected):
        raise ValueError(f'TCK payload count {len(ends)} differs from expected {expected} in {path}')
    return raw, ends


def vertices(raw, ends, local):
    start = int(ends[local-1]) + 1 if local else 0
    return raw[start:ends[local]]


def sort_strata(directory, counts, seed):
    """Exact original permutation and lexsort with on-disk runs, also for large cohorts."""
    directory = Path(directory)
    offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    n = int(offsets[-1])
    if n == 0:
        for name, dtype in (('keys', np.int64), ('order', np.int64), ('owners', np.int32)):
            np.save(directory/f'{name}.npy', np.empty(0, dtype=dtype))
        return
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        ties = np.memmap(Path(tmp)/'tie', dtype=np.int64, mode='w+', shape=(n,))
        for start in range(0, n, BLOCK):
            ties[start:start+BLOCK] = np.arange(start, min(n, start+BLOCK))
        np.random.default_rng(seed).shuffle(ties)
        runs = np.memmap(Path(tmp)/'run', dtype=np.int64, mode='w+', shape=(n, 3))
        for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
            keys = np.load(directory/f'{i:06d}'/'strata.npy', mmap_mode='r')
            ranks = ties[start:stop]
            perm = np.lexsort((ranks, keys))
            runs[start:stop, 0] = keys[perm]
            runs[start:stop, 1] = ranks[perm]
            runs[start:stop, 2] = start + perm
        keys_out = np.lib.format.open_memmap(directory/'keys.npy', mode='w+', dtype=np.int64, shape=(n,))
        order = np.lib.format.open_memmap(directory/'order.npy', mode='w+', dtype=np.int64, shape=(n,))
        api.merge_runs(runs, offsets, len(counts), keys_out, order)
        owners = np.lib.format.open_memmap(directory/'owners.npy', mode='w+',
                                           dtype=np.min_scalar_type(len(counts)-1), shape=(n,))
        for start in range(0, n, BLOCK):
            owners[start:start+BLOCK] = np.searchsorted(offsets, order[start:start+BLOCK], side='right')-1


class Population:
    """One cohort and bundle, with one participant geometry lazily mapped at a time."""
    def __init__(self, prepared):
        path = Path(prepared)
        load_matcher(matcher_path())
        self.seed = json.loads((path/'seed.json').read_text())['seed']
        with (path/'participants.tsv').open() as stream:
            self.rows = list(csv.DictReader(stream, delimiter='\t'))
        self.n = np.array([int(row['count']) for row in self.rows], dtype=np.int64)
        self.start = np.r_[0, self.n.cumsum()]
        self.geometry = [(path/f'{i:06d}'/'points.npy', path/f'{i:06d}'/'lengths.npy') for i in range(len(self.rows))]
        self.ordered = np.load(path/'order.npy', mmap_mode='r')
        self.keys = np.load(path/'keys.npy', mmap_mode='r')
        self.ordered_owner = np.load(path/'owners.npy', mmap_mode='r')

    def points(self, i):
        return np.load(self.geometry[i][0], mmap_mode='r')

    def select(self, weights, seed):
        weights = np.asarray(weights, np.int64)
        if weights.shape != self.n.shape or np.any(weights < 0) or not weights.sum():
            raise ValueError('Expected positive total participant multiplicity')
        mass = int(np.dot(self.n, weights))
        target = round(mass / int(weights.sum()))
        phase = np.random.default_rng(seed).random()
        ranks = (np.arange(target) + phase) * mass / target if target else np.empty(0)
        picked = np.empty(target, np.int64)
        if np.all(weights == 1):
            picked[:] = ranks.astype(np.int64)
        else:
            cumulative, first = 0, 0
            for start in range(0, len(self.ordered), BLOCK):
                part = weights[self.ordered_owner[start:start+BLOCK]].cumsum(dtype=np.int64)
                last = np.searchsorted(ranks, cumulative + part[-1], side='left')
                picked[first:last] = start + np.searchsorted(part, ranks[first:last]-cumulative, side='right')
                cumulative, first = cumulative + part[-1], last
            if first != target:
                raise ValueError('Incomplete systematic draw')
        g = self.ordered[picked]
        if len(np.unique(g)) != target:
            raise ValueError('Systematic draw contains duplicate source anchors')
        owner = self.ordered_owner[picked].astype(np.int32)
        local = (g-self.start[owner]).astype(np.int32)
        z = np.empty((target, 24, 3), np.float32)
        lengths = np.empty(target, np.float32)
        for i in np.unique(owner):
            take = np.flatnonzero(owner == i)
            z[take] = self.points(i)[local[take]]
            lengths[take] = np.load(self.geometry[i][1], mmap_mode='r')[local[take]]
        return dict(z=z, owners=owner, local=local, keys=self.keys[picked], lengths=lengths)
