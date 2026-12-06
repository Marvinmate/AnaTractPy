"""High-level tractogram merging, splitting, conversion and affine geometry."""
from pathlib import Path
from itertools import chain, islice
import os
import tempfile

import nibabel as nib
import numpy as np

from .tractogram import Tractogram, load
from .tractography import TractogramResult, _source, _curve


def _protect(output, sources):
    out = Path(output).expanduser().absolute()
    for src in sources:
        path = Path(src).resolve()
        if out.resolve() == path or (out.exists() and out.samefile(path)):
            raise ValueError('Input and output must be different files')
    return out


class MultiSourceResult(TractogramResult):
    def __init__(self, sources, factory):
        self.sources = tuple(sources)
        super().__init__(self.sources[0], factory)

    def save(self, output, *, force=False):
        _protect(output, [s.path for s in self.sources])
        return super().save(output, force=force)


def merge(sources):
    """Concatenate TCK curves in input order; no deduplication or registration."""
    if isinstance(sources, (str, Path, Tractogram)):
        raise ValueError('Provide a sequence of at least two TCK sources')
    objects = tuple(_source(s) for s in sources)
    if len(objects) < 2:
        raise ValueError('At least two tractograms are required')
    if len({s.path for s in objects}) != len(objects):
        raise ValueError('Duplicate input path')
    for i, obj in enumerate(objects):
        if any(obj.path.samefile(other.path) for other in objects[:i]):
            raise ValueError('Duplicate input file')
    return MultiSourceResult(objects, lambda: chain.from_iterable(s.streamlines for s in objects))


def split(source, output, *, size):
    """Split TCK into consecutive chunks of at most size streamlines."""
    obj = _source(source)
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError('Chunk size must be a positive integer')
    out = Path(output).expanduser().absolute()
    if os.path.lexists(out):
        raise FileExistsError(out)
    if not out.parent.is_dir():
        raise FileNotFoundError(out.parent)
    files = []
    counts = []
    # Stage every chunk before exposing any output. No existing directory is replaced.
    with tempfile.TemporaryDirectory(prefix='.split-', dir=out.parent) as stage:
        stage = Path(stage)
        iterator = iter(obj.streamlines)
        sentinel = object()
        while True:
            first = next(iterator, sentinel)
            if first is sentinel:
                break
            curves = chain([first], islice(iterator, int(size)-1))
            name = f'part_{len(files)+1:06d}.tck'
            record = TractogramResult(obj, lambda: curves).save(stage / name)
            files.append(name)
            counts.append(record['streamline_count'])
        out.mkdir()  # exclusive reservation; never overwrite a pre-existing directory
        published = []
        try:
            for name in files:
                os.replace(stage / name, out / name)
                published.append(name)
        except BaseException:
            for name in published:
                (out / name).unlink(missing_ok=True)
            out.rmdir()
            raise
    return {'output': str(out), 'streamline_count': sum(counts), 'part_count': len(files),
            'parts': [{'file': name, 'streamline_count': n} for name, n in zip(files, counts)]}


def transform(source, *, affine, inverse=False):
    """Apply a 4x4 source-RAS-mm to target-RAS-mm affine to TCK coordinates."""
    obj = _source(source)
    matrix = np.asarray(np.loadtxt(affine) if isinstance(affine, (str, Path)) else affine, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0,0,0,1], rtol=0, atol=1e-12):
        raise ValueError('Expected a finite 4x4 homogeneous affine matrix')
    matrix = matrix.copy()
    matrix[3] = [0,0,0,1]
    try:
        inv = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Singular affine') from exc
    if not np.isfinite(inv).all():
        raise ValueError('Non-finite inverse affine')
    if inverse:
        matrix = inv
    def generate():
        for points in obj.streamlines:
            p, _ = _curve(points)
            yield nib.affines.apply_affine(matrix, p)
    return TractogramResult(obj, generate)


def _trk_header(reference):
    img = nib.load(str(reference))
    if len(img.shape) != 3 or any(n < 1 or n > 32767 for n in img.shape):
        raise ValueError('TRK reference must be a nonempty 3D image with dimensions <= 32767')
    if img.header.get_xyzt_units()[0] not in ('mm', 'unknown'):
        raise ValueError('Reference spatial units must be mm (or unspecified)')
    affine = np.asarray(img.affine, dtype=np.float64)
    if affine.shape != (4,4) or not np.isfinite(affine).all() or not np.allclose(affine[3], [0,0,0,1]):
        raise ValueError('Invalid reference affine')
    try:
        np.linalg.inv(affine)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Singular reference affine') from exc
    codes = nib.aff2axcodes(affine)
    if any(c is None for c in codes):
        raise ValueError('Unknown reference axis orientation')
    header = nib.streamlines.TrkFile.create_empty_header()
    header['dimensions'] = np.asarray(img.shape, dtype=np.int16)
    header['voxel_sizes'] = nib.affines.voxel_sizes(affine).astype(np.float32)
    header['voxel_to_rasmm'] = affine.astype(np.float32)
    header['voxel_order'] = ''.join(codes).encode('ascii')
    return header


def convert(source, output, *, reference=None, drop_metadata=False, force=False):
    """Convert TCK/TRK geometry, explicitly authorizing TRK scalar loss."""
    obj = source if isinstance(source, Tractogram) else load(source)
    out = _protect(output, [obj.path] + ([reference] if reference is not None else []))
    target = out.suffix.lower().lstrip('.')
    if {obj.format, target} != {'tck', 'trk'}:
        raise ValueError('Conversion requires TCK to TRK or TRK to TCK')
    if obj.format == 'trk':
        if reference is not None:
            raise ValueError('Reference is only used for TCK to TRK')
        hdr = obj._file.header
        has_metadata = any(int(hdr.get(k, 0)) > 0 for k in ('nb_scalars_per_point', 'nb_properties_per_streamline'))
        if has_metadata and not drop_metadata:
            raise ValueError('TRK contains per-point or per-streamline metadata; use --drop-metadata to discard it')
        record = TractogramResult(obj, lambda: iter(obj.streamlines)).save(out, force=force)
        record['dropped_trk_metadata'] = has_metadata
        return record
    if drop_metadata:
        raise ValueError('drop_metadata is only applicable to TRK to TCK')
    if reference is None:
        raise ValueError('TCK to TRK requires a reference NIfTI image')
    if not out.parent.is_dir():
        raise FileNotFoundError(out.parent)
    if not force and os.path.lexists(out):
        raise FileExistsError(out)
    header = _trk_header(reference)
    def generate():
        for points in obj.streamlines:
            p, _ = _curve(points)
            if np.max(np.abs(p)) > np.finfo(np.float32).max:
                raise ValueError('Coordinate outside float32 range')
            q = p.astype(np.float32)
            _curve(q)
            yield q
    fd, name = tempfile.mkstemp(prefix='.'+out.stem+'-', suffix='.trk', dir=out.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        tractogram = nib.streamlines.LazyTractogram(streamlines=generate, affine_to_rasmm=np.eye(4))
        nib.streamlines.TrkFile(tractogram, header=header).save(str(tmp))
        # Reopen the produced header and payload before publication.
        check = load(tmp)
        count = sum(1 for p in check.streamlines if _curve(p))
        if force:
            os.replace(tmp, out)
        else:
            os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return {'output': str(out), 'streamline_count': count, 'reference': str(Path(reference).resolve())}
