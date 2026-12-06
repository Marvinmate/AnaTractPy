"""Generic voxelwise geometry and scalar sampling in shared RAS+ mm space."""
from pathlib import Path
from contextlib import contextmanager
import csv
import os
import re
import tempfile

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from .tractography import _source, _curve
from .advanced import _protect


def _grid(path):
    image = nib.load(str(path))
    if len(image.shape) != 3 or min(image.shape) < 1:
        raise ValueError('Reference must be a nonempty 3D image')
    if image.header.get_xyzt_units()[0] not in ('mm', 'unknown'):
        raise ValueError('Image spatial units must be mm or unspecified')
    affine = np.asarray(image.affine, dtype=np.float64)
    if not np.isfinite(affine).all() or not np.allclose(affine[3], [0,0,0,1], rtol=0, atol=1e-10):
        raise ValueError('Invalid image affine')
    try:
        inverse = np.linalg.inv(affine)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Singular image affine') from exc
    return image, inverse


def _indices(coords, shape):
    coords = np.asarray(coords, dtype=np.float64)
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite voxel coordinates')
    inside = ((coords >= 0) & (coords < shape)).all(axis=1)
    ijk = np.floor(coords[inside]).astype(np.int64)
    return np.ravel_multi_index(ijk.T, shape), inside


def _segment_indices(a, b, shape):
    """Half-open cells with positive-length crossings, after clipping."""
    delta = b - a
    if not np.any(delta):
        return np.empty(0, dtype=np.int64)
    lo, hi = 0., 1.
    for axis in range(3):
        if delta[axis] == 0:
            if not 0 <= a[axis] < shape[axis]:
                return np.empty(0, dtype=np.int64)
            continue
        t = sorted((-a[axis]/delta[axis], (shape[axis]-a[axis])/delta[axis]))
        lo, hi = max(lo,t[0]), min(hi,t[1])
        if hi <= lo:
            return np.empty(0, dtype=np.int64)
    cuts = [np.array([lo,hi])]
    for axis in range(3):
        if delta[axis] == 0:
            continue
        ends = sorted((a[axis]+lo*delta[axis], a[axis]+hi*delta[axis]))
        first = max(1,int(np.floor(ends[0]))+1)
        stop = min(shape[axis],int(np.ceil(ends[1])))
        t = (np.arange(first,stop,dtype=float)-a[axis])/delta[axis]
        cuts.append(t[(t>lo)&(t<hi)])
    cuts = np.unique(np.concatenate(cuts))
    mids = cuts[:-1]+np.diff(cuts)/2
    return _indices(a+mids[:,None]*delta,shape)[0]


def _streamline_indices(points, inverse, shape):
    vox = nib.affines.apply_affine(inverse,points)+.5
    stored,_ = _indices(vox,shape)
    pieces = [stored]
    pieces.extend(_segment_indices(a,b,shape) for a,b in zip(vox[:-1],vox[1:]))
    return np.unique(np.concatenate(pieces))


def _counts(obj, image, inverse, ends=False):
    data = np.zeros(image.shape,dtype=np.int64)
    flat = data.ravel()
    n = outside = 0
    for curve in obj.streamlines:
        points,_ = _curve(curve)
        n += 1
        if ends:
            ids,_ = _indices(nib.affines.apply_affine(inverse,points[[0,-1]])+.5,image.shape)
            np.add.at(flat,ids,1)
            outside += 2-len(ids)
        else:
            ids = _streamline_indices(points,inverse,image.shape)
            flat[ids] += 1
            outside += int(len(ids)==0)
    return data,n,outside


def _density_counts(obj, image, inverse):
    """Same phase-5 geometry, with the segment loop and deduplication in C++."""
    from . import _density
    data = np.zeros(image.shape, dtype=np.int64)
    n = outside = 0
    for curve in obj.streamlines:
        points, _ = _curve(curve)
        vox = np.ascontiguousarray(nib.affines.apply_affine(inverse, points) + .5,
                                   dtype=np.float64)
        visited = _density.accumulate(vox, data)
        n += 1
        outside += int(visited == 0)
    return data, n, outside

@contextmanager
def _staged(output, inputs, *, force=False, suffix):
    out = _protect(output,inputs)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    if not force and os.path.lexists(out): raise FileExistsError(out)
    fd,name = tempfile.mkstemp(prefix='.atp-spatial-',suffix=suffix,dir=out.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        if force: os.replace(tmp,out)
        else: os.link(tmp,out)
    finally:
        tmp.unlink(missing_ok=True)


def _write_map(data, image, output, inputs, force):
    output = Path(output)
    suffix = '.nii.gz' if output.name.endswith('.nii.gz') else '.nii' if output.name.endswith('.nii') else None
    if suffix is None: raise ValueError('Output must be .nii or .nii.gz')
    # Preserve the effective reference affine, without inherited scaling or intent.
    header = nib.Nifti1Header()
    header.set_data_dtype(data.dtype)
    header.set_xyzt_units('mm')
    product = nib.Nifti1Image(data,image.affine,header=header)
    product.set_sform(image.affine,code=2)
    with _staged(output,inputs,force=force,suffix=suffix) as tmp:
        nib.save(product,str(tmp))


def _count_map(source, output, reference, force, ends):
    obj = _source(source)
    image, inverse = _grid(reference)
    data,n,outside = (_counts(obj,image,inverse,True) if ends
                      else _density_counts(obj,image,inverse))
    if data.max() > np.iinfo(np.int32).max:
        raise ValueError('Voxel count exceeds int32 range')
    _write_map(data.astype(np.int32),image,output,[obj.path,Path(reference).resolve()],force)
    return {'output':str(output),'streamline_count':n,'nonzero_voxels':int(np.count_nonzero(data)),
            'out_of_grid_endpoints' if ends else 'streamlines_without_grid_overlap':outside,
            'measure':'endpoint_count' if ends else 'unique_streamlines_per_voxel'}


def density(source, output, *, reference, force=False):
    """Count each streamline once per crossed voxel; no registration."""
    return _count_map(source,output,reference,force,False)


def endpoints(source, output, *, reference, force=False):
    """Count both endpoints, including two in the same voxel; direction independent."""
    return _count_map(source,output,reference,force,True)


def _participants(sources, pattern):
    if isinstance(sources,(str,Path)):
        path=Path(sources).expanduser()
        paths=sorted(path.glob(pattern)) if path.is_dir() else [path]
    else:
        paths=list(sources)
    if not paths: raise ValueError('No participant tractograms found')
    seen=set(); subjects=set(); objs=[]
    for path in paths:
        obj=_source(path)
        stat=obj.path.stat(); identity=(stat.st_dev,stat.st_ino)
        # BIDS duplicate protection, including across different sessions.
        matches=re.findall(r'(?:^|[/_])sub-([A-Za-z0-9]+)(?=[_/\.]|$)',str(obj.path))
        if len(set(matches))>1: raise ValueError(f'Ambiguous participant ID: {obj.path}')
        subject=matches[0] if matches else obj.path.stem
        if identity in seen or subject in subjects: raise ValueError(f'Duplicate participant: {subject}')
        seen.add(identity); subjects.add(subject); objs.append(obj)
    return objs


def occurrence(sources, output, *, reference, pattern='*.tck', force=False):
    """Fraction of supplied participants with >=1 streamline in a voxel.

    One input file per participant, same bundle and coordinate space. A valid
    empty file contributes zero presence and remains in the denominator.
    Non-BIDS participant identity and cohort membership are caller assertions.
    """
    objs=_participants(sources,pattern)
    image,inverse=_grid(reference)
    count=np.zeros(image.shape,dtype=np.int64)
    empty=0
    for obj in objs:
        data,n,_=_density_counts(obj,image,inverse)
        count += data>0
        empty += int(n==0)
    values=(count/len(objs)).astype(np.float32)
    _write_map(values,image,output,[o.path for o in objs]+[Path(reference).resolve()],force)
    return {'output':str(output),'participant_count':len(objs),'empty_participants':empty,
            'participants':[str(o.path) for o in objs],'measure':'participant_fraction','range':[0,1]}


def _scalar_values(data, inverse, points, interpolation):
    vox=nib.affines.apply_affine(inverse,points)
    if interpolation=='nearest':
        ids,inside=_indices(vox+.5,data.shape)
        values=np.full(len(vox),np.nan)
        values[inside]=data[tuple(np.unravel_index(ids,data.shape))]
    else:
        # Interpolation only inside the convex hull of voxel centers.
        values=map_coordinates(data,vox.T,order=1,mode='constant',cval=np.nan,prefilter=False)
    values[~np.isfinite(values)]=np.nan
    return values


def sample(source, image=None, output=None, *, maps=None, interpolation='linear', stat='mean', missing='strict', force=False):
    """Sample stored vertices, not arc-length-weighted values.

    Nonfinite/out-of-grid samples are missing, never zero-filled. Strict
    statistics require every vertex to be valid; omit uses finite vertices.
    """
    if output is None: raise ValueError('An output TSV is required')
    if (image is None)==(maps is None): raise ValueError('Provide one image or a named map dictionary')
    if interpolation not in ('linear','nearest') or stat not in ('mean','median','std','min','max','pointwise') or missing not in ('strict','omit'):
        raise ValueError('Invalid sampling parameters')
    obj=_source(source)
    maps={'value':image} if image is not None else dict(maps)
    if not maps or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',name) for name in maps):
        raise ValueError('Metric names must be nonempty identifiers')
    images={}
    for name,path in maps.items():
        img,inv=_grid(path)
        images[name]=(img.get_fdata(dtype=np.float64),inv)
    n=0
    inputs=[obj.path]+[Path(path).resolve() for path in maps.values()]
    with _staged(output,inputs,force=force,suffix='.tsv') as tmp:
        with tmp.open('w',newline='') as handle:
            writer=csv.writer(handle,delimiter='\t',lineterminator='\n')
            if stat=='pointwise':
                writer.writerow(['streamline_index','point_index',*maps])
            else:
                writer.writerow(['streamline_index','point_count',*[col for name in maps for col in (f'{name}_{stat}',f'{name}_valid_points')]])
            for i,curve in enumerate(obj.streamlines):
                points,_=_curve(curve); n+=1
                values=[_scalar_values(data,inv,points,interpolation) for data,inv in images.values()]
                if stat=='pointwise':
                    for j,vals in enumerate(zip(*values)):
                        writer.writerow([i,j,*[float(v) if np.isfinite(v) else '' for v in vals]])
                else:
                    row=[i,len(points)]
                    for vals in values:
                        finite=vals[np.isfinite(vals)]
                        result='' if not len(finite) or (missing=='strict' and len(finite)!=len(vals)) else float(getattr(np,stat)(finite))
                        row.extend([result,len(finite)])
                    writer.writerow(row)
    return {'output':str(output),'streamline_count':n,'metrics':list(maps),'interpolation':interpolation,'statistic':stat,'missing_policy':missing,'sampling':'stored_vertices'}
