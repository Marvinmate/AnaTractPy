"""Generic quantitative maps; all images must already share a physical grid."""
from pathlib import Path
import json
import os
import re
import tempfile
import numpy as np
from .spatial import _grid, _write_map


def _aligned(path, reference):
    img, _ = _grid(path)
    if img.shape != reference.shape or not np.allclose(img.affine, reference.affine, rtol=0, atol=1e-5):
        raise ValueError(f'Image grid mismatch: {path}; resample explicitly first')
    return img.get_fdata(dtype=np.float64)


def _statistics(values, weights, missing):
    valid = np.isfinite(values)
    count = int(valid.sum())
    report = {'voxel_count':len(values),'valid_voxels':count,
              'coverage':count/len(values) if len(values) else None}
    x = values[valid]; w = weights[valid]
    ok = count > 0 and (missing == 'omit' or count == len(values))
    report.update(mean=None, std=None, density_weighted_mean=None, density_weighted_std=None)
    if ok:
        mean = float(x.mean())
        report.update(mean=mean,std=float(x.std()))
        if w.sum() > 0:
            w = w/w.sum(); mu = float(np.dot(x,w))
            report.update(density_weighted_mean=mu,density_weighted_std=float(np.sqrt(np.dot(w,(x-mu)**2))))
    return report


def microstructure_stats(metric, density, *, mask=None, missing='strict'):
    """Mean on positive density support, or supplied binary mask, and density-weighted mean."""
    if missing not in ('strict','omit'): raise ValueError('Invalid missing policy')
    img,_ = _grid(metric)
    data = img.get_fdata(dtype=np.float64)
    weights = _aligned(density,img)
    if not np.isfinite(weights).all() or (weights<0).any(): raise ValueError('Density must be finite and nonnegative')
    support = weights>0
    if mask is not None:
        m = _aligned(mask,img)
        if not np.isfinite(m).all() or not np.isin(m,[0,1]).all(): raise ValueError('Mask must be binary')
        support = m.astype(bool)
    result = _statistics(data[support],weights[support],missing)
    return dict(result,metric=str(metric),density=str(density),mask=str(mask) if mask is not None else None,
                missing_policy=missing,support='binary_mask' if mask is not None else 'positive_density',std_ddof=0)


def _paths(sources,pattern):
    if isinstance(sources,(str,Path)):
        p=Path(sources).expanduser(); paths=sorted(p.glob(pattern)) if p.is_dir() else [p]
    else: paths=list(sources)
    if not paths: raise ValueError('No participant images found')
    result=[]; identities=set(); subjects=set()
    for value in paths:
        p=Path(value).expanduser().resolve(strict=True)
        if not p.is_file() or not (p.name.endswith('.nii') or p.name.endswith('.nii.gz')): raise ValueError(f'Expected NIfTI: {p}')
        s=p.stat(); identity=(s.st_dev,s.st_ino)
        ids=set(re.findall(r'(?:^|[/_])sub-([A-Za-z0-9]+)(?=[_/\.]|$)',str(p)))
        if len(ids)>1: raise ValueError(f'Ambiguous participant: {p}')
        subject=next(iter(ids)) if ids else p.name.removesuffix('.gz').removesuffix('.nii')
        if identity in identities or subject in subjects: raise ValueError(f'Duplicate participant: {subject}')
        identities.add(identity); subjects.add(subject); result.append(p)
    return result


def _aggregate(arrays, shape, *, positive_only=False, density=False):
    count=np.zeros(shape,dtype=np.int64); mean=np.zeros(shape); m2=np.zeros(shape); present=np.zeros(shape,dtype=np.int64)
    for x in arrays:
        valid=np.isfinite(x)
        if density and (not valid.all() or np.any(x<0)): raise ValueError('Density maps must be finite and nonnegative')
        if positive_only: valid &= x>0
        count[valid]+=1
        delta=x[valid]-mean[valid]
        mean[valid]+=delta/count[valid]
        m2[valid]+=delta*(x[valid]-mean[valid])
        if density: present += x>0
    variance=np.divide(m2,count,out=np.zeros_like(m2),where=count>0)
    return count,mean,np.sqrt(np.maximum(variance,0)),present


def _cohort(sources, output, *, reference, pattern, min_coverage, positive_only, density):
    paths=_paths(sources,pattern); ref,_=_grid(reference)
    min_coverage=float(min_coverage)
    if not np.isfinite(min_coverage) or not 0<min_coverage<=1: raise ValueError('min_coverage must be in (0,1]')
    out=Path(output).expanduser().absolute()
    if os.path.lexists(out): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    count,mean,std,present=_aggregate((_aligned(p,ref) for p in paths),ref.shape,positive_only=positive_only,density=density)
    n=len(paths); coverage=count/n; valid=(coverage>=min_coverage)&(count>0)
    mean=np.where(valid,mean,np.nan); std=np.where(valid,std,np.nan)
    products={'mean.nii.gz':mean,'std.nii.gz':std,'coverage.nii.gz':coverage,'valid_count.nii.gz':count.astype(np.int32)}
    if density: products['occurrence.nii.gz']=present/n
    report={'participant_count':n,'participants':[str(p) for p in paths],'reference':str(reference),'min_coverage':min_coverage,
            'validity':'finite_nonnegative' if density else 'finite_positive' if positive_only else 'finite',
            'weighting':'equal_participant_per_valid_voxel','std_ddof':0,'harmonized':False,'measure':'density' if density else 'scalar'}
    with tempfile.TemporaryDirectory(prefix='.atp-quant-',dir=out.parent) as tmp:
        stage=Path(tmp)
        for name,data in products.items():
            _write_map(data if name=='valid_count.nii.gz' else data.astype(np.float32),ref,stage/name,[],False)
        (stage/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        out.mkdir(); published=[]
        try:
            for p in stage.iterdir():
                os.replace(p,out/p.name); published.append(out/p.name)
        except BaseException:
            for p in published: p.unlink(missing_ok=True)
            out.rmdir(); raise
    return dict(report,output=str(out))


def microstructure_mean(sources,output,*,reference,pattern='*.nii*',min_coverage=.9,positive_only=False):
    """Average one scalar map per participant; NaN denotes missing, zero is valid by default."""
    return _cohort(sources,output,reference=reference,pattern=pattern,min_coverage=min_coverage,positive_only=positive_only,density=False)


def density_mean(sources,output,*,reference,pattern='*.nii*'):
    """Average valid nonnegative density maps, including zeros; no count normalization."""
    return _cohort(sources,output,reference=reference,pattern=pattern,min_coverage=1.,positive_only=False,density=True)
