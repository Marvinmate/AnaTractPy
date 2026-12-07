"""Sample a subject's FA map along streamlines in a common RAS+ mm frame."""
import csv
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from ..population import products
from ..population.science import raw_tck, save_tck, vertices


def _image(path):
    img = nib.load(str(path))
    if len(img.shape) != 3 or min(img.shape) < 1:
        raise ValueError('Expected a 3D NIfTI image')
    unit = img.header.get_xyzt_units()[0]
    if unit not in ('mm', 'unknown'):
        raise ValueError(f'Expected millimetres, not {unit}')
    if not np.isfinite(img.affine).all() or abs(np.linalg.det(img.affine[:3, :3])) < 1e-12:
        raise ValueError('Invalid image affine')
    return img


def _sample_points(curve, n):
    """Uniform arclength samples, including both endpoints; no geometry change."""
    if len(curve) < 2 or not np.isfinite(curve).all():
        return None
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve.astype(np.float64), axis=0), axis=1))]
    keep = np.r_[True, np.diff(lengths) > 0]
    if not np.isfinite(lengths[-1]) or lengths[-1] <= 0:
        return None
    t = np.linspace(0., lengths[-1], n)
    return np.column_stack([np.interp(t, lengths[keep], curve[keep, axis]) for axis in range(3)])


def _sample(raw, ends, data, affine, n):
    values = np.full(len(ends), np.nan)
    coverage = np.zeros(len(ends), dtype=np.int32)
    inv = np.linalg.inv(affine)
    # Same centring convention as population sampling for constant maps.
    finite = np.flatnonzero(np.isfinite(data.ravel()[:1024]))
    offset = float(data.flat[finite[0]]) if len(finite) else 0.
    data = data - offset
    for first in range(0, len(ends), 2048):
        indices, points = [], []
        for i in range(first, min(first + 2048, len(ends))):
            p = _sample_points(vertices(raw, ends, i), n)
            if p is not None:
                indices.append(i)
                points.append(p)
        if not indices:
            continue
        ijk = nib.affines.apply_affine(inv, np.asarray(points))
        samples = map_coordinates(data, ijk.reshape(-1, 3).T, order=1,
                                  mode='constant', cval=np.nan).reshape(-1, n) + offset
        valid = np.isfinite(samples) & (samples >= 0) & (samples <= 1 + 1e-12)
        ids = np.asarray(indices)
        coverage[ids] = valid.sum(axis=1)
        good = valid.all(axis=1)
        x = samples[good]
        values[ids[good]] = x[:, 0] + (x - x[:, :1]).mean(axis=1)
    return values, coverage


def _png(folder, img, raw, ends, labels, *, fa_background):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Patch

    data = img.get_fdata(dtype=np.float32)
    inv = np.linalg.inv(img.affine)
    # Field of view from physical image corners, not a fixed NIHPD camera.
    corners = np.array(np.meshgrid(*[[-.5, s-.5] for s in img.shape], indexing='ij')).reshape(3, -1).T
    world = nib.affines.apply_affine(img.affine, corners)
    lo, hi = world.min(0), world.max(0)
    center = (lo + hi) / 2
    extent = max(hi-lo) * 1.05
    vmin = 0.
    finite = data[np.isfinite(data) & (data > 0)]
    vmax = 1. if fa_background else (float(np.percentile(finite, 99)) if len(finite) else 1.)
    if vmax <= 0: vmax = 1.
    for plane, name in enumerate(('sagittal', 'coronal', 'axial')):
        x, y = [(1, 2), (0, 2), (0, 1)][plane]
        pos = np.linspace(-extent/2, extent/2, 700)
        xx, yy = np.meshgrid(pos, pos[::-1])
        grid = np.broadcast_to(center, (700, 700, 3)).copy()
        grid[:, :, x] += xx
        grid[:, :, y] += yy
        ijk = nib.affines.apply_affine(inv, grid).reshape(-1, 3)
        bg = map_coordinates(data, ijk.T, order=1, mode='constant', cval=0).reshape(700,700)
        fig = Figure(figsize=(8, 9), dpi=125, facecolor='black')
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes([.03, .12, .94, .83])
        e = [-extent/2, extent/2, -extent/2, extent/2]
        ax.imshow(bg, cmap='gray', vmin=vmin, vmax=vmax, extent=e, origin='upper')
        ax.set_xlim(e[:2]); ax.set_ylim(e[2:]); ax.set_aspect('equal'); ax.set_axis_off()
        fig.text(.5,.965, f'Streamline FA — {name} | {len(ends):,} streamlines',ha='center', color='white')
        handles = [Patch(facecolor=np.asarray(rgb)/255., label=label) for rgb,label in zip(products.COLORS.values(), products.FA_LABELS, strict=True)]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.025), ncol=3, frameon=False, labelcolor='white', fontsize=9)
        canvas.draw()
        # Draw bounded batches directly into the canvas, keeping the same
        # tangent-based shading principle as the population CPU renderer.
        for first in range(0,len(ends),256):
            for label,rgb in products.COLORS.items():
                group = [vertices(raw,ends,i) for i in range(first,min(first+256,len(ends))) if labels[i]==label]
                group = [p for p in group if len(p)>=2 and np.isfinite(p).all()]
                if not group: continue
                a,b = (np.concatenate([p[sl] for p in group]) for sl in (slice(None,-1),slice(1,None)))
                delta = b-a
                tangent = delta[:,plane]/np.maximum(np.linalg.norm(delta,axis=1),1e-8)
                light = .45+.55*np.sqrt(np.maximum(0,1-tangent*tangent))
                pts = np.stack([a[:,[x,y]],b[:,[x,y]]],axis=1)-center[[x,y]]
                lines = LineCollection(pts, colors=light[:,None]*np.array(rgb)[None,:]/255, alpha=.8, linewidths=.45)
                lines.set_transform(ax.transData)
                lines.set_clip_box(ax.bbox)
                lines.draw(canvas.get_renderer())
        # savefig would redraw the canvas and lose the manually rendered lines.
        from PIL import Image
        Image.fromarray(np.asarray(canvas.buffer_rgba())[:,:,:3].copy()).save(folder/f'streamfa_{name}.png')
        fig.clear()


def streamfa(source, fa, output, *, reference=None, points=24, png=True):
    """Export strict per-streamline FA means, classes and optional PNG projections.

    TCK and FA must already be registered in the same physical frame. No registration
    or harmonization is performed. Missing/out-of-range samples invalidate the mean.
    """
    from .final_workflows import _directory
    source, fa = Path(source).expanduser(), Path(fa).expanduser()
    if source.suffix.lower() != '.tck': raise ValueError('Expected a TCK input')
    if not isinstance(points, int) or points < 2: raise ValueError('points must be an integer >= 2')
    img = _image(fa)
    display = _image(reference) if reference is not None and png else img
    raw, ends = raw_tck(source)
    values, coverage = _sample(raw, ends, img.get_fdata(dtype=np.float64), img.affine, points)
    labels = np.asarray([products.fa_class(x) for x in values], dtype=str)
    counts = {label: int(np.count_nonzero(labels==label)) for label in products.COLORS}
    good = values[np.isfinite(values)]
    report = dict(input=str(source.resolve()), fa=str(fa.resolve()), reference=str(Path(reference).resolve()) if reference else None,
                  streamline_count=len(ends), valid_streamlines=len(good), missing_streamlines=len(ends)-len(good),
                  samples_per_streamline=points, sampling='uniform arclength including endpoints; trilinear; strict coverage',
                  space='RAS+ mm; registration must be verified by caller', fa_thresholds=list(products.FA_THRESHOLDS),
                  colors=products.COLORS, classes=counts,
                  raw_fa=dict(min=float(good.min()),max=float(good.max()),mean=float(good.mean()),median=float(np.median(good))) if len(good) else None,
                  quantiles={str(q):float(np.quantile(good,q)) if len(good) else None for q in (.01,.05,.25,.75,.95,.99)})
    with _directory(output) as out:
        shutil.copyfile(source,out/'streamfa.tck')
        products.write_scalars(out/'streamfa.tsf',ends,values)
        classes = out/'classes'; classes.mkdir()
        for label in products.COLORS:
            save_tck(classes/f'streamfa_{label}.tck',(vertices(raw,ends,int(i)) for i in np.flatnonzero(labels==label)))
        offsets = dict.fromkeys(products.COLORS,0)
        with (out/'streamfa.tsv').open('w',newline='') as f:
            writer = csv.writer(f,delimiter='\t')
            writer.writerow(('streamline_index','fa_raw_mean','fa_n_valid_samples','fa_n_samples','fa_class','class_tck_index'))
            for i,(v,c,label) in enumerate(zip(values,coverage,labels,strict=True)):
                writer.writerow((i,float(v) if np.isfinite(v) else 'NA',int(c),points,label,offsets[label]))
                offsets[label] += 1
        assert offsets == counts
        (out/'distribution.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if png:
            _png(out,display,raw,ends,labels,fa_background=reference is None)
    return report
