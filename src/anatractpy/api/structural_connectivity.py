"""Generic, endpoint-assigned structural connectivity in shared RAS+ mm."""
from pathlib import Path
import csv
import json
import os
import re
import tempfile

import numpy as np
import nibabel as nib

from .tractography import _source, _curve
from .spatial import _grid, _staged


def _atlas(path):
    img, inverse = _grid(path)
    data = img.get_fdata(dtype=np.float64)
    if (not np.isfinite(data).all() or np.any(data < 0)
            or np.any(data != np.floor(data)) or np.any(data >= 2**53)):
        raise ValueError('Atlas must contain nonnegative integer labels below 2**53')
    labels = np.unique(data).astype(np.int64)
    labels = labels[labels > 0]
    if not len(labels):
        raise ValueError('Atlas has no positive labels')
    return data.astype(np.int64), inverse, labels


def _endpoint_labels(points, data, inverse):
    coords = nib.affines.apply_affine(inverse, points[[0, -1]]) + .5
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite endpoint coordinates')
    inside = ((coords >= 0) & (coords < data.shape)).all(axis=1)
    labels = np.zeros(2, dtype=np.int64)
    ijk = np.floor(coords[inside]).astype(np.int64)
    labels[inside] = data[tuple(ijk.T)]
    return labels, inside


def _write_matrix(path, labels, matrix):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['label', *map(int, labels)])
        for label, row in zip(labels, matrix):
            writer.writerow([int(label), *[str(int(x)) if np.issubdtype(matrix.dtype,np.integer) else format(float(x),'.17g') for x in row]])


def _read_matrix(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    if not rows or len(rows[0]) < 2 or rows[0][0] != 'label':
        raise ValueError(f'Expected labeled CSV (label,ID,ID,...): {path}')
    try:
        labels = tuple(int(x) for x in rows[0][1:])
        row_ids = tuple(int(row[0]) for row in rows[1:])
        if row_ids != labels or len(set(labels)) != len(labels) or any(x <= 0 or x >= 2**53 for x in labels):
            raise ValueError('Inconsistent or duplicate label IDs')
        if any(len(row) != len(labels)+1 for row in rows[1:]):
            raise ValueError('Non-square matrix')
        matrix = np.asarray([[float(x) for x in row[1:]] for row in rows[1:]],dtype=np.float64)
    except (ValueError, IndexError, OverflowError) as exc:
        raise ValueError(f'Invalid matrix {path}: {exc}') from exc
    if not np.isfinite(matrix).all() or np.any(matrix < 0) or not np.array_equal(matrix,matrix.T):
        raise ValueError(f'Matrix must be finite, nonnegative and exactly symmetric: {path}')
    return labels,matrix


def connectome(source, atlas, output, *, force=False):
    """Undirected endpoint counts; background/out-of-grid endpoints unassigned.

    Input and atlas must already share physical RAS+ mm space. No radial
    endpoint search or anatomical registration. Diagonal counted once.
    """
    obj = _source(source)
    data,inverse,labels = _atlas(atlas)
    lookup = {int(x):i for i,x in enumerate(labels)}
    matrix = np.zeros((len(labels),len(labels)),dtype=np.int64)
    n=assigned=outside=background=self_edges=0
    for curve in obj.streamlines:
        points,_ = _curve(curve)
        pair, inside = _endpoint_labels(points,data,inverse)
        n += 1
        if not inside.all():
            outside += 1
            continue
        if not pair.all():
            background += 1
            continue
        i,j = (lookup[int(x)] for x in pair)
        matrix[i,j] += 1
        if i != j:
            matrix[j,i] += 1
        else:
            self_edges += 1
        assigned += 1
    output = Path(output)
    if output.suffix.lower() != '.csv':
        raise ValueError('Output must be a labeled .csv matrix')
    with _staged(output,[obj.path,Path(atlas).resolve()],force=force,suffix='.csv') as tmp:
        _write_matrix(tmp,labels,matrix)
    return {'output':str(output),'labels':labels.tolist(),'streamline_count':n,
            'assigned_streamlines':assigned,'unassigned_outside_grid':outside,
            'unassigned_background':background,'self_connections':self_edges,
            'assignment':'nearest_voxel_at_both_endpoints','symmetric':True}


def _matrix_paths(sources,pattern):
    if isinstance(sources,(str,Path)):
        p=Path(sources).expanduser()
        paths=sorted(p.glob(pattern)) if p.is_dir() else [p]
    else:
        paths=list(sources)
    if not paths:
        raise ValueError('No participant matrices found')
    seen=set(); subjects=set(); result=[]
    for value in paths:
        p=Path(value).expanduser().resolve(strict=True)
        if not p.is_file() or p.suffix.lower() != '.csv':
            raise ValueError(f'Expected a CSV file: {p}')
        stat=p.stat(); identity=(stat.st_dev,stat.st_ino)
        ids=set(re.findall(r'(?:^|[/_])sub-([A-Za-z0-9]+)(?=[_/\.]|$)',str(p)))
        if len(ids)>1:
            raise ValueError(f'Ambiguous participant: {p}')
        subject=next(iter(ids)) if ids else p.stem
        if identity in seen or subject in subjects:
            raise ValueError(f'Duplicate participant: {subject}')
        seen.add(identity); subjects.add(subject); result.append(p)
    return result


def connectome_mean(sources, output, *, pattern='*.csv', thresholds=(.5,.75,.9), positive_threshold=0.):
    """Equal-weight mean and prevalence of aligned, nonnegative matrices.

    The caller asserts one matrix per participant, identical atlas semantics,
    weighting and acquisition/processing conventions. No harmonization.
    """
    paths=_matrix_paths(sources,pattern)
    thresholds=tuple(float(x) for x in thresholds)
    positive_threshold=float(positive_threshold)
    if (not thresholds or len(set(thresholds))!=len(thresholds) or
        not all(np.isfinite(x) and 0 < x <= 1 for x in thresholds)):
        raise ValueError('Thresholds must be distinct fractions in (0, 1]')
    if not np.isfinite(positive_threshold) or positive_threshold<0:
        raise ValueError('Positive threshold must be finite and nonnegative')
    labels=None; mean=None; present=None
    for n,path in enumerate(paths,1):
        ids, matrix=_read_matrix(path)
        if labels is None:
            labels=ids; mean=np.zeros_like(matrix); present=np.zeros(matrix.shape,dtype=np.int64)
        elif ids != labels:
            raise ValueError('Region IDs and ordering must match exactly across matrices')
        mean += (matrix-mean)/n
        present += matrix>positive_threshold
    prevalence=present/len(paths)
    report={'participant_count':len(paths),'participants':[str(p) for p in paths],
            'labels':list(labels),'positive_threshold':positive_threshold,'thresholds':list(thresholds),
            'weighting':'equal_participant','harmonized':False,
            'consensus':'unconditional mean masked by inclusive participant prevalence'}
    out=Path(output).expanduser().absolute()
    if os.path.lexists(out): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    with tempfile.TemporaryDirectory(prefix='.atp-connectomes-',dir=out.parent) as stage:
        stage=Path(stage)
        _write_matrix(stage/'mean.csv',labels,mean)
        _write_matrix(stage/'presence.csv',labels,prevalence)
        for i,t in enumerate(thresholds,1):
            # float's repr uniquely identifies the supplied fraction.
            name=f'consensus_{str(t)}.csv'
            _write_matrix(stage/name,labels,np.where(prevalence>=t,mean,0.))
        (stage/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        out.mkdir(); published=[]
        try:
            for p in stage.iterdir():
                os.replace(p,out/p.name); published.append(out/p.name)
        except BaseException:
            for p in published: p.unlink(missing_ok=True)
            out.rmdir(); raise
    return dict(report,output=str(out))


def _selected_edges(matrix,top_k):
    if isinstance(top_k,(bool,np.bool_)) or not isinstance(top_k,(int,np.integer)) or top_k<0:
        raise ValueError('top_k must be a nonnegative integer')
    chosen=set()
    for i,row in enumerate(matrix):
        candidates=[j for j in range(len(row)) if i!=j and row[j]>0]
        candidates.sort(key=lambda j:(-row[j],j))
        for j in candidates[:top_k] if top_k else candidates:
            chosen.add((min(i,j),max(i,j)))
    return sorted(chosen)


def _names(path,labels):
    if path is None: return list(map(str,labels))
    with Path(path).open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f,delimiter='\t')
        if reader.fieldnames != ['id','name']:
            raise ValueError('Label TSV must have columns id and name')
        names={}
        for row in reader:
            key=int(row['id']); value=row['name'].strip()
            if key in names or not value: raise ValueError('Duplicate ID or empty name')
            names[key]=value
    if set(names)!=set(labels): raise ValueError('Label TSV IDs must match matrix IDs exactly')
    return [names[i] for i in labels]


def connectogram(matrix, output, *, top_k=12, labels=None, force=False):
    """Render union of strongest positive edges per node; diagonal omitted."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    ids,values=_read_matrix(matrix)
    names=_names(labels,ids)
    edges=_selected_edges(values,top_k)
    out=Path(output)
    if out.suffix.lower() not in ('.png','.svg','.pdf'):
        raise ValueError('Output must be PNG, SVG or PDF')
    angles=np.pi/2-2*np.pi*np.arange(len(ids))/len(ids)
    xy=np.column_stack((np.cos(angles),np.sin(angles)))
    max_value=max((values[i,j] for i,j in edges),default=1.)
    fig,ax=plt.subplots(figsize=(10,10))
    try:
        for i,j in sorted(edges,key=lambda ij:values[ij]):
            weight=float(values[i,j]/max_value)
            path=MPath([xy[i],(0.,0.),xy[j]],[MPath.MOVETO,MPath.CURVE3,MPath.CURVE3])
            ax.add_patch(PathPatch(path,facecolor='none',edgecolor='C0',alpha=.15+.65*weight,linewidth=.4+2.2*weight))
        ax.scatter(xy[:,0],xy[:,1],s=12,c='black',zorder=3)
        fontsize=max(4,min(10,600/max(len(ids),1)))
        for (x,y),name in zip(xy,names):
            ax.text(x*1.06,y*1.06,name,ha='left' if x>=0 else 'right',va='center',fontsize=fontsize)
        ax.set(xlim=(-1.5,1.5),ylim=(-1.2,1.2),aspect='equal')
        ax.axis('off')
        ax.set_title(f'Structural connectivity — {len(edges)} edges')
        inputs=[Path(matrix).resolve()]+([Path(labels).resolve()] if labels is not None else [])
        with _staged(out,inputs,force=force,suffix=out.suffix.lower()) as tmp:
            fig.savefig(tmp,format=out.suffix[1:].lower(),dpi=200,bbox_inches='tight')
    finally:
        plt.close(fig)
    return {'output':str(out),'node_count':len(ids),'edge_count':len(edges),'top_k_per_node':int(top_k),'diagonal_omitted':True}
