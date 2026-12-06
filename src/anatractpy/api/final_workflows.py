"""High-level anatomical and population workflows; legacy estimators remain intact."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
import nibabel as nib

from .tractography import _source, _curve
from .spatial import _grid, _participants, _staged
from .structural_connectivity import _atlas, _endpoint_labels
from ..population import engine, science
from ..population.files import digest


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def _read(path):
    return json.loads(Path(path).read_text())


@contextmanager
def _directory(output):
    out=Path(output).expanduser().absolute()
    if os.path.lexists(out): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    with tempfile.TemporaryDirectory(prefix='.atp-final-',dir=out.parent) as tmp:
        stage=Path(tmp)/'result'; stage.mkdir()
        yield stage
        # Reserve the destination without overwriting an existing directory.
        out.mkdir(); moved=[]
        try:
            for p in stage.iterdir():
                os.rename(p,out/p.name); moved.append(out/p.name)
        except BaseException:
            for p in moved:
                if p.is_dir(): shutil.rmtree(p)
                else: p.unlink()
            out.rmdir(); raise


def _tools(*names):
    missing=[name for name in names if shutil.which(name) is None]
    if missing: raise RuntimeError('Missing external commands: '+', '.join(missing))


def _positive(value, name):
    if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or value<1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _seed(value):
    if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or value<0:
        raise ValueError('seed must be a nonnegative integer')
    return int(value)


def _rows(sources,pattern):
    rows=[]
    for obj in _participants(sources,pattern):
        path=obj.path
        subject=re.search(r'(?:^|[/_])sub-([A-Za-z0-9]+)(?=[_/\.]|$)',str(path))
        session=re.search(r'(?:^|[/_])ses-([A-Za-z0-9]+)(?=[_/\.]|$)',str(path))
        subject='sub-'+subject.group(1) if subject else path.stem
        session='ses-'+session.group(1) if session else 'ses-unspecified'
        if any(c in subject for c in '|\n\r\t') or '|' in str(path): raise ValueError('Invalid identifier or path')
        before=digest(path)
        raw,ends=science.raw_tck(path)
        count=len(ends)
        # Validate the original vertices (not just the resampled ones).
        for i in range(count): _curve(science.vertices(raw,ends,i))
        del raw,ends
        if before!=digest(path): raise ValueError(f'Input changed during inspection: {path}')
        rows.append(dict(subject=subject,session=session,cohort='selected',bundle='THALtoBRAIN',count=count,tck=str(path),tck_sha256=before))
    if len(rows)<2: raise ValueError('At least two distinct participants are required')
    if len({r['subject'] for r in rows})!=len(rows): raise ValueError('Duplicate participant')
    return sorted(rows,key=lambda r:(r['subject'],r['session']))


def _check_rows(rows):
    for r in rows:
        if digest(Path(r['tck']))!=r['tck_sha256']: raise ValueError('Participant TCK changed: '+r['subject'])


def _thresholds(values,n):
    spec=values if isinstance(values,str) else ','.join(map(str,values))
    table=engine.threshold_table(spec,n)
    if not table: raise ValueError('Provide at least one threshold')
    return ','.join(t for t,_ in table)


def _geometry_in_grid(rows,reference):
    ref,inv=_grid(reference)
    for row in rows:
        raw,ends=science.raw_tck(Path(row['tck']),row['count'])
        for i in range(len(ends)):
            p=science.vertices(raw,ends,i)
            ijk=nib.affines.apply_affine(inv,p)
            if np.any(ijk<-.501) or np.any(ijk>np.asarray(ref.shape)-.499):
                raise ValueError('TCK vertices outside reference grid: '+row['subject'])
    return ref


def classify_streamlines(source,atlas,output,*,force=False):
    """One row per streamline; endpoints in stored order, undirected pair separate."""
    obj=_source(source); data,inv,_=_atlas(atlas)
    if Path(output).suffix.lower()!='.tsv': raise ValueError('Output must be TSV')
    n=assigned=0
    with _staged(output,[obj.path,Path(atlas).resolve()],force=force,suffix='.tsv') as tmp:
        with tmp.open('w',newline='') as f:
            w=csv.writer(f,delimiter='\t'); w.writerow(['streamline_index','endpoint_1','endpoint_2','label_low','label_high','status'])
            for i,curve in enumerate(obj.streamlines):
                p,_=_curve(curve); pair,inside=_endpoint_labels(p,data,inv)
                status='assigned' if inside.all() and pair.all() else 'outside_grid' if not inside.all() else 'background'
                lo,hi=sorted(map(int,pair)); n+=1; assigned+=status=='assigned'
                w.writerow([i,*map(int,pair),lo,hi,status])
    return dict(output=str(output),streamline_count=n,assigned_streamlines=assigned,unassigned_streamlines=n-assigned)


def nuclei_connections(source,atlas,output,*,labels,force=False):
    """Counts of undirected endpoint pairs incident on explicitly selected nucleus labels."""
    obj=_source(source); data,inv,available=_atlas(atlas)
    if Path(output).suffix.lower()!='.tsv': raise ValueError('Output must be TSV')
    labels=list(labels)
    if any(isinstance(x,bool) or not isinstance(x,(int,np.integer)) for x in labels): raise ValueError('Nucleus labels must be integers')
    selected=set(map(int,labels)); available=set(map(int,available))
    if not selected or not selected<=available: raise ValueError('Select existing positive nucleus labels')
    counts={(i,j):0 for i in selected for j in available}; n=assigned=0
    for curve in obj.streamlines:
        p,_=_curve(curve); pair,inside=_endpoint_labels(p,data,inv); n+=1
        if not inside.all() or not pair.all(): continue
        a,b=map(int,pair)
        if a in selected: counts[a,b]+=1
        if b in selected and b!=a: counts[b,a]+=1
        assigned+=a in selected or b in selected
    with _staged(output,[obj.path,Path(atlas).resolve()],force=force,suffix='.tsv') as tmp:
        with tmp.open('w',newline='') as f:
            w=csv.writer(f,delimiter='\t'); w.writerow(['nucleus_label','target_label','streamline_count'])
            w.writerows((a,b,counts[a,b]) for a,b in sorted(counts))
    return dict(output=str(output),streamline_count=n,nucleus_connected_streamlines=assigned,nuclei=sorted(selected),assignment='direct_endpoints')


def population_mean(sources,output,*,reference,mask,method='stratified',thresholds=(.5,.75,.9),mdf=4.,endpoint=6.,workers=1,seed=42,pattern='*.tck'):
    """Run the released estimator directly with auto-generated inputs; keep prepared caches for bootstrap."""
    _tools('tckmap'); workers=_positive(workers,'workers'); seed=_seed(seed)
    mdf=float(mdf); endpoint=float(endpoint)
    if method not in ('stratified','geometric','both') or not np.isfinite([mdf,endpoint]).all() or mdf<=0 or endpoint<0: raise ValueError('Invalid method or distances')
    reference=Path(reference).resolve(strict=True); mask=Path(mask).resolve(strict=True)
    rows=_rows(sources,pattern); spec=_thresholds(thresholds,len(rows)); ref=_geometry_in_grid(rows,reference)
    mask_data=engine.grid(mask,ref).get_fdata()
    if not np.isin(mask_data,[0,1]).all() or not mask_data.any(): raise ValueError('Expected nonempty binary brain mask')
    ref_sha,mask_sha=digest(reference),digest(mask)
    with _directory(output) as stage:
        with tempfile.TemporaryDirectory(prefix='atp-prep-',dir=stage) as tmp:
            scratch=Path(tmp); batches={}; science.load_matcher(science.matcher_path())
            for i,row in enumerate(rows):
                print(f'Preparing participant {i+1}/{len(rows)}',file=__import__('sys').stderr,flush=True)
                den=scratch/f'{i:06d}.nii.gz'
                if row['count']:
                    subprocess.run(['tckmap',row['tck'],str(den),'-template',str(reference),'-nthreads',str(workers),'-quiet'],check=True)
                else: engine.image_map(den,np.zeros(ref.shape),ref)
                row.update(density=str(den),density_sha256=digest(den))
                batches[i]=scratch/f'{i:06d}'
                engine.prepare_geometry(row,ref,batches[i])
            manifest=scratch/'rows.json'; _json(manifest,rows)
            engine.prepare_master(NS(out=stage/'prepared',reference=reference,mask=mask,manifest=manifest,bundle='THALtoBRAIN',cohort='selected',seed=seed),batches)
            _check_rows(rows)
            if digest(reference)!=ref_sha or digest(mask)!=mask_sha: raise ValueError('Reference or mask changed')
            # Native support calculates matches itself using the requested thresholds.
            engine.normative(NS(out=stage/'normative',prepared=stage/'prepared',reference=reference,mask=mask,method=method,mdf=mdf,endpoint=endpoint,workers=workers,thresholds=spec,matches=None,save_matches=method=='stratified'))
        _check_rows(rows)
        if digest(reference)!=ref_sha or digest(mask)!=mask_sha: raise ValueError('Reference or mask changed')
        metadata=dict(method=method,thresholds=spec.split(','),mdf=mdf,endpoint=endpoint,seed=seed,workers=workers,reference=str(reference),reference_sha256=ref_sha,mask=str(mask),mask_sha256=mask_sha,participants=[{k:r[k] for k in ('subject','session','tck','tck_sha256','count')} for r in rows],engine='0.6.2 population engine',legacy_bundle_key='THALtoBRAIN',prepared_anchors_sha256=digest(stage/'prepared/anchors.npz'),normative_anchors_sha256=digest(stage/'normative/anchors.npz'))
        # Bind presence/geometry/fit products to this run for bootstrap.
        metadata['bootstrap_files']={str(p.relative_to(stage)):digest(p) for folder in ('prepared','normative') for p in (stage/folder).rglob('*') if p.is_file() and p.suffix in ('.npy','.npz','.tsv','.json')}
        _json(stage/'workflow.json',metadata)
    return dict(output=str(output),participant_count=len(rows),method=method,thresholds=spec.split(','))


def consensus_spatial(sources,output,*,reference,pattern='*.tck',seed=42):
    """Historical balanced LOSO spatial consensus (fixed 50/75/90%)."""
    from ..population import products
    _tools('scil_tractogram_compute_density_map','scil_tractogram_project_map_to_streamlines','mrmath','mrconvert','mrcalc')
    seed=_seed(seed); reference=Path(reference).resolve(strict=True); rows=_rows(sources,pattern)
    _geometry_in_grid(rows,reference); sha=digest(reference)
    with _directory(output) as stage:
        quota=products.geomean(rows,reference,seed,stage/'consensus')
        _check_rows(rows)
        if digest(reference)!=sha: raise ValueError('Reference changed')
        _json(stage/'workflow.json',dict(reference=str(reference),reference_sha256=sha,seed=seed,rows=rows,quota=int(quota),thresholds=[.5,.75,.9],method='legacy balanced LOSO geometric mean'))
    return dict(output=str(output),participant_count=len(rows),quota_50=int(quota))


def centroid_population(consensus_dir,output):
    """Historical equal-participant centroids from a certified balanced T50 consensus."""
    from ..population import products
    root=Path(consensus_dir).resolve(strict=True); meta=_read(root/'workflow.json'); rows=meta['rows']; quota=int(meta['quota'])
    _check_rows(rows)
    t50=root/'consensus/Consensus_Geomean_50.tck'; cert=_read(root/'consensus/provenance.json')
    if digest(t50)!=cert['output_sha256'][t50.name]: raise ValueError('Consensus T50 checksum mismatch')
    if cert['signature']['input_tcks']!=[[r['subject'],r['session'],r['tck_sha256']] for r in rows]: raise ValueError('Consensus participant identity mismatch')
    if quota!=cert['historical_report']['bundles']['THALtoBRAIN']['thresholds']['0.50']['balanced_streamlines_per_subject']: raise ValueError('Consensus quota mismatch')
    with _directory(output) as stage:
        products.centroids(rows,t50,quota,stage/'centroids')
        _json(stage/'workflow.json',dict(consensus=str(root),consensus_sha256=digest(t50),participant_count=len(rows),quota=quota))
    return dict(output=str(output),participant_count=len(rows),quota_50=quota)


def bootstrap_population(population,output,*,fixed=1000,reconstruction=50,block_size=100):
    """Released fixed-anchor and full-reconstruction bootstrap on a population-mean run."""
    from ..population import bootstrap_fixed as bf, bootstrap_reconstruction as br
    root=Path(population).resolve(strict=True); meta=_read(root/'workflow.json')
    fixed=_positive(fixed,'fixed'); reconstruction=_positive(reconstruction,'reconstruction'); block_size=_positive(block_size,'block_size')
    _tools('tckmap')
    # The historical fixed bootstrap summary is designed for the validated Stratified model.
    if meta['method']!='stratified': raise ValueError('Bootstrap currently requires a stratified-only population-mean run')
    ref=Path(meta['reference']); prepared=root/'prepared'; norm=root/'normative'
    if digest(science.matcher_path())!=_read(norm/'provenance.json')['compiled_matcher_sha256']: raise ValueError('Compiled matcher differs from population run')
    if digest(ref)!=meta['reference_sha256'] or digest(prepared/'anchors.npz')!=meta['prepared_anchors_sha256'] or digest(norm/'anchors.npz')!=meta['normative_anchors_sha256']: raise ValueError('Population provenance mismatch')
    for name,checksum in meta['bootstrap_files'].items():
        if digest(root/name)!=checksum: raise ValueError('Changed normative cache: '+name)
    if not np.array_equal(np.load(prepared/'anchors.npz')['owners'],np.load(norm/'anchors.npz')['owners']): raise ValueError('Population anchor mismatch')
    with _directory(output) as stage:
        args=NS(prepared=prepared,normative=norm,reference=ref,variants=['stratified'],thresholds=tuple(meta['thresholds']),mdf=meta['mdf'],endpoint=meta['endpoint'],fixed_count=fixed,reconstruction_count=reconstruction)
        args.out=stage/'reference_maps'; br.reference(args); args.maps=args.out
        blocks=stage/'fixed_blocks'; blocks.mkdir(); paths=[]
        for first in range(1,fixed+1,block_size):
            args.first=first; args.replicates=min(block_size,fixed-first+1); args.out=blocks/f'block_{first:06d}'
            bf.fixed(args); paths.append(args.out)
        rec=stage/'reconstruction_blocks'; rec.mkdir(); reports=[(i,rec/f'rep_{i:06d}.json') for i in range(1,reconstruction+1)]
        br.reconstruction_batch(args,reports)
        args.out=stage/'summary'; args.out.mkdir(); bf.fixed_summary(paths,args); br.reconstruction_summary([p for _,p in reports],args)
        _json(stage/'workflow.json',dict(population=str(root),fixed=fixed,reconstruction=reconstruction,thresholds=meta['thresholds'],method='stratified'))
    return dict(output=str(output),fixed=fixed,reconstruction=reconstruction)


def qc_tractogram(source,*,reference=None):
    """Geometry summary with optional vertex FOV and streamline excursion counts."""
    from .tractogram import load
    obj=load(source); result=obj.summary(detailed=True)
    if reference is not None:
        ref,inv=_grid(reference); outside=total=affected=0
        for curve in obj.streamlines:
            p=np.asarray(curve,dtype=float)
            if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all(): continue
            ijk=nib.affines.apply_affine(inv,p); bad=((ijk<-.5)|(ijk>=np.asarray(ref.shape)-.5)).any(axis=1)
            total+=len(p); outside+=int(bad.sum()); affected+=int(bad.any())
        result.update(reference=str(reference),vertices_checked=total,outside_vertices=outside,streamlines_with_outside_vertices=affected)
    result['geometry_pass']=bool(result['invalid_streamlines']==0 and result['degenerate_streamlines']==0 and result['header_count_matches'] is not False and result.get('outside_vertices',0)==0)
    result['anatomical_validity_assessed']=False
    return result


def render_tractogram(source,output,*,reference=None,max_streamlines=2000,seed=42,force=False):
    """Three orthogonal RAS projections; optional central reference slices, not a 3D renderer."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    limit=_positive(max_streamlines,'max_streamlines'); rng=np.random.default_rng(_seed(seed)); obj=_source(source)
    chosen=[]; n=0
    for curve in obj.streamlines:
        p,_=_curve(curve); n+=1
        if len(chosen)<limit: chosen.append(p.copy())
        else:
            j=int(rng.integers(n))
            if j<limit: chosen[j]=p.copy()
    output=Path(output); fmt=output.suffix.lower().lstrip('.')
    if fmt not in ('png','svg','pdf'): raise ValueError('Output must be PNG, SVG or PDF')
    ref=None
    if reference is not None:
        ref,_=_grid(reference)
        # Reorient voxel axes, reject oblique/sheared geometry instead of misplacing the overlay.
        ref=nib.as_closest_canonical(ref); a=ref.affine[:3,:3]
        if not np.allclose(a,np.diag(np.diag(a)),rtol=0,atol=1e-5) or np.any(np.diag(a)<=0): raise ValueError('Reference for render must be axis-aligned in RAS; resample explicitly')
        data=ref.get_fdata(); origin=ref.affine[:3,3]; zoom=np.diag(a)
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    try:
        for ax,(i,j,k,title) in zip(axs,[(1,2,0,'Sagittal'),(0,2,1,'Coronal'),(0,1,2,'Axial')]):
            if ref is not None:
                sl=np.take(data,data.shape[k]//2,axis=k).T
                ext=[origin[i]-.5*zoom[i],origin[i]+(data.shape[i]-.5)*zoom[i],origin[j]-.5*zoom[j],origin[j]+(data.shape[j]-.5)*zoom[j]]
                ax.imshow(sl,origin='lower',extent=ext,cmap='gray',interpolation='nearest')
            if chosen:
                ax.add_collection(LineCollection([p[:,[i,j]] for p in chosen],linewidths=.45,alpha=.35,colors='tab:cyan')); ax.autoscale_view()
            ax.set_aspect('equal'); ax.set_title(title); ax.set_xlabel('RAS '+'XYZ'[i]+' (mm)'); ax.set_ylabel('RAS '+'XYZ'[j]+' (mm)')
        fig.suptitle(f'{len(chosen)} / {n} streamlines — projections (not slice intersections)'); fig.tight_layout()
        inputs=[obj.path]+([Path(reference).resolve()] if reference is not None else [])
        with _staged(output,inputs,force=force,suffix='.'+fmt) as tmp: fig.savefig(tmp,format=fmt,dpi=200)
    finally: plt.close(fig)
    return dict(output=str(output),streamline_count=n,displayed_streamlines=len(chosen),projection='orthogonal RAS projections')
