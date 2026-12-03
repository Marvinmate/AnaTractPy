"""Tiny paired live/archive NIHPD inputs for module integration tests. No research data."""
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def build(root):
    root = Path(root)
    archive = root / 'archive'
    root.mkdir(parents=True, exist_ok=True)
    affine = np.eye(4)
    shape = (32, 32, 32)
    ref, mask = (root / (x + '.nii.gz') for x in ('reference','mask'))
    for path in (ref,mask):
        nib.save(nib.Nifti1Image(np.ones(shape,np.uint8), affine), path)
    digests = {k:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in
               [('template_t1',ref),('template_mask',mask)]}
    info = archive / 'pipeline_info'
    dump(info/'parameters.json',dict(pipeline_version='1.2.0',analysis='thalamus_test',stub_run=False,cohort_id='Fixture'))
    dump(info/'analysis_manifest.json',dict(analysis='thalamus_test',template=dict(space='NIHPD'),
                global_connectome_name='THALtoBRAIN',resource_provenance=digests))
    rows, ledger = [], []
    for i, n in enumerate([6,8,10,12]):
        s, v = f'sub-{i+1:02d}', 'ses-baseline'
        meta = dict(subject=s,session=v)
        base = archive/'subjects'/s/v
        qc = base/'07_qc/subject_qc.json'
        dump(qc,dict(meta=meta,status='ok',warnings=[],errors=[]))
        inventory = base/'03_tractography/final_bundles/bundle_inventory.json'
        dump(inventory,dict(meta=meta,counts=dict(ATR=n)))
        metrics = {}
        for key in ('fa','md','rd','ad') if i < 3 else ():
            image = base/'06_mni_niphd'/'dti_metrics'/f'{s}_{v}_model-tensor_param-{key}_space-NIHPD_dwimap.nii.gz'
            image.parent.mkdir(parents=True,exist_ok=True)
            nib.save(nib.Nifti1Image(np.full(shape,0.15*(i+1),np.float64),affine),image)
            metrics[key]=str(image)
        for bundle in ('ATR','THALtoBRAIN'):
            stem = f'{s}_{v}_tract-{bundle}_space-NIHPD'
            d = base/'06_mni_niphd'
            p = d/'tractography'/(stem+'_tractogram.tck')
            p.parent.mkdir(parents=True,exist_ok=True)
            curves = []
            for j in range(n):
                x = np.linspace(2,22,7+j%3)
                offset = 15 if j==n-1 else (j%3)*0.4
                coords = np.stack([x, 3+np.sin(x/6)+offset+0.15*i, 5+i*0.3+0.3*(j%2)+x/8],axis=1)
                curves.append(np.asarray(coords[::-1] if (i+j)%2 else coords,dtype=np.float32))
            nib.streamlines.save(nib.streamlines.Tractogram(curves,affine_to_rasmm=affine),str(p))
            img = d/'density_maps'/(stem+'_density.nii.gz')
            img.parent.mkdir(exist_ok=True)
            density = np.zeros(shape,np.float32)
            for c in curves:
                density[tuple(np.rint(c).astype(int).T)] += 1
            nib.save(nib.Nifti1Image(density,affine), img)
            projection = d/'provenance'/(stem+'_projection.json')
            dump(projection,dict(meta=dict(meta,bundle_name=bundle,target_space='NIHPD')))
            rows.append(dict(meta,cohort='Fixture',bundle=bundle,tck=str(p),density=str(img),projection=str(projection),
                             qc=str(qc),bundle_inventory=str(inventory),**metrics))
        for branch in ('reference','tractography','microstructure'):
            ledger.append(dict(meta,branch=branch,status='COMPLETED'))
    dump(info/'observation_execution.json',dict(observations=ledger))
    dump(root/'records.json',rows)
    dump(root/'settings.json',dict(cohort_id='Fixture',bundles=['THALtoBRAIN']))
    return archive, ref, mask
