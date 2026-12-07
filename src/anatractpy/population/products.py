"""Population-specific T50 clustering and raw microstructure on matched trajectories."""
import csv
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from dipy.segment.clustering import QuickBundles
from dipy.segment.featurespeed import IdentityFeature
from dipy.segment.metricspeed import AveragePointwiseEuclideanMetric
from dipy.tracking.streamline import set_number_of_points

from anatractpy.consensus_diagnostics import annotate_and_write, centroid_report

from . import engine
from .science import Population, raw_tck, save_tck, vertices

LEVELS = (50, 75, 90)
METRICS = ('fa', 'md', 'rd', 'ad')
# Display-only bins in raw FA units; never filter or rescale the scientific values.
FA_THRESHOLDS = (.375, .400, .425, .450)
FA_CLASSES = ('purple', 'blue', 'teal', 'green', 'yellow')
COLORS = dict(zip(FA_CLASSES + ('white',), (
    (68,1,84), (59,82,139), (33,145,140),
    (94,201,98), (253,231,37), (255,255,255))))
FA_LABELS = (
    f'FA < {FA_THRESHOLDS[0]:.3f}',
    *(f'{a:.3f} ≤ FA < {b:.3f}' for a,b in zip(FA_THRESHOLDS,FA_THRESHOLDS[1:])),
    f'FA ≥ {FA_THRESHOLDS[-1]:.3f}', 'FA missing')
# Historic exports use different meanings for the shared blue/green/yellow names.
LEGACY_COLORS = dict(gray=(128,128,128), yellow=(255,223,0), green=(50,205,50),
                     blue=(40,120,255), white=(255,255,255))
LEGACY_FA_LABELS = ('FA < 0.30', '0.30 ≤ FA < 0.35', '0.35 ≤ FA < 0.40',
                    'FA ≥ 0.40', 'FA missing')


def ordered_source_blocks(path, quota, rows):
    """Verify each archived curve is an ordered member of its declared subject block."""
    archived, boundaries = raw_tck(path,quota*len(rows))
    for i,row in enumerate(rows):
        source, ends = raw_tck(row['tck'],row['count'])
        examined = 0
        for k in range(i*quota,(i+1)*quota):
            candidate = vertices(archived,boundaries,k)
            while examined<len(ends):
                original = vertices(source,ends,examined)
                examined += 1
                if original.shape==candidate.shape and np.array_equal(original,candidate):
                    break
            else:
                return False
    return True


def sum_binary_images(images, output):
    # Integer sums below 2**24 are exact in float32, irrespective of grouping.
    if not images or len(images) >= 2**24:
        raise ValueError('Population outside the exact float32 binary count range')
    current = list(images)
    level = 0
    while True:
        partials = []
        for first in range(0,len(current),64):
            partial = output.parent/f'sum_{level}_{first}.nii.gz'
            batch = current[first:first+64]
            command = (['mrmath',*map(str,batch),'sum',str(partial)] if len(batch)>1 else
                       ['mrconvert',str(batch[0]),str(partial)])
            subprocess.run([*command,'-datatype','float32','-quiet'],check=True)
            partials.append(partial)
        if len(partials)==1:
            shutil.copyfile(partials[0],output)
            return
        current = partials
        level += 1


def geomean(rows, ref, seed, folder, archive=None, *, historical_report=None, historical_tracks=(), certificates=()):
    if archive:
        cohort = archive / 'cohort'
        historical_report = cohort / 'provenance/cohort_tractograms_summary.json'
        historical_tracks = (cohort / 'tractograms').glob('*.tck')
        certificates = cohort.glob('population_tractograms/*/four_representations/THALtoBRAIN/Consensus_Geomean')

    with TemporaryDirectory(prefix='spatial_consensus-', dir=folder.parent) as tmp:
        return _geomean(rows, ref, seed, folder, historical_report, historical_tracks, certificates, Path(tmp).resolve())


def _geomean(rows, ref, seed, folder, historical_report, historical_tracks, certificates, scratch):
    from anatractpy import consensus
    name = 'THALtoBRAIN'
    identities = [(r['subject'], r['session']) for r in rows]
    counts = dict(zip(identities, (r['count'] for r in rows)))
    tracks = {track.name: track for track in historical_tracks}
    report = 'provenance/cohort_tractograms_summary.json'
    reused = False
    signature = dict(space='NIHPD', reference_sha256=engine.digest(ref), seed=seed,
                     thresholds=list(LEVELS), algorithm_sha256=engine.digest(consensus.__file__),
                     input_tcks=[[r['subject'],r['session'],r['tck_sha256']] for r in rows])
    for directory in sorted(certificates):
        certificate = directory/'provenance.json'
        if not certificate.is_file():
            continue
        saved = json.loads(certificate.read_text())
        if saved.get('signature') != signature:
            continue
        files = [certificate.parent/f'Consensus_Geomean_{t}.tck' for t in LEVELS]
        if all(f.is_file() and engine.digest(f)==saved['output_sha256'].get(f.name) for f in files):
            folder.mkdir()
            for f in files:
                shutil.copyfile(f,folder/f.name)
            annotate_and_write(saved['historical_report'], folder/'consensus_quota_diagnostics.tsv', bundle_name=name)
            engine.write_json(folder/'provenance.json',{**saved,'reused_from_archive':True,'verification':'SHA-256'})
            return saved['historical_report']['bundles'][name]['thresholds']['0.50']['balanced_streamlines_per_subject']
    legacy = {}
    if historical_report and historical_report.is_file():
        info = json.loads(historical_report.read_text())
        bundle = info['bundles'].get(name, {})
        total = {tuple(json.loads(k)): v for k,v in bundle.get('input_streamlines_per_subject', {}).items()}
        # Only the immutable publication that supplied every input is eligible for reuse.
        reused = (info.get('method') == 'leave-one-observation-out_geometric_mean_occurrence'
                  and info.get('random_seed') == seed and counts == total and
                  info.get('thresholds') == [.5,.75,.9] and bundle.get('status') == 'completed')
        if reused:
            for t in LEVELS:
                entry = bundle['thresholds'].get(f'{t/100:.2f}', {})
                quota = entry.get('balanced_streamlines_per_subject')
                qualifying = {tuple(json.loads(k)):v for k,v in entry.get('qualifying_per_subject',{}).items()}
                valid = (set(qualifying)==set(counts) and all(0<=v<=counts[k] for k,v in qualifying.items())
                         and quota==min(qualifying.values()) and entry.get('status')==('completed' if quota else 'skipped'))
                if not valid or entry.get('final_streamline_count') != quota * len(rows):
                    reused = False
                    break
                if quota:
                    source = tracks.get(Path(entry['tractogram']).name)
                    if source is None or not source.is_file():
                        reused = False
                        break
                    try:
                        verified = ordered_source_blocks(source,quota,rows)
                    except (ValueError,OSError):
                        verified = False
                    if not verified:
                        reused = False
                        break
                    legacy[t] = source
            if not reused:
                legacy.clear()
    if not reused:
        binary, loo, projected, inputs = [], [], [], []
        def run(*args):
            subprocess.run([str(s) for s in args], check=True)
        for i, row in enumerate(rows):
            binary.append(scratch/f'presence_{i}.nii.gz')
            loo.append(scratch/f'loo_{i}.nii.gz')
            projected.append(scratch/f'occurrence_{i}.trk')
            inputs.append('|'.join((row['subject'], row['session'], name, row['tck'])))
            run('scil_tractogram_compute_density_map',row['tck'],binary[-1],'--binary','--reference',ref,'-f')
        total, occ = scratch/'count.nii.gz', scratch/'occurrence.nii.gz'
        sum_binary_images(binary,total)
        run('mrcalc',total,len(rows),'-div',occ,'-datatype','float32')
        def prepare_observation(record):
            run('mrcalc',total,record['presence_map'],'-subtract',len(rows)-1,'-div',
                record['loo_map'],'-datatype','float32')
            if counts[record['subject'],record['session']]:
                run('scil_tractogram_project_map_to_streamlines',record['tractogram'],record['projected_tractogram'],
                    '--in_maps',record['loo_map'],'--out_dpp_name','occurrence','--reference',ref,'-f')
        def release_observation(record):
            for key in ('loo_map','projected_tractogram'):
                record[key].unlink(missing_ok=True)
        prior = scratch/'result'
        consensus.cohort(SimpleNamespace(input=inputs,presence_maps=binary,loo_maps=loo,projected_tractograms=projected,
                         reference=ref, occurrence_map=occ, thresholds='0.50,0.75,0.90',seed=seed,output_dir=prior,
                         streamed_tck_writer=save_tck,prepare_observation=prepare_observation,
                         release_observation=release_observation))
        info = json.loads((prior/report).read_text())
        bundle = info['bundles'][name]
    folder.mkdir()
    for t in LEVELS:
        target = folder/f'Consensus_Geomean_{t}.tck'
        entry = bundle['thresholds'][f'{t/100:.2f}']
        if entry['balanced_streamlines_per_subject']:
            source = legacy[t] if reused else prior/'tractograms'/Path(entry['tractogram']).name
            shutil.copyfile(source,target)
        else:
            save_tck(target, [])
    annotate_and_write(info, folder/'consensus_quota_diagnostics.tsv', bundle_name=name)
    engine.write_json(folder/'provenance.json',dict(reused_from_archive=reused,reused_thresholds=sorted(legacy),
                      verification='published census, parameters and ordered source blocks' if reused else 'historical computation', signature=signature,historical_report=info,
                      output_sha256={f.name:engine.digest(f) for f in folder.glob('*.tck')}))
    return bundle['thresholds']['0.50']['balanced_streamlines_per_subject']


def centroids(rows, t50, quota, folder):
    from dipy.segment.fss import FastStreamlineSearch
    folder.mkdir()
    rng = np.random.default_rng(20260814)
    raw, ends = raw_tck(t50,len(rows)*quota)
    def points(i, indices):
        return [np.array(vertices(raw,ends,i*quota+int(j)),dtype=np.float32,order="C",copy=True) for j in indices]
    def qb(a):
        metric = AveragePointwiseEuclideanMetric(IdentityFeature())
        return QuickBundles(4.,metric=metric).cluster(a,ordering=rng.permutation(len(a)))
    samples, owners = [], []
    order = np.random.default_rng(20260814).permutation(len(rows))
    holdout = set(order[:int(np.ceil(len(rows)*.2))])
    engine.write_json(folder/'discovery.json',dict(seed=20260814,held_out_of_discovery=sorted(map(int,holdout)),
                      points=24,draw_per_subject=min(quota,64),radius_mm=4,endpoint_cap_mm=6))
    for i in range(len(rows)):
        if quota and i not in holdout:
            selected = np.sort(np.random.default_rng(20260814+i).choice(quota,min(quota,64),replace=False))
            arr = np.asarray(set_number_of_points(points(i,selected),nb_points=24))
            for group in qb(arr):
                samples.append(group.centroid)
                owners.append(i)
    prototypes = []
    if samples:
        samples = np.asarray(samples)
        owners = np.array(owners)
        for group in qb(samples):
            ids = np.asarray(group.indices)
            curves = samples[ids].copy()
            rev = np.linalg.norm(curves[:,::-1]-group.centroid,axis=2).mean(1) < np.linalg.norm(curves-group.centroid,axis=2).mean(1)
            curves[rev] = curves[rev,::-1]
            prototypes.append(np.mean([curves[owners[ids]==i].mean(0) for i in np.unique(owners[ids])],axis=0))
    prototypes = np.asarray(prototypes,np.float32).reshape(-1,24,3)
    np.save(folder/'dictionary.npy',prototypes)
    counts = np.zeros((len(rows),len(prototypes)),np.int32)
    sums = np.zeros(prototypes.shape,np.float64)
    if len(prototypes):
        tree = FastStreamlineSearch(prototypes,4.,resampling=24,nb_mpts=6)
        for i in range(len(rows)):
            local = np.zeros_like(sums)
            for first in range(0,quota,1024):
                curves = points(i,range(first,min(first+1024,quota)))
                hits = tree.radius_search(curves,4.)
                r,c,d = hits.row,hits.col,hits.data
                target = prototypes[c][:,[0,-1]].copy()
                rev = np.signbit(d)
                target[rev] = target[rev,::-1]
                keep = (np.abs(d)<4) & (np.linalg.norm(np.array([s[[0,-1]] for s in curves])[r]-target,axis=2).max(1)<=6)
                r,c,d = r[keep],c[keep],d[keep]
                if not len(r):
                    continue
                order = np.lexsort((np.signbit(d),c,np.abs(d),r))
                best = order[np.r_[True,np.diff(r[order])!=0]]
                matched = np.asarray(set_number_of_points([curves[j] for j in r[best]],nb_points=24))
                rev = np.signbit(d[best])
                matched[rev] = matched[rev,::-1]
                np.add.at(local,c[best],matched)
                np.add.at(counts[i],c[best],1)
            present = counts[i]>0
            sums[present] += local[present]/counts[i,present,None,None]
    n = np.count_nonzero(counts,axis=0)
    np.save(folder/'participant_family_counts.npy',counts)
    threshold_counts = {}
    for t in LEVELS:
        ids = np.flatnonzero(n*100 >= t*len(rows))
        threshold_counts[t] = int(len(ids))
        save_tck(folder/f'Consensus_Centroid_{t}.tck',(sums[k]/n[k] for k in ids))
        with (folder/f'Consensus_Centroid_{t}.tsv').open('w') as f:
            w = csv.writer(f,delimiter='\t')
            w.writerow(('family_index','n_subjects','frequency'))
            w.writerows((k,n[k],n[k]/len(rows)) for k in ids)
    engine.write_json(folder/'status.json', centroid_report(len(rows), quota, len(prototypes), threshold_counts))


def fa_class(x):
    if not np.isfinite(x):
        return 'white'
    return FA_CLASSES[np.searchsorted(FA_THRESHOLDS,x,side='right')]


def fa_distribution(fa, offsets):
    finite = fa[np.isfinite(fa)]
    return dict(classes=offsets,raw_fa=engine.summary(finite),
                quantiles={str(q):float(np.quantile(finite,q)) if len(finite) else None
                           for q in (.01,.05,.25,.75,.95,.99)})


def reclassify_fa(source, destination):
    """Rebuild display classes from saved raw FA and full ordered TCKs, without fitting.

    Source is the published Population_Mean_FA folder. Destination must not exist.
    Original TSV scientific fields, full TCKs and TSFs are preserved.
    """
    source, destination = Path(source).resolve(strict=True), Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError('Use a new destination outside the original FA directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.fa-reclassify-', dir=destination.parent) as tmp:
        folder = Path(tmp)/'Population_Mean_FA'
        classes = folder/'classes'
        classes.mkdir(parents=True)
        distribution = {}
        master_records = {}
        for t in ('master', *map(str, LEVELS)):
            stem = f'Population_Mean_FA_{t}'
            with (source/(stem+'.tsv')).open(newline='') as stream:
                reader = csv.DictReader(stream, delimiter='\t')
                fields = reader.fieldnames
                required = {'master_index', 'fa_raw_mean', 'fa_class', 'class_tck_index'}
                if not fields or not required.issubset(fields):
                    raise ValueError(f'Incomplete FA table: {stem}')
                records = list(reader)
            ids = [int(row['master_index']) for row in records]
            if len(set(ids)) != len(ids):
                raise ValueError(f'Duplicate master indices: {stem}')
            # Check that every threshold row agrees with the master on scientific fields.
            scientific = [key for key in fields if key not in ('fa_class','class_tck_index')]
            if t == 'master':
                master_records = {index: {key: row[key] for key in scientific}
                                  for index,row in zip(ids,records)}
            elif any(index not in master_records or
                     any(row[key] != master_records[index].get(key) for key in scientific)
                     for index,row in zip(ids,records)):
                raise ValueError(f'FA rows disagree with master: {stem}')
            fa = np.array([np.nan if row['fa_raw_mean'] == 'NA' else float(row['fa_raw_mean'])
                           for row in records], dtype=np.float64)
            labels = np.array([fa_class(x) for x in fa], dtype=str)
            offsets = dict.fromkeys(COLORS,0)
            with (folder/(stem+'.tsv')).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
                writer.writeheader()
                for row,label in zip(records,labels):
                    row['fa_class'] = label
                    row['class_tck_index'] = str(offsets[label])
                    offsets[label] += 1
                    writer.writerow(row)
            distribution[t] = fa_distribution(fa,offsets)
            if t == 'master':
                continue
            track = source/(stem+'.tck')
            raw,ends = raw_tck(track,len(records))
            if len(ends) != len(records):
                raise ValueError(f'TCK/TSV count mismatch: {stem}')
            # Preserve exact full tractogram and point scalar bytes.
            for ext in ('.tck','.tsf'):
                shutil.copyfile(source/(stem+ext),folder/(stem+ext))
            for label in COLORS:
                selection = np.flatnonzero(labels==label)
                target = classes/f'{stem}_{label}.tck'
                save_tck(target,(vertices(raw,ends,i) for i in selection))
                if len(raw_tck(target)[1]) != offsets[label]:
                    raise ValueError(f'FA class count mismatch: {target}')
        engine.write_json(folder/'distribution.json',distribution)
        if destination.exists():
            raise FileExistsError(destination)
        folder.rename(destination)
    return destination


def sample_participant(pop, row, key, ref, indices, i):
    m = indices.shape[1]
    values = np.full(m, np.nan)
    available = np.zeros(m, bool)
    image = engine.grid(row[key],ref)
    data = image.get_fdata(dtype=np.float64)
    # Center scalar values to preserve constant maps exactly under interpolation.
    finite = np.flatnonzero(np.isfinite(data.ravel())[:1024])
    offset = data.flat[finite[0]] if len(finite) else 0.
    data -= offset
    inv = np.linalg.inv(image.affine)
    points = pop.points(i)
    for start in range(0,m,2048):
        local = indices[i,start:start+2048]
        active = np.flatnonzero(local>=0)
        if not len(active):
            continue
        ijk = nib.affines.apply_affine(inv,points[local[active]])
        sampled = map_coordinates(data,ijk.reshape(-1,3).T,order=1,mode='constant',cval=np.nan).reshape(-1,24)
        sampled += offset
        valid = np.isfinite(sampled).all(1)
        if key=='fa':
            valid &= ((sampled>=0) & (sampled<=1+1e-12)).all(1)
        k = start+active[valid]
        selected = sampled[valid]
        values[k] = selected[:,0] + (selected-selected[:,:1]).mean(1)
        available[k] = True
    return values, available


def sample_metric(pop, rows, key, ref, indices):
    m = indices.shape[1]
    counts = np.zeros(m,np.int32)
    means = np.zeros(m,np.float64)
    m2 = np.zeros_like(means)
    for i,row in enumerate(rows):
        if not row.get(key):
            continue
        values, available = sample_participant(pop,row,key,ref,indices,i)
        k = np.flatnonzero(available)
        counts[k] += 1
        delta = values[k]-means[k]
        means[k] += delta/counts[k]
        m2[k] += delta*(values[k]-means[k])
    means[counts==0] = np.nan
    sd = np.full(m,np.nan)
    ok = counts>1
    sd[ok] = np.sqrt(np.maximum(0,m2[ok]/(counts[ok]-1)))
    return means, sd, counts

def write_scalars(path, ends, values):
    # Track scalars reserve NaN for the end of each streamline. -1 is display-only missing FA.
    with path.open('wb') as f:
        header = f'mrtrix track scalars\ncount: {len(ends)}\ndatatype: Float32LE\nfile: . 128\nEND\n'
        f.write(header.encode().ljust(128,b'\0'))
        start = 0
        for end, value in zip(ends,values,strict=True):
            np.full(end-start, value if np.isfinite(value) else -1, '<f4').tofile(f)
            np.array([np.nan],'<f4').tofile(f)
            start = end+1
        np.array([np.inf],'<f4').tofile(f)


def microstructure(rows, ref, prepared, norm, root):
    pop = Population(prepared)
    indices = np.load(norm/'fit_indices.npy',mmap_mode='r')
    values = {k:sample_metric(pop,rows,k,ref,indices) for k in METRICS}
    folder = root/'Population_Mean_FA'
    strata = root/'Population_Mean_Stratified'
    classes = folder/'classes'
    classes.mkdir(parents=True)
    strata.mkdir()
    distribution = {}
    for t,tag in [('master','master'),*((str(t),'presence-'+str(t/100)) for t in LEVELS)]:
        name = 'Population_Mean_'+t
        source = norm/'stratified'/tag
        for ext in ('.tck','.tsv','_density.nii.gz'):
            shutil.copyfile(str(source)+ext,str(strata/name)+ext)
        with (strata/(name+'.tsv')).open() as f:
            records = list(csv.DictReader(f,delimiter='\t'))
        ids = np.array([int(r['master_index']) for r in records],dtype=int)
        fa = values['fa'][0][ids]
        labels = np.array([fa_class(x) for x in fa],dtype=str)
        stem = folder/f'Population_Mean_FA_{t}'
        with Path(str(stem)+'.tsv').open('w') as f:
            w = csv.writer(f,delimiter='\t')
            w.writerow(['master_index','n_present','frequency','fa_class','class_tck_index',
                        *(k+'_'+s for k in METRICS for s in ('raw_mean','raw_sd','n_valid'))])
            offsets = dict.fromkeys(COLORS,0)
            for index,p,label in zip(ids,records,labels):
                w.writerow([index,p['n_present'],p['frequency'],label,offsets[label],
                            *(v[index] if np.isfinite(v[index]) else 'NA' for k in METRICS for v in values[k])])
                offsets[label] += 1
        distribution[t] = fa_distribution(fa,offsets)
        if t=='master':
            continue
        track = stem.with_suffix('.tck')
        shutil.copyfile(strata/(name+'.tck'),track)
        raw,ends = raw_tck(track,len(ids))
        for label in COLORS:
            selection = np.flatnonzero(labels==label)
            save_tck(classes/f'{stem.name}_{label}.tck',(vertices(raw,ends,i) for i in selection))
        if sum(offsets.values()) != len(ends):
            raise ValueError('FA partition is incomplete')
        scalars = stem.with_suffix('.tsf')
        write_scalars(scalars,ends,fa)
        subprocess.run(['tsfvalidate',str(scalars),str(track),'-quiet'],check=True)
    engine.write_json(folder/'distribution.json',distribution)
