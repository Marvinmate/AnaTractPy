"""Prepare one independent cohort, and construct the optional Population Mean products."""
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path
import platform
from shutil import copyfile, copytree
import subprocess
import sys

import nibabel as nib
import numpy as np
import scipy
from scipy.ndimage import map_coordinates

from . import science
from .files import digest, write_json, link_or_copy
from .science import Population, Tree, mean_resample, raw_tck, save_tck, vertices


def grid(path, reference):
    image = nib.load(str(path))
    if len(image.shape) != 3 or image.shape != reference.shape or not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4):
        raise ValueError(f'Incompatible NIHPD shape or voxel-to-RAS affine for {path}')
    return image


def image_map(path, data, ref):
    # Keep the reference orientation, including qform and sform, and numeric range.
    hdr = ref.header.copy()
    hdr.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), ref.affine, hdr), path)


def read_manifest(path, bundle, cohort):
    with path.open() as f:
        rows = json.load(f) if path.suffix == '.json' else list(csv.DictReader(f, delimiter='\t'))
    if isinstance(rows, dict):
        rows = rows['participants']
    rows = sorted((dict(x) for x in rows if x['bundle'] == bundle), key=lambda x: (x['subject'], x['session']))
    if not rows:
        raise ValueError(f'No participants found for {bundle}')
    if len({x['subject'] for x in rows}) != len(rows):
        raise ValueError('Exactly one selected session per participant is required')
    for row in rows:
        if not row['subject'] or not row['session']:
            raise ValueError('Missing participant or session identifier')
        row['cohort'] = row.get('cohort') or cohort or ''
        for name in ('tck', 'density'):
            if row.get(name):
                row[name] = (path.parent/row[name]).resolve(strict=True)
    return rows


def prepare_geometry(row, ref, folder):
    folder.mkdir(parents=True)
    expected = row.get('count')
    expected = None if expected in (None, '') else int(expected)
    if row.get('tck'):
        raw, ends = raw_tck(row['tck'], expected)
        n = len(ends)
        points = np.empty((n, 24, 3), np.float32)
        lengths = np.empty(n, np.float32)
        error = science.api.resample(np.ascontiguousarray(raw, dtype=np.float32), ends, n, points, lengths)
        if error or not np.isfinite(points).all() or not np.isfinite(lengths).all():
            raise ValueError(f"Malformed curve at {row['subject']} local index {error-1}")
        # Probe every resampled vertex in the NIHPD field of view. Brain-mask excursions
        # within the field of view are measured in the separate output QC.
        inverse = np.linalg.inv(ref.affine)
        for start in range(0, n, 4096):
            ijk = nib.affines.apply_affine(inverse, points[start:start+4096])
            if np.any(ijk < -0.501) or np.any(ijk > np.asarray(ref.shape)-0.499):
                raise ValueError(f"TCK coordinates outside the reference volume for {row['subject']}")
    elif expected == 0:
        n = 0
        points = np.empty((0, 24, 3), np.float32)
        lengths = np.empty(0, np.float32)
    else:
        raise ValueError(f"Missing TCK without a verified zero count for {row['subject']}")
    np.save(folder/'points.npy', points)
    np.save(folder/'lengths.npy', lengths)
    np.save(folder/'strata.npy', science.strata(points, lengths))


def prepare_master(args, batches):
    """Merge participant geometry, retaining canonical accumulation and draw order."""
    out = args.out
    out.mkdir(parents=True)
    science.load_matcher(science.matcher_path())
    ref = nib.load(str(args.reference))
    mask = grid(args.mask, ref).get_fdata(dtype=np.float32)
    if not np.isfinite(mask).all() or not np.any(mask > 0):
        raise ValueError('Invalid or empty NIHPD brain mask')
    density_sum = np.zeros(ref.shape, np.float64)
    occurrence = np.zeros(ref.shape, np.uint32)
    rows = read_manifest(args.manifest, args.bundle, args.cohort)
    counts, sources = [], []
    for i, row in enumerate(rows):
        folder = out/f'{i:06d}'
        expected = row.get('count')
        expected = None if expected in (None, '') else int(expected)
        copytree(batches[i], folder, copy_function=link_or_copy)
        points = np.load(folder/'points.npy', mmap_mode='r')
        n = len(points)
        if row.get('density'):
            image = grid(row['density'], ref).get_fdata(dtype=np.float32)
            if not np.isfinite(image).all() or np.any(image < 0) or bool(np.any(image)) != bool(n):
                raise ValueError(f"Non-finite, negative or count-inconsistent density for {row['subject']}")
            density_sum += image
            occurrence += image > 0
        elif n or expected != 0:
            raise ValueError(f"Missing individual density for {row['subject']}")
        counts.append(n)
        source = {k:row[k] for k in ('subject','session','cohort','bundle')}
        source['count'] = n
        for name in ('tck', 'density'):
            checksum = digest(row[name]) if row.get(name) else ''
            declared = row.get(name + '_sha256')
            if declared and declared != checksum:
                raise ValueError(f"{name} changed after inventory for {row['subject']}, {row['session']}")
            source[name + '_sha256'] = checksum
        sources.append(source)
    with (out/'participants.tsv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sources[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(sources)
    write_json(out/'seed.json', {'seed':args.seed})
    write_json(out/'input_grid.json', {'shape':list(ref.shape), 'affine':ref.affine.tolist(),
                                       'reference_sha256':digest(args.reference), 'brain_mask_sha256':digest(args.mask)})
    image_map(out/'mean_individual_density.nii.gz', density_sum/len(rows), ref)
    image_map(out/'participant_occurrence.nii.gz', occurrence/len(rows), ref)
    science.sort_strata(out, counts, args.seed)
    pop = Population(out)
    def master(dest):
        dest.mkdir()
        anchors = pop.select(np.ones(len(rows), dtype=int), args.seed)
        np.savez(dest/'anchors.npz', **anchors)
        # Gather the original vertices once, one source TCK at a time. Subsequent work tasks
        # can stage 'prepared' alone, even when the original result root is no longer mounted.
        chosen = [None]*len(anchors['owners'])
        for i in np.unique(anchors['owners']):
            raw, ends = raw_tck(rows[i]['tck'], counts[i])
            for k in np.flatnonzero(anchors['owners'] == i):
                chosen[k] = vertices(raw, ends, anchors['local'][k]).copy()
        save_tck(dest/'original_anchors.tck', chosen)
    master(out/'master_stage')
    for name in ('anchors.npz','original_anchors.tck'):
        link_or_copy(out/'master_stage'/name, out/name)


def threshold_table(spec, n):
    thresholds = [Decimal(s.strip()) for s in spec.split(',')]
    if any(not t.is_finite() or not (0 < t <= 1) for t in thresholds) or len(set(thresholds)) != len(thresholds):
        raise ValueError('Presence thresholds must be unique numbers in (0, 1]')
    return [(format(t.normalize(), 'f'), int((t*n).to_integral_value(rounding=ROUND_CEILING))) for t in sorted(thresholds)]


def outside_mask(points, inv, mask):
    fractions = np.empty(len(points), np.float32)
    t = np.arange(4, dtype=np.float32)/4
    for start in range(0, len(points), 1024):
        p = points[start:start+1024]
        inner = p[:, :-1, None, :]*(1-t[None,None,:,None]) + p[:, 1:, None, :]*t[None,None,:,None]
        samples = np.concatenate([inner.reshape(len(p), -1, 3), p[:, -1:]], axis=1)
        coords = nib.affines.apply_affine(inv, samples).reshape(-1,3).T
        inside = map_coordinates(mask, coords, order=0, mode='constant', cval=0).reshape(len(p),-1)
        fractions[start:start+len(p)] = np.mean(inside <= 0, axis=1)
    return fractions


def bounded_map(count, workers, function):
    """Preserve participant reduction order and bound in-flight match arrays to one worker batch."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, count, workers):
            yield from pool.map(function, range(start, min(count, start+workers)))


def accumulate_aligned(pop, i, ids, reverse, hit, sums):
    aligned = pop.points(i)[ids[hit]]
    rev = reverse[hit]
    aligned[rev] = aligned[rev, ::-1]
    sums[hit] += aligned


def mean_from_sum(sums, counts):
    if np.any(counts == 0):
        raise ValueError('Anchor missing in every participant')
    return (sums/counts[:, None, None]).astype(np.float32)


def support(pop, queries, args, folder, geometric_fit):
    n, m = len(pop.rows), len(queries)
    presence = np.lib.format.open_memmap(folder/'presence.npy', mode='w+', dtype=bool, shape=(n, m))
    save_indices = geometric_fit or getattr(args, 'save_matches', False)
    if save_indices:
        indices = np.lib.format.open_memmap(args.out/'fit_indices.npy', mode='w+', dtype=np.int32, shape=(n, m))
    if geometric_fit:
        flips = np.lib.format.open_memmap(args.out/'fit_reverse.npy', mode='w+', dtype=bool, shape=(n, m))
        sums = np.zeros(queries.shape, np.float64)
    counts = np.zeros(m, np.int32)
    source = getattr(args, 'geometric_matches', None) if folder.name == 'geometric' else args.matches
    def match(i):
        if source is not None:
            with np.load(source[i], allow_pickle=False) as saved:
                return i, saved['indices'], saved['reverse']
        with Tree(pop.points(i)) as tree:
            ids, _, reverse = tree.query(queries, args.mdf, args.endpoint)
        return i, ids, reverse
    for i, ids, reverse in bounded_map(n, args.workers, match):
        hit = ids >= 0
        presence[i] = hit
        counts += hit
        if save_indices:
            indices[i] = ids
        if geometric_fit:
            flips[i] = reverse
            accumulate_aligned(pop,i,ids,reverse,hit,sums)
    presence.flush()
    mean = mean_from_sum(sums,counts) if geometric_fit else None
    return presence, counts, mean


def summary(values):
    if not len(values):
        return {'mean':None, 'min':None, 'median':None, 'max':None}
    return dict(mean=float(np.mean(values, dtype=np.float64)), min=float(np.min(values)),
                median=float(np.median(values)), max=float(np.max(values)))


def outputs(pop, args, variant, folder, anchors, emitted, hits, presence, ref, mask, expected, occurrence, nfit):
    geo = variant == 'geometric'
    original = anchors['z']
    n, m = presence.shape
    if geo:
        lengths = np.linalg.norm(np.diff(emitted, axis=1), axis=2).sum(axis=1)
    else:
        lengths = anchors['lengths']
        raw, ends = raw_tck(args.prepared/'original_anchors.tck', m)
    outside = outside_mask(emitted, np.linalg.inv(ref.affine), mask)
    source = anchors['owners']
    self_vote = presence[source, np.arange(m)].astype(np.int32)
    if not geo and not self_vote.all():
        raise ValueError('A Stratified anchor is absent from its source participant')
    excounts = hits-self_vote
    stats = {}
    np.save(folder/'geometry.npy', emitted)
    tables = [('master', 0), *[(f'presence-{t}', k) for t, k in threshold_table(args.thresholds, n)]]
    shift = np.linalg.norm(emitted - original, axis=2)
    for label, minimum in tables:
        keep = np.flatnonzero(hits >= minimum)
        path = folder/f'{label}.tck'
        save_tck(path, (emitted[k] if geo else vertices(raw, ends, k) for k in keep))
        with (folder/f'{label}.tsv').open('w', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(('master_index','source_participant','source_session','source_streamline_index','stratum',
                             'n_present','n_participants','frequency','source_present','n_present_excluding_source',
                             'frequency_excluding_source','n_geometry_contributors','length_mm','anchor_mean_displacement_mm',
                             'max_endpoint_displacement_mm','outside_brain_fraction'))
            for k in keep:
                s = pop.rows[source[k]]
                freq_out = excounts[k]/(n-1) if n>1 else 'NA'
                writer.writerow((k,s['subject'],s['session'],anchors['local'][k],anchors['keys'][k],hits[k],n,hits[k]/n,
                                 self_vote[k],excounts[k],freq_out,nfit[k] if geo else 1,lengths[k],
                                 shift[k].mean(), shift[k,[0,-1]].max(),outside[k]))
        den = folder/f'{label}_density.nii.gz'
        if len(keep):
            subprocess.run(['tckmap', str(path), str(den), '-template', str(args.reference),
                            '-nthreads', str(args.workers), '-quiet'], check=True)
            density = grid(den, ref).get_fdata(dtype=np.float32)
        else:
            density = np.zeros(ref.shape, np.float32)
            image_map(den, density, ref)
        footprint = density > 0
        target = expected > 0
        total = density.sum(dtype=np.float64)
        target_mass = expected.sum(dtype=np.float64)
        tv = float(np.abs(density/total-expected/target_mass).sum(dtype=np.float64)*0.5) if total and target_mass else None
        footprint_sum = int(footprint.sum() + target.sum())
        stats[label] = dict(count=int(len(keep)), minimum_subject_count=minimum, length_mm=summary(lengths[keep]),
                            n_strata=int(len(np.unique(anchors['keys'][keep]))), outside_brain_fraction=summary(outside[keep]),
                            density_total_variation=tv,
                            density_dice=float(2*np.count_nonzero(footprint & target)/footprint_sum) if footprint_sum else None,
                            reference_occurrence_coverage={t: float(np.count_nonzero(footprint & (occurrence >= float(t)))/
                                np.count_nonzero(occurrence >= float(t))) if np.any(occurrence >= float(t)) else None
                                for t,_ in threshold_table(args.thresholds, n)})
    return stats


def normative(args):
    if args.workers < 1 or not np.isfinite([args.mdf,args.endpoint]).all() or args.mdf <= 0 or args.endpoint < 0:
        raise ValueError('Invalid worker count or distance')
    pop = Population(args.prepared)
    threshold_table(args.thresholds, len(pop.rows))
    args.out.mkdir(parents=True)
    ref = nib.load(str(args.reference))
    input_grid = json.loads((args.prepared/'input_grid.json').read_text())
    if input_grid['reference_sha256'] != digest(args.reference) or input_grid['brain_mask_sha256'] != digest(args.mask):
        raise ValueError('Template or mask differs between preparation and normative tasks')
    mask = grid(args.mask, ref).get_fdata(dtype=np.float32)
    for name in ('participants.tsv','anchors.npz','mean_individual_density.nii.gz','participant_occurrence.nii.gz'):
        copyfile(args.prepared/name, args.out/name)
    with np.load(args.prepared/'anchors.npz') as archive:
        anchors = dict(archive)
    expected = grid(args.prepared/'mean_individual_density.nii.gz',ref).get_fdata(dtype=np.float32)
    occ = grid(args.prepared/'participant_occurrence.nii.gz',ref).get_fdata(dtype=np.float32)
    strat = args.method in ('stratified','both')
    geo = args.method in ('geometric','both')
    if getattr(args, 'queries', None):
        mean = np.load(args.queries/'mean.npy', mmap_mode='r')
        geometric_queries = np.load(args.queries/'queries.npy', mmap_mode='r')
        hits = np.load(args.queries/'counts.npy', mmap_mode='r')
    else:
        strat_dir = args.out/('stratified' if strat else 'anchor_support')
        strat_dir.mkdir()
        presence, hits, mean = support(pop, anchors['z'], args, strat_dir, geo)
        geometric_queries = mean_resample(mean) if geo else None
    stats = {}
    if strat:
        stats['stratified'] = outputs(pop,args,'stratified',strat_dir,anchors,anchors['z'],hits,presence,
                                      ref,mask,expected,occ,hits)
    if geo:
        folder = args.out/'geometric'
        folder.mkdir()
        geom_presence, geom_hits, _ = support(pop,geometric_queries,args,folder,False)
        stats['geometric'] = outputs(pop,args,'geometric',folder,anchors,mean,geom_hits,geom_presence,
                                     ref,mask,expected,occ,hits)
    write_json(args.out/'statistics.json', {'individual_counts':summary(pop.n), 'n_subjects':len(pop.n),
                                           'rounded_master_count':len(anchors['z']), 'variants':stats})
    write_json(args.out/'qc.json', {
        'geometry_status':'estimated' if len(anchors['z']) else 'no estimable geometry: rounded individual mean count is zero',
        'input_checks':['cohort, one eligible session per participant, TCK structure and count',
                        'finite positive-length curves in the NIHPD field of view',
                        'density and brain-mask grid alignment, finite nonnegative individual densities'],
        'brain_mask_qc':'Fraction of 93 equally indexed samples along each 24-point representation outside the mask.',
        'density_qc':'MRtrix track-density image compared to the arithmetic mean of the individual density images.',
        'source_exclusion':'Subtract the observed vote of the anchor participant and divide by N-1 for each variant.',
        'source_effect_geometric':'The participant can contribute to the local fit even when excluded from the presence denominator.',
        'anatomical_scope':'Template-space geometry and voxel occupancy; individual nucleus-to-cortex assignments require paired anatomical labels.',
        'quantitative_results':'statistics.json and per-streamline TSV files'})
    write_json(args.out/'provenance.json', {'bundle':pop.rows[0]['bundle'], 'source_cohorts':sorted({row['cohort'] for row in pop.rows}),
               'seed':pop.seed,'method':args.method,'thresholds':[t for t,_ in threshold_table(args.thresholds,len(pop.n))],
               'mdf_strict_mm':args.mdf,'endpoint_inclusive_mm':args.endpoint,'arclength_points':24,
               'strata_bins_mm':{'unordered_endpoints':8,'original_length':8,'midpoint':12},
               'rounding':'nearest integer, ties to even','order':'lexicographic (subject,session), PCG64 stratum tie rank',
               'matrix_axes':['row of participants.tsv (zero-based)','master_index (zero-based)'],
               'reference':input_grid,'implementation_sha256':{name:digest(Path(__file__).with_name(name))
                     for name in ('engine.py','science.py','matcher.cpp')},
               'compiled_matcher_sha256':digest(science.matcher_path()),
               'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,
                           'nibabel':nib.__version__, 'platform':platform.platform(),
                           'mrtrix':subprocess.check_output(['tckmap','-version'],text=True).splitlines()[0]}})
