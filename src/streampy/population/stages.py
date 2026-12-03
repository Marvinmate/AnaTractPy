"""Single-stage operations shared by the standalone CLIs and DSL2 task contracts."""
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from . import engine, inventory, science
from .files import digest, snapshot_verified, write_json

BUNDLE = 'THALtoBRAIN'
THRESHOLDS = '0.50,0.75,0.90'
METRICS = ('fa','md','rd','ad')
IDENTITY = ('subject','session','cohort','bundle','count')


def inventory_stage(args):
    args.bundle = BUNDLE
    args.root = args.roots
    inventory.run(args)
    for kind, destination in (('geometry', args.geometry), ('metrics', args.metrics)):
        if destination is not None:
            stage_inputs(args.out/'rows.json', kind, destination)


def stage_inputs(manifest, kind, folder):
    """Stage only the scientific inputs in this dependency domain."""
    rows = json.loads(manifest.read_text())
    rows.sort(key=lambda row: (row['subject'], row['session']))
    keys = ('tck', 'density') if kind == 'geometry' else METRICS
    folder.mkdir(parents=True)
    staged = []
    for i, source in enumerate(rows):
        row = {field: source[field] for field in IDENTITY}
        for key in keys:
            row[key] = None
            row[key + '_sha256'] = source.get(key + '_sha256')
            if source.get(key):
                origin = (manifest.parent / source[key]).resolve(strict=True)
                rel = Path(f'{i:06d}') / (key + ('.tck' if key == 'tck' else '.nii.gz'))
                (folder / rel).parent.mkdir(exist_ok=True)
                snapshot_verified(origin, folder / rel, row[key + "_sha256"])
                row[key] = str(rel)
        staged.append(row)
    write_json(folder / 'rows.json', staged)
    (folder / 'count.txt').write_text(str(len(rows)) + '\n')


def fileset(folder, keys, start=0, count=None):
    rows = json.loads((folder/'rows.json').read_text())
    if count is not None:
        indices = batch_range(len(rows),start,count)
        rows = rows[indices.start:indices.stop]
    for row in rows:
        for key in keys:
            if row.get(key):
                row[key] = str((folder/row[key]).resolve(strict=True))
    return rows


def batch_range(size, start, count):
    if not (0 <= start < size) or count < 1:
        raise ValueError(f'Invalid participant range: start={start}, count={count}, population={size}')
    return range(start,min(size,start+count))


def batch_files(paths, size, identity, filename):
    members = {}
    for path in paths:
        info = json.loads((path/'batch.json').read_text())
        if info['identity'] != identity:
            raise ValueError(f'Incompatible population batch: {path}')
        for i in range(info['start'], info['stop']):
            if i in members or not 0 <= i < size:
                raise ValueError(f'Unexpected or repeated participant index {i}')
            member = path/filename.format(i)
            if not member.exists():
                raise ValueError(f'Missing batch product: {member}')
            members[i] = member
    if set(members) != set(range(size)):
        raise ValueError('Incomplete population batch coverage')
    return members


def prepare(args):
    rows = fileset(args.geometry, ('tck','density'), args.start, args.count)
    indices = range(args.start, args.start + len(rows))
    args.out.mkdir(parents=True)
    science.load_matcher(science.matcher_path())
    reference = nib.load(args.reference)
    for i, row in zip(indices, rows):
        engine.prepare_geometry(row, reference, args.out / f'{i:06d}')
    write_json(args.out/'batch.json', dict(identity=digest(args.geometry/'rows.json'),
                                          start=indices.start, stop=indices.stop,
                                          reference=digest(args.reference)))


def master(args):
    manifest = args.geometry/'rows.json'
    size = int((args.geometry/'count.txt').read_text())
    identity = digest(manifest)
    geometry = batch_files(args.batches, size, identity, '{:06d}')
    ref_sha = digest(args.reference)
    if any(json.loads((p/'batch.json').read_text())['reference'] != ref_sha for p in args.batches):
        raise ValueError('Participant geometry prepared on a different reference grid')
    args.manifest = manifest
    args.bundle = BUNDLE
    args.cohort = None
    engine.prepare_master(args, geometry)
    write_json(args.out/'construction.json', dict(geometry=identity, seed=args.seed,
               anchors_sha256=digest(args.out/'anchors.npz'), matcher_sha256=digest(science.matcher_path())))


def match(args):
    pop = science.Population(args.prepared)
    indices = batch_range(len(pop.rows),args.start,args.count)
    identity = digest(args.prepared/'construction.json')
    if getattr(args, 'queries', None):
        identity = verify_geometric_queries(args.queries,identity,('queries.npy',))
        queries = np.load(args.queries/'queries.npy', mmap_mode='r')
    else:
        with np.load(args.prepared/'anchors.npz',allow_pickle=False) as data:
            queries = data['z']
    args.out.mkdir(parents=True)
    def write_participant(offset):
        i = indices[offset]
        with science.Tree(pop.points(i)) as tree:
            ids, _, reverse = tree.query(queries, 4., 6.)
        np.savez(args.out/f'{i:06d}.npz',indices=ids,reverse=reverse)
    for _ in engine.bounded_map(len(indices),args.workers,write_participant):
        pass
    write_json(args.out/'batch.json',dict(identity=identity,start=indices.start,stop=indices.stop))


def geometric_queries(args):
    """Fold direction-aligned curves in exactly the validated participant order."""
    pop = science.Population(args.prepared)
    identity = digest(args.prepared/'construction.json')
    members = batch_files(args.matches,len(pop.rows),identity,'{:06d}.npz')
    with np.load(args.prepared/'anchors.npz',allow_pickle=False) as anchors:
        m = len(anchors['owners'])
    sums = np.zeros((m,24,3),np.float64)
    counts = np.zeros(m,np.int32)
    for i in range(len(pop.rows)):
        with np.load(members[i],allow_pickle=False) as saved:
            ids, reverse = saved['indices'], saved['reverse']
        if ids.shape != (m,) or reverse.shape != ids.shape:
            raise ValueError(f'Unexpected match dimensions for participant {i}')
        hit = ids >= 0
        counts += hit
        engine.accumulate_aligned(pop,i,ids,reverse,hit,sums)
    mean = engine.mean_from_sum(sums,counts)
    args.out.mkdir(parents=True)
    np.save(args.out/'mean.npy',mean)
    np.save(args.out/'counts.npy',counts)
    np.save(args.out/'queries.npy',science.mean_resample(mean))
    write_json(args.out/'identity.json',dict(prepared=identity,
               files={f:digest(args.out/f) for f in ('mean.npy','counts.npy','queries.npy')}))


def verify_geometric_queries(folder, identity, files):
    path = folder/'identity.json'
    stamp = json.loads(path.read_text())
    if stamp['prepared'] != identity:
        raise ValueError('Geometric queries belong to a different population master')
    if any(stamp['files'][f] != digest(folder/f) for f in files):
        raise ValueError('Geometric query files do not match their certified content')
    return digest(path)


def normative(args):
    with (args.prepared/'participants.tsv').open() as stream:
        size = sum(1 for _ in csv.DictReader(stream, delimiter='\t'))
    identity = digest(args.prepared/'construction.json')
    args.matches = batch_files(args.matches,size,identity,'{:06d}.npz')
    if getattr(args, 'queries', None) or getattr(args, 'geometric_matches', None):
        if args.method != 'geometric' or not (args.queries and args.geometric_matches):
            raise ValueError('Use --queries and --geometric-matches together for the geometric method')
        geometric_id = verify_geometric_queries(args.queries,identity,('mean.npy','counts.npy','queries.npy'))
        args.geometric_matches = batch_files(args.geometric_matches,size,geometric_id,'{:06d}.npz')
    args.save_matches = args.method=='stratified'
    args.thresholds = THRESHOLDS
    args.mdf, args.endpoint = 4., 6.
    engine.normative(args)


def microstructure(args):
    from . import products
    rows = fileset(args.metrics, METRICS)
    pop = science.Population(args.prepared)
    if [[str(r[k]) for k in IDENTITY] for r in rows] != [[str(r[k]) for k in IDENTITY] for r in pop.rows]:
        raise ValueError('Metric identities or row order differ from the prepared cohort')
    for row in rows:
        for key in METRICS:
            if row.get(key) and digest(row[key]) != row[key+'_sha256']:
                raise ValueError(f'{key} changed after inventory for {row["subject"]}')
    products.microstructure(rows, nib.load(args.reference), args.prepared, args.normative, args.out)


def geomean(args):
    from . import products
    rows = fileset(args.geometry, ('tck',))
    products.geomean(rows, args.reference, args.seed, args.out, args.archive,
                    historical_report=getattr(args, 'historical_report', None),
                    historical_tracks=getattr(args, 'historical_tracks', None) or (),
                    certificates=getattr(args, 'certificates', None) or ())


def centroid(args):
    from . import products
    rows = fileset(args.geometry, ('tck',))
    history = json.loads((args.geomean/'provenance.json').read_text())['historical_report']
    quota = history['bundles'][BUNDLE]['thresholds']['0.50']['balanced_streamlines_per_subject']
    products.centroids(rows, args.geomean/'Consensus_Geomean_50.tck', quota, args.out)


def bootstrap(args, operation):
    from . import bootstrap_fixed, bootstrap_reconstruction
    from .bootstrap_common import thresholds
    args.variants = ['stratified']
    args.thresholds = thresholds(THRESHOLDS)
    args.mdf, args.endpoint = 4., 6.
    if operation=='reference':
        bootstrap_reconstruction.reference(args)
    elif operation=='fixed':
        if args.first + args.count > 1001:
            raise ValueError('Fixed-bootstrap replicate numbers must be within 1 to 1000')
        args.replicates = args.count
        bootstrap_fixed.fixed(args)
    elif operation=='reconstruction':
        if args.first + args.count > 51:
            raise ValueError('Reconstruction replicate numbers must be within 1 to 50')
        args.out.mkdir(parents=True)
        outputs = ((i, args.out/f'rep_{i:04d}.json') for i in range(args.first, args.first + args.count))
        bootstrap_reconstruction.reconstruction_batch(args, outputs)
    elif operation=='summary':
        args.fixed_count, args.reconstruction_count = 1000, 50
        args.out.mkdir(parents=True)
        reports = [report for path in args.reconstructions for report in path.glob('rep_*.json')]
        bootstrap_fixed.fixed_summary(args.fixed, args)
        bootstrap_reconstruction.reconstruction_summary(reports, args)


def render(args):
    from . import figures
    inputs = dict(Consensus_Geomean=args.geomean, Consensus_Centroid=args.centroid,
                  Population_Mean_Stratified=args.metrics/'Population_Mean_Stratified',
                  Population_Mean_FA=args.metrics/'Population_Mean_FA')
    figures.render_products(inputs, args.display, args.out)
