"""Resolve one NeuroLines subject publication or its equivalent live channel records."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
from .files import digest as sha
from anatractpy.io import read_json as read

import nibabel as nib
import numpy as np


BUNDLES = ('THALtoBRAIN', 'ATR', 'STR', 'PTR', 'ITR', 'OTHER')
FILE_FIELDS = ('tck', 'density', 'projection', 'qc', 'bundle_inventory', 'fa', 'md', 'rd', 'ad')


def require(test, message):
    if not test:
        raise ValueError(message)


def identity(row):
    s, v = row['subject'], row['session']
    require(re.fullmatch(r'sub-[A-Za-z0-9]+', s) and re.fullmatch(r'ses-[A-Za-z0-9-]+', v),
            f'Invalid NeuroLines observation identity {(s, v)}')
    return s, v


def resources(reference, mask):
    ref = nib.load(reference)
    m = nib.load(mask)
    require(len(ref.shape) == 3 and all(ref.shape) and np.isfinite(ref.affine).all() and
            abs(np.linalg.det(ref.affine[:3, :3])) > 1e-8, f'Invalid reference {reference}')
    same_grid(m, ref, mask)
    values = np.asanyarray(m.dataobj)
    require(np.isfinite(values).all() and not np.any(values < 0) and np.any(values > 0), 'Invalid brain mask')
    require(np.isfinite(np.asanyarray(ref.dataobj)).all(), 'Invalid reference intensities')
    return ref, {'template_t1': sha(reference), 'template_mask': sha(mask)}


def same_grid(image, ref, name):
    require(image.shape == ref.shape and np.allclose(image.affine, ref.affine, rtol=0, atol=1e-4),
            f'NIHPD grid/affine mismatch: {name}')


def tck_header(path, ref):
    # The science preparation stage checks all vertex records, EOF and the actual curve count.
    raw = {}
    with open(path, 'rb') as f:
        require(f.readline(64).strip() == b'mrtrix tracks', f'Invalid TCK magic: {path}')
        while f.tell() < 1024 * 1024:
            line = f.readline(65536).strip()
            if line == b'END':
                break
            require(b':' in line, f'Invalid TCK header: {path}')
            key, value = line.split(b':', 1)
            raw[key.decode()] = value.strip().decode()
        else:
            raise ValueError(f'Unterminated TCK header: {path}')
    if 'dimensions' in raw:
        require(tuple(ast.literal_eval(raw['dimensions'])) == ref.shape, f'TCK reference dimensions differ: {path}')
    if 'voxel_sizes' in raw:
        require(np.allclose(ast.literal_eval(raw['voxel_sizes']), ref.header.get_zooms()[:3], atol=1e-4, rtol=0),
                f'TCK reference voxel sizes differ: {path}')
    count = int(raw['count'])
    require(count >= 0, f'Invalid TCK count: {path}')
    return count


def archived(root, settings, bundles, digests):
    root = root.resolve(strict=True)
    info = root / 'pipeline_info'
    ledger = info / 'observation_execution.json'
    census = root / 'cohort/provenance/cohort_tractograms_summary.json'
    source = dict(source=str(root), manifest=info/'analysis_manifest.json', runtime=info/'parameters.json',
                  execution=ledger if ledger.is_file() else None, census=census if census.is_file() else None)
    records = []
    for path in sorted((root / 'subjects').glob('sub-*/ses-*')):
        if not path.is_dir():
            continue
        s, v = path.parent.name, path.name
        base = path / '06_mni_niphd'
        names = {f'{s}_{v}_model-tensor_param-{key}_space-NIHPD_dwimap.nii.gz': key for key in ('fa','md','rd','ad')}
        metrics = {}
        for candidate in base.rglob('*_space-NIHPD_dwimap.nii.gz'):
            key = names.get(candidate.name)
            if key and candidate.is_file():
                require(key not in metrics, f'Duplicate {key} map for {(s,v)}')
                metrics[key] = candidate
        for b in bundles:
            stem = f'{s}_{v}_tract-{b}_space-NIHPD'
            files = dict(tck=base/'tractography'/f'{stem}_tractogram.tck',
                         density=base/'density_maps'/f'{stem}_density.nii.gz',
                         projection=base/'provenance'/f'{stem}_projection.json',
                         qc=path/'07_qc/subject_qc.json',
                         bundle_inventory=path/'03_tractography/final_bundles/bundle_inventory.json')
            files.update(metrics)
            records.append(dict(subject=s, session=v, bundle=b,
                                **{k: str(f.resolve()) if f.is_file() else None for k, f in files.items()}))
    return archive_records(source, records, bundles, digests)


def archive_records(source, records, bundles, digests):
    manifest = read(source['manifest'])
    runtime = read(source['runtime'])
    require(runtime.get('stub_run') is False, 'A real archived NeuroLines run with stub_run=false is required')
    require(manifest['template']['space'] == 'NIHPD' and manifest['global_connectome_name'] == 'THALtoBRAIN'
            and runtime['analysis'] == manifest['analysis'], 'Incompatible analysis or coordinate space')
    for key, digest in digests.items():
        require(manifest['resource_provenance'][key]['sha256'] == digest,
                f'{key} SHA-256 differs from the resource used for projection')
    execution = source.get('execution')
    census = source.get('census')
    known = {}
    if census:
        for b, report in read(census)['bundles'].items():
            for k, n in report.get('input_streamlines_per_subject', {}).items():
                s, v = json.loads(k)
                known[s, v, b] = int(n)
    require(execution or known, 'No observation execution ledger or historical cohort input-count census')
    present = {(r['subject'],r['session']) for r in records}
    missing = {(s,v) for s,v,_ in known} - present
    records.extend(dict(subject=s, session=v, bundle=b) for s,v in sorted(missing) for b in bundles)
    for record in records:
        for metric in ('fa','md','rd','ad'):
            if record.get(metric) is None:
                record.pop(metric, None)
        record['cohort'] = runtime.get('cohort_id') or None
        record['count_archive'] = known.get((record['subject'], record['session'], record['bundle']))
    metadata = {'source': source['source'], 'analysis': manifest['analysis'], 'source_runtime': runtime,
                'analysis_manifest_sha256': sha(source['manifest']),
                'parameters_sha256': sha(source['runtime']),
                'execution_ledger_sha256': sha(execution) if execution else None,
                'historical_count_census_sha256': sha(census) if known else None}
    return records, read(execution) if execution else None, metadata, set((s,v) for s,v,_ in known)


def check_product(row, key, ref, ledger):
    s, v = key
    b = row['bundle']
    if row.get('projection'):
        j = read(row['projection'])
        require(identity(j['meta']) == key and j['meta']['bundle_name'] == b and
                j['meta']['target_space'] == 'NIHPD', f'Incompatible projection provenance for {(s,v,b)}')
    if not row.get('tck') and not row.get('density') and b != 'THALtoBRAIN':
        inv = read(row['bundle_inventory']) if row.get('bundle_inventory') else {}
        counts = inv.get('counts', {})
        if inv:
            require(identity(inv['meta']) == key, f'Wrong bundle inventory {key}')
        require(counts.get(b) == 0 and row.get('count_archive') in (None, 0),
                f'Missing bundle without evidence of zero native curves for {(s,v,b)}')
        return 0
    require(row.get('tck') and row.get('density'), f'Missing paired NIHPD TCK/density for {(s,v,b)}')
    stem = f'{s}_{v}_tract-{b}_space-NIHPD'
    for field, suffix in [('tck','_tractogram.tck'), ('density','_density.nii.gz')]:
        require(Path(row[field]).name == stem + suffix, f'Incorrect individual {field} filename: {row[field]}')
    count = tck_header(row['tck'], ref)
    if row.get('count_archive') is not None:
        require(count == row['count_archive'], f'TCK count differs from historical census for {(s,v,b)}')
    require(row.get('projection') or row.get('count_archive') is not None or ledger,
            f'Missing projection or alternative publication provenance for {(s,v,b)}')
    same_grid(nib.load(row['density']), ref, row['density'])
    return count


def selected(value, prefix):
    tokens = value.split(',') if isinstance(value, str) else (value or [])
    return {x if x.startswith(prefix+'-') else prefix+'-'+x for x in tokens if x != 'all'}


def tab(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fields, delimiter='\t', lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def run(args):
    settings = read(args.settings)
    cohort = settings.get('cohort_id') or settings.get('cohort')
    require(isinstance(cohort, str) and re.fullmatch(r'[A-Za-z0-9_-]+', cohort), 'Supply exactly one cohort_id')
    settings['cohort_id'] = cohort
    bundles = settings.get('bundles', ['THALtoBRAIN'])
    bundles = [args.bundle] if args.bundle else (bundles.split(',') if isinstance(bundles,str) else bundles)
    require(bundles and len(set(bundles)) == len(bundles) and set(bundles) <= set(BUNDLES), 'Unknown or repeated bundle')
    ref, digests = resources(args.reference, args.mask)
    census = set()
    explicit = getattr(args, 'archive_sources', None)
    archived_mode = bool(args.root or explicit)
    if archived_mode:
        records, source, ledger_rows, from_ledger, seen = [], [], [], set(), set()
        if explicit:
            sources = read(explicit)
            require(sources, 'Archive source list is empty')
            grouped = [[] for _ in sources]
            for row in read(args.records):
                index = row.pop('source_index')
                require(type(index) is int and 0 <= index < len(sources), 'Invalid archive source index')
                grouped[index].append(row)
            inputs = (archive_records(src, rows, bundles, digests) for src,rows in zip(sources,grouped))
        else:
            roots = args.root if isinstance(args.root,list) else [args.root]
            inputs = (archived(root,settings,bundles,digests) for root in roots)
        for batch, journal, metadata, historical in inputs:
            ids = {r['subject'] for r in batch} | {s for s,v in historical}
            if journal:
                ids.update(r['subject'] for r in journal['observations'])
                from_ledger.update(identity(r) for r in journal['observations'])
                from_ledger.update(identity(r) for r in batch)
                ledger_rows.extend(journal['observations'])
            require(not (ids & seen), f'Participant ID collision across archives: {sorted(ids & seen)}')
            seen.update(ids)
            records.extend(batch)
            source.append(metadata)
            census.update(historical)
        execution = {'observations':ledger_rows} if ledger_rows else None
    else:
        data = read(args.records)
        records = data['records'] if isinstance(data, dict) else data
        exec_path = args.execution or (data.get('execution') if isinstance(data,dict) else None)
        require(exec_path, 'Live input requires the reconciled observation execution ledger')
        execution, source = read(exec_path), {'mode': 'live', 'execution_ledger_sha256': sha(exec_path)}
    if not archived_mode:
        from_ledger = {identity(r) for r in records+execution['observations']}
    indexed = {}
    origins = {}
    for r in records:
        key = identity(r)
        if r.get('cohort'):
            require(origins.setdefault(key[0],r['cohort']) == r['cohort'],f'Mixed cohorts for participant ID {key[0]}')
        if r['bundle'] not in bundles:
            continue
        bundle_rows = indexed.setdefault(key, {})
        require(r['bundle'] not in bundle_rows, f'Duplicate input row {key}, {r["bundle"]}')
        bundle_rows[r['bundle']] = r
    ledger = {}
    if execution is not None:
        for r in execution['observations']:
            k = identity(r)
            states = ledger.setdefault(k,{})
            require(r['branch'] not in states, f'Duplicate execution ledger branch {k}')
            states[r['branch']] = r['status']
        require(ledger, 'Empty execution ledger')
    subjects, sessions = selected(settings.get('participant_label'), 'sub'), selected(settings.get('session_label'), 'ses')
    universe = set(indexed) | set(ledger) | census
    require(subjects <= {s for s,v in universe} and sessions <= {v for s,v in universe}, 'Unknown subject/session selection')
    table = getattr(args,'participants',None)
    selection = None
    if table:
        from anatractpy.contracts import read_population, normalize_selection
        selection = read_population(table)
        for subject,visits in selection.items():
            available = {v for s,v in universe if s==subject}
            # Integrated upstream channels may already have applied the public label filters.
            if subjects and subject not in subjects:
                continue
            required = {v for v in visits if v and (not sessions or v in sessions)}
            if None in visits or required:
                require(available and required<=available,f'Unknown selected participant/visit: {subject}')
        with table.open(encoding='utf-8-sig',newline='') as f:
            for item in csv.DictReader(f,delimiter='\t'):
                label = item.get('cohort') or item.get('cohort_id')
                if label:
                    subject, = normalize_selection(item['participant_id'],'sub')
                    require(origins.setdefault(subject,label)==label,f'Mixed cohorts for participant ID {subject}')
    included, excluded = [], []
    observed = set()
    for k in sorted(universe):
        s, v = k
        state = ledger.get(k, {})
        reason = None
        if (subjects and s not in subjects) or (sessions and v not in sessions):
            reason = 'outside_selected_participants_or_sessions'
        elif selection is not None and not (s in selection and (None in selection[s] or v in selection[s])):
            reason = 'outside_participants_tsv'
        elif k in from_ledger:
            require(state, f'Observation absent from source execution ledger: {k}')
            for branch in ('tractography','reference'):
                require(branch in state, f'Incomplete execution ledger for {k}, {branch}')
                require(state[branch] != 'FAILED', f'Failed required projection branch for {k}: {branch}')
                if state[branch] != 'COMPLETED':
                    reason = f'{branch}_{state[branch]}'
                    break
        elif k not in census:
            raise ValueError(f'Observation absent from historical cohort census: {k}')
        if reason:
            excluded.append(dict(subject=s, session=v, reason=reason))
            continue
        rows = indexed.get(k,{})
        require(set(rows) == set(bundles), f'Missing requested bundle or observation {k}')
        qc_files = {r.get('qc') for r in rows.values()}
        require(len(qc_files) == 1, f'Inconsistent QC sources for {k}')
        qc_path = qc_files.pop()
        qc = read(qc_path) if qc_path else None
        if qc:
            require(identity(qc['meta']) == k, f'QC identity mismatch: {k}')
            status = qc['status']
            require(status in ('ok','warning','error'), f'Unrecognized QC status for {k}: {status}')
            if status == 'error' or qc.get('errors'):
                excluded.append(dict(subject=s, session=v, reason='subject_qc_error'))
                continue
        else:
            require(state and state.get('microstructure') != 'COMPLETED', f'Missing expected subject QC {k}')
            status = 'unavailable_optional_branches'
        require(s not in observed, f'Multiple eligible sessions for {s}; select one visit using --session_label')
        observed.add(s)
        for b in bundles:
            r = dict(rows[b])
            count = check_product(r, k, ref, state)
            for key in FILE_FIELDS:
                if r.get(key):
                    r[key] = str(Path(r[key]).resolve(strict=True))
                r[key + '_sha256'] = sha(r[key]) if r.get(key) else None
            for metric in ('fa','md','rd','ad'):
                if r.get(metric):
                    require(Path(r[metric]).name == f'{s}_{v}_model-tensor_param-{metric}_space-NIHPD_dwimap.nii.gz',
                            f'Unexpected {metric} map identity for {k}')
                    same_grid(nib.load(r[metric]), ref, r[metric])
            included.append(dict(r, cohort=origins.get(s,''), count=count, qc_status=status,
                                 qc_warnings=json.dumps(qc.get('warnings',[]) if qc else [])))
    require(len(observed) >= 2, 'At least two distinct eligible participants are needed')
    # Content-based identity is independent of channel arrival order and staged file names.
    columns = ('subject', 'session', 'bundle', 'count', 'tck_sha256', 'density_sha256', 'cohort', 'fa_sha256','md_sha256','rd_sha256','ad_sha256')
    sorted_rows = sorted(tuple(r[k] for k in columns) for r in included)
    scientific_id = hashlib.sha256(json.dumps(sorted_rows, separators=(',', ':')).encode()).hexdigest()
    provenance = dict(settings=settings, sources=source, sha256=digests, identity_digest=scientific_id,
                      participants=len(observed), excluded_observations=len(excluded), grid_shape=ref.shape,
                      affine=ref.affine.tolist(), qc_warning_policy='include and flag',
                      session_policy='one eligible visit per participant')
    if args.previous:
        previous = read(args.previous)
        old = previous['settings']
        keys = ('cohort_id', 'method', 'mdf', 'endpoint', 'seed', 'bootstrap', 'container', 'historical_seed')
        same = (previous.get('identity_digest') == scientific_id and previous.get('sha256') == digests
                and all(old.get(k) == settings.get(k) for k in keys)
                and all(sorted(old.get(k, [])) == sorted(settings.get(k, []))
                        for k in ('bundles', 'thresholds')))
        for k in ('bootstrap_fixed', 'bootstrap_reconstruction'):
            same = same and (settings.get(k, 0) >= old.get(k, 0) or not settings.get('bootstrap'))
        require(same, 'This output already contains a different construction or a longer bootstrap; use a new --outdir')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out/'rows.json').write_text(json.dumps(included, indent=2)+'\n')
    fields = ['fa','md','rd','ad','fa_sha256','md_sha256','rd_sha256','ad_sha256','cohort','subject','session','bundle','count','tck','density','projection','qc','qc_status',
              'qc_warnings','tck_sha256','density_sha256','qc_sha256','projection_sha256','bundle_inventory_sha256']
    tab(out/'participants.tsv', included, fields)
    tab(out/'excluded.tsv', excluded, ['subject','session','reason'])
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2, sort_keys=True)+'\n')
