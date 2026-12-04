"""NeuroLines nuclei operations."""
from __future__ import annotations
from .io import read_json, read_tsv_records

import csv
import json
import re
from collections import Counter
from pathlib import Path
import nibabel as nib
import numpy as np
import yaml
from nibabel.affines import apply_affine
import shutil


def labels_from_yaml(path):
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get('labels'), list) or not config['labels']:
        raise ValueError("Segmentation labels YAML must contain a non-empty 'labels' list")
    labels = []
    for index, entry in enumerate(config['labels']):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f'Invalid segmentation label entry at index {index}: {entry!r}')
        label_id, name = entry
        try:
            label_id = int(label_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid segmentation label ID at index {index}: {label_id!r}') from exc
        name = str(name).strip()
        if not re.fullmatch(r'[A-Za-z0-9_.() -]+', name) or name in {'.', '..'}:
            raise ValueError(f'Invalid segmentation label name at index {index}')
        labels.append((label_id, name))
    if len({x[0] for x in labels}) != len(labels) or len({x[1] for x in labels}) != len(labels):
        raise ValueError('Duplicate segmentation label IDs or names')
    return labels


def endpoint_report(source_tck, segmentation, global_region, labels):
    if segmentation.shape[:3] != global_region.shape[:3] or not np.allclose(
            segmentation.affine, global_region.affine, rtol=0, atol=1e-5):
        raise ValueError('Segmentation and global region mask have different geometry')
    region = global_region.get_fdata(dtype=np.float32) > 0
    rounded = np.rint(segmentation.get_fdata(dtype=np.float32)).astype(np.int32)
    wanted = {value for value, _ in labels}
    assigned_labels = np.where(region & np.isin(rounded, list(wanted)), rounded, -1)
    inverse = np.linalg.inv(segmentation.affine)
    counts = Counter({key: 0 for key in (
        'total_streamlines', 'assigned', 'unassigned_iglesias_background',
        'outside_global_thalamus', 'invalid_endpoint')})
    per_nucleus = Counter({value: 0 for value, _ in labels})
    for streamline in nib.streamlines.load(str(source_tck), lazy_load=True).tractogram.streamlines:
        counts['total_streamlines'] += 1
        if len(streamline) < 2:
            counts['invalid_endpoint'] += 1
            continue
        voxel = np.rint(apply_affine(inverse, np.asarray(streamline)[[0, -1]])).astype(int)
        if np.any(voxel < 0) or np.any(voxel >= region.shape):
            counts['invalid_endpoint'] += 1
            continue
        inside = np.asarray([region[tuple(index)] for index in voxel], dtype=bool)
        if np.count_nonzero(inside) != 1:
            counts['outside_global_thalamus'] += 1
            continue
        label_id = int(assigned_labels[tuple(voxel[np.flatnonzero(inside)[0]])])
        if label_id in wanted:
            counts['assigned'] += 1
            per_nucleus[label_id] += 1
        else:
            counts['unassigned_iglesias_background'] += 1
    if counts['outside_global_thalamus'] or counts['invalid_endpoint']:
        raise ValueError('Endpoint assignment found invalid or nonexclusive thalamic endpoints')
    if counts['assigned'] + counts['unassigned_iglesias_background'] != counts['total_streamlines']:
        raise ValueError('Endpoint assignment conservation check failed')
    return rounded, {'counts': dict(counts),
                     'per_nucleus': {str(key): per_nucleus[key] for key, _ in labels}}


def prepare_assignment(args):
    labels = labels_from_yaml(args.labels)
    segmentation = nib.load(str(args.segmentation))
    region = nib.load(str(args.global_mask))
    report = {}
    if args.mode == 'endpoint':
        rounded, report = endpoint_report(args.source_tck, segmentation, region, labels)
    else:
        rounded = np.rint(segmentation.get_fdata(dtype=np.float32)).astype(np.int32)
    nib.save(nib.Nifti1Image(rounded, segmentation.affine, segmentation.header),
             'rounded_segmentation.nii.gz')
    Path('endpoint_assignment.json').write_text(json.dumps(report, indent=2) + '\n')
    with Path('nuclei_manifest.tsv').open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(('label_id', 'nucleus_name', 'expected_count'))
        for label_id, name in labels:
            writer.writerow((label_id, name,
                             report.get('per_nucleus', {}).get(str(label_id), '')))


def collect_density(args):
    root = args.output_dir.resolve()
    masks = root / 'masks'
    tracts = root / 'tractograms'
    densities = root / 'density_maps'
    for directory in (masks, tracts, densities):
        directory.mkdir(parents=True, exist_ok=True)
    by_id = {int(folder.name.removeprefix('nucleus_')): folder
             for folder in args.nucleus_dirs}
    requested = read_tsv_records(args.manifest, encoding=None)
    if len(by_id) != len(requested):
        raise ValueError('Missing or duplicate nucleus products')
    records = []
    for row in requested:
        label_id, name = int(row['label_id']), row['nucleus_name']
        folder = by_id[label_id]
        record = read_json(folder / 'record.json')
        if record['label_id'] != label_id or record['nucleus_name'] != name:
            raise ValueError(f'Nucleus record mismatch for {label_id}')
        mask_path = masks / f'{name}_mask.nii.gz'
        shutil.copyfile(folder / 'mask.nii.gz', mask_path)
        record['mask_path'] = str(mask_path)
        record['tractogram_path'] = ''
        record['density_path'] = ''
        if record['status'] == 'success':
            tract_path = tracts / f'{name}_tracts.tck'
            density_path = densities / f'{name}_density.nii.gz'
            shutil.copyfile(folder / 'tracts.tck', tract_path)
            shutil.copyfile(folder / 'density.nii.gz', density_path)
            record['tractogram_path'] = str(tract_path)
            record['density_path'] = str(density_path)
        records.append(record)
    successes = sum(record['status'] == 'success' for record in records)
    reasons = Counter(record['reason'] for record in records if record['reason'])
    base = args.subject + (f'_{args.session}' if args.session else '')
    report = {
        'meta': {'id': base, 'subject': args.subject, 'session': args.session},
        'inputs': {
            'segmentation_dwi': str(args.segmentation.resolve()),
            'source_tractogram': str(args.source_tck.resolve()),
            'reference_b0': str(args.reference_b0.resolve()),
            'global_region_mask': str(args.global_mask.resolve()),
        },
        'methods': {
            'nuclei_streamline_assignment': args.mode,
            'intersection_definition': 'streamline intersects nucleus mask',
            'endpoint_definition': (
                'exactly one streamline endpoint lies inside the global thalamus mask; '
                'the streamline is assigned exclusively to the discrete Iglesias nucleus '
                'label at that endpoint'),
            'endpoint_voxelisation': 'nearest_voxel_np_rint',
            'endpoint_nuclear_masks': 'Iglesias_label AND global_thalamus_mask',
            'endpoint_tckedit_ends_only': args.mode == 'endpoint',
        },
        'outputs': {'masks_dir': str(masks), 'tractograms_dir': str(tracts),
                    'density_maps_dir': str(densities)},
        'summary': {'requested_nuclei_count': len(requested),
                    'success_count': successes,
                    'skipped_count': len(requested) - successes,
                    'reason_counts': dict(reasons)},
        'nucleus_records': records,
    }
    endpoint = read_json(args.endpoint_report)
    if endpoint:
        report['endpoint_assignment'] = endpoint
    (root / 'thalamic_nuclei_inventory.json').write_text(json.dumps(report, indent=2) + '\n')
    fields = ('label_id', 'nucleus_name', 'status', 'reason', 'mask_voxel_count',
              'streamline_count', 'density_voxel_count', 'density_sum',
              'mask_path', 'tractogram_path', 'density_path')
    with (root / 'thalamic_nuclei_inventory.tsv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows({field: record[field] for field in fields} for record in records)


def restore_header(args):
    segmentation = nib.load(args.segmentation)
    mask_image = nib.load(args.mask)
    mask = np.asarray(mask_image.dataobj)
    if (mask.ndim != 3 or mask.shape != segmentation.shape
            or not np.allclose(mask_image.affine, segmentation.affine, rtol=0, atol=1e-5)
            or not np.all((mask == 0) | (mask == 1))):
        raise ValueError('The MRtrix mask must be binary and match the segmentation grid')
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), segmentation.affine,
                            segmentation.header), args.output)
