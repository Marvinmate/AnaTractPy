"""NeuroLines consensus operations."""
from __future__ import annotations

import json
from pathlib import Path
import nibabel as nib
import numpy as np
from dipy.io.stateful_tractogram import StatefulTractogram
from dipy.io.streamline import load_tractogram, save_tractogram


from .consensus_diagnostics import annotate_and_write


EPS = 1e-6


def observation_key(record):
    """Unambiguous identity; never use this serialization to order random draws."""
    return json.dumps([record["subject"], record["session"]], separators=(",", ":"))


def threshold_key(value):
    # Preserve historical default filenames, without rounding custom thresholds
    # onto the same output path (e.g. 0.501 and 0.504).
    historical = f'{value:.2f}'
    return historical if float(historical) == value else str(value)


def parse_record(value: str) -> dict:
    parts = value.split("|", 3)

    if len(parts) != 4:
        raise ValueError(
            "Each --input entry must be "
            "'subject|session|bundle_name|tractogram'"
        )

    subject, session, bundle_name, tractogram = parts

    if not subject:
        raise ValueError(f"Missing subject in record: {value}")

    if not bundle_name:
        raise ValueError(f"Missing bundle_name in record: {value}")

    return {
        "subject": subject,
        "session": session,
        "bundle_name": bundle_name,
        "tractogram": Path(tractogram),
    }


def parse_thresholds(value: str) -> list[float]:
    thresholds = []

    for item in value.split(","):
        item = item.strip()

        if not item:
            continue

        threshold = float(item)

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"Threshold must be between 0 and 1: {threshold}"
            )

        thresholds.append(threshold)

    if not thresholds:
        raise ValueError("No valid consensus thresholds supplied.")

    return sorted(set(thresholds))


def load_presence_map(record: dict, reference: Path,
                      ref_img: nib.spatialimages.SpatialImage) -> tuple[int, int]:
    """Validate a scilpy binary map and retain counts for provenance."""
    image = nib.load(str(record["presence_map"]))
    if image.shape[:3] != ref_img.shape[:3] or not np.allclose(image.affine, ref_img.affine, atol=1e-5, rtol=0):
        raise ValueError(f"presence-map grid differs from reference: {record['presence_map']}")
    data = np.asarray(image.dataobj)
    if data.ndim != 3 or not np.isin(data, (0, 1)).all():
        raise ValueError(f"presence map is not binary: {record['presence_map']}")
    sft = load_tractogram(str(record["tractogram"]), str(reference), bbox_valid_check=False)
    return int(np.count_nonzero(data)), len(sft.streamlines)


def compute_geomean_scores(
    tractogram_path: Path,
    reference_path: Path,
    projected_tractogram: Path,
) -> tuple[StatefulTractogram, np.ndarray]:
    projected = load_tractogram(
        str(projected_tractogram), "same", bbox_valid_check=False)
    output_sft = load_tractogram(
        str(tractogram_path), str(reference_path), bbox_valid_check=False)

    # Compare both geometries in the same physical coordinate convention.
    # TRK header round-trips can introduce small float32 errors.
    for sft in (projected, output_sft):
        sft.to_rasmm()
        sft.to_center()
    if len(output_sft.streamlines) != len(projected.streamlines):
        raise ValueError("projected tractogram count differs from source")
    if "occurrence" not in projected.data_per_point:
        raise ValueError("projected tractogram has no occurrence data")
    dpp = projected.data_per_point["occurrence"]
    if len(dpp) != len(projected.streamlines):
        raise ValueError("occurrence count differs from streamline count")

    scores = np.zeros(len(projected.streamlines), dtype=np.float64)
    for i, (source, curve, values) in enumerate(zip(
        output_sft.streamlines, projected.streamlines, dpp
    )):
        if (source.shape != curve.shape or not np.isfinite(source).all()
                or not np.isfinite(curve).all()
                or not np.allclose(source, curve, atol=1e-4, rtol=0)):
            raise ValueError(f"projected streamline {i} geometry/order differs from source")
        x = np.asarray(values, dtype=np.float64).reshape(-1)
        if x.size != len(curve):
            raise ValueError(f"occurrence vertex count differs for streamline {i}")
        if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError(f"invalid occurrence values for streamline {i}")
        if x.size:
            # Preserve the historical score for valid inputs, including EPS.
            scores[i] = float(np.exp(np.mean(np.log(x + EPS))))
    return output_sft, scores


def cohort(args):
    records = [parse_record(value) for value in args.input]
    for paths, label in ((args.presence_maps, 'presence map'),
                         (args.loo_maps, 'leave-one-out map'),
                         (args.projected_tractograms, 'projected tractogram')):
        if len(paths) != len(records):
            raise ValueError(f'one {label} is required per input tractogram')
    for record, presence, loo, projected in zip(records, args.presence_maps,
                                                 args.loo_maps, args.projected_tractograms):
        record['presence_map'] = presence.resolve()
        record['loo_map'] = loo.resolve()
        record['projected_tractogram'] = projected.resolve()
    bundles = {record['bundle_name'] for record in records}
    if len(bundles) != 1:
        raise ValueError('one consensus bundle is required per task')
    bundle = next(iter(bundles))
    ids = [(record['subject'], record['session']) for record in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f'{bundle}: duplicate observation entries detected: {ids}')
    reference = args.reference.resolve()
    if not reference.exists():
        raise FileNotFoundError(reference)
    for record in records:
        if not record['tractogram'].exists():
            raise FileNotFoundError(record['tractogram'])
    ref_img = nib.load(str(reference))
    if len(ref_img.shape) < 3:
        raise RuntimeError('Reference image must be at least 3D.')
    dimensions = tuple(int(value) for value in ref_img.shape[:3])
    thresholds = parse_thresholds(args.thresholds)
    root = args.output_dir.resolve()
    tract_dir = root / 'tractograms'
    occurrence_dir = root / 'occurrence_maps'
    provenance_dir = root / 'provenance'
    for folder in (tract_dir, occurrence_dir, provenance_dir):
        folder.mkdir(parents=True, exist_ok=True)
    summary = {
        'method': 'leave-one-observation-out_geometric_mean_occurrence',
        'observation_unit': 'subject/session',
        'observations': [{'subject': r['subject'], 'session': r['session'],
                          'bundle': r['bundle_name']} for r in records],
        'reference': str(reference), 'thresholds': thresholds,
        'random_seed': args.seed, 'bundles': {},
    }
    if len(records) < 2:
        summary['bundles'][bundle] = {
            'status': 'skipped', 'reason': 'fewer_than_2_subjects',
            'n_subjects': len(records),
        }
    else:
        # Sorting by the actual identity preserves the historical RNG offsets.
        records.sort(key=lambda row: (row['subject'], row['session']))
        subjects = [observation_key(row) for row in records]
        count = len(records)
        streamline_counts = {}
        for record, subject in zip(records, subjects):
            _, streamline_counts[subject] = load_presence_map(record, reference, ref_img)

        occurrence_img = nib.load(str(args.occurrence_map))
        if (occurrence_img.shape != dimensions or
                not np.allclose(occurrence_img.affine, ref_img.affine, atol=1e-5, rtol=0)):
            raise ValueError('occurrence-map grid differs from reference')
        occurrence = np.asarray(occurrence_img.dataobj, dtype=np.float32)
        if not np.isfinite(occurrence).all() or np.any((occurrence < 0) | (occurrence > 1)):
            raise ValueError('invalid occurrence-map fractions')
        occurrence_file = occurrence_dir / (
            f'cohort_N{count}_tract-{bundle}_space-NIHPD_occurrence.nii.gz')
        nib.save(nib.Nifti1Image(occurrence, ref_img.affine, ref_img.header),
                 str(occurrence_file))

        streamed_writer = getattr(args, "streamed_tck_writer", None)
        results = {}
        for record, subject in zip(records, subjects):
            if getattr(args, 'prepare_observation', None):
                args.prepare_observation(record)
            loo_img = nib.load(str(record['loo_map']))
            if (loo_img.shape != dimensions or
                    not np.allclose(loo_img.affine, ref_img.affine, atol=1e-5, rtol=0)):
                raise ValueError(f"leave-one-out grid differs: {record['loo_map']}")
            loo = np.asarray(loo_img.dataobj, dtype=np.float32)
            if not np.isfinite(loo).all() or np.any((loo < 0) | (loo > 1)):
                raise ValueError(f"invalid leave-one-out fractions: {record['loo_map']}")
            if streamline_counts[subject] == 0:
                # scilpy emits no TRK for an empty TCK; the historical projection
                # returned an empty per-point array and an empty score vector.
                sft = load_tractogram(str(record['tractogram']), str(reference),
                                      bbox_valid_check=False)
                sft.to_rasmm()
                scores = np.zeros(0, dtype=np.float64)
            else:
                sft, scores = compute_geomean_scores(
                    record['tractogram'], reference, record['projected_tractogram'])
            results[subject] = (None if streamed_writer else sft, scores)
            if getattr(args, 'release_observation', None):
                args.release_observation(record)

        bundle_summary = {
            'status': 'completed', 'n_subjects': count,
            'input_streamlines_per_subject': streamline_counts,
            'occurrence_map': occurrence_file.name, 'thresholds': {},
        }
        for threshold in thresholds:
            label = threshold_key(threshold)
            qualifying = {subject: np.flatnonzero(results[subject][1] >= threshold)
                          for subject in subjects}
            qualifying_counts = {subject: int(len(indices))
                                 for subject, indices in qualifying.items()}
            balanced = min(qualifying_counts.values())
            if balanced == 0:
                bundle_summary['thresholds'][label] = {
                    'status': 'skipped', 'qualifying_per_subject': qualifying_counts,
                    'balanced_streamlines_per_subject': 0, 'final_streamline_count': 0,
                }
                continue

            selected = []
            selected_indices = {}
            for index, subject in enumerate(subjects):
                indices = qualifying[subject]
                rng = np.random.default_rng(args.seed + int(round(threshold * 10000)) + index)
                if len(indices) > balanced:
                    indices = np.sort(rng.choice(indices, size=balanced, replace=False))
                if streamed_writer:
                    selected_indices[subject] = indices
                else:
                    selected.extend(list(results[subject][0].streamlines[indices]))
            output = tract_dir / (
                f'cohort_N{count}_tract-{bundle}_space-NIHPD_consensus-geomean-{label}.tck')
            if streamed_writer:
                # Read at most one participant geometry at a time. RNG and output order
                # are exactly those of the historical in-memory selection above.
                def curves():
                    for record, subject in zip(records, subjects):
                        individual = load_tractogram(str(record['tractogram']), str(reference),
                                                     bbox_valid_check=False)
                        individual.to_rasmm()
                        yield from individual.streamlines[selected_indices[subject]]
                streamed_writer(output, curves())
            else:
                consensus = StatefulTractogram.from_sft(selected, results[subjects[0]][0])
                save_tractogram(consensus, str(output), bbox_valid_check=False)
            bundle_summary['thresholds'][label] = {
                'status': 'completed', 'qualifying_per_subject': qualifying_counts,
                'balanced_streamlines_per_subject': int(balanced),
                'final_streamline_count': int(balanced * count if streamed_writer else len(selected)), 'tractogram': output.name,
            }
        summary['bundles'][bundle] = bundle_summary
    annotate_and_write(summary, provenance_dir / 'consensus_quota_diagnostics.tsv')
    with (provenance_dir / 'cohort_tractograms_summary.json').open('w') as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
