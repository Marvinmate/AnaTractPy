"""NeuroLines contracts operations."""
from __future__ import annotations
from .io import read_json

import argparse
import csv
import glob
from fnmatch import fnmatchcase
import json
import re
from pathlib import Path
import hashlib
from typing import Any
import yaml
import shutil


PATTERNS = {
    't1': 'anat/*_space-T1w_desc-preproc_T1w.nii.gz',
    'mask': 'anat/*_space-T1w_desc-brain_mask.nii.gz',
    'atlas': 'anat/*_space-DWI_seg-*_dseg.nii.gz',
    'atlas_dilated': 'anat/*_seg-*_desc-dilated_dseg.nii.gz',
    'lut': 'anat/*_seg-*_desc-labels_dseg.txt',
    'b0': 'dwi/*_desc-preproc_b0.nii.gz',
    **{metric: f'dwi/*_model-tensor_param-{metric}_dwimap.nii.gz' for metric in ['fa', 'md', 'rd', 'ad']},
    'affine': 'xfm/*_from-T1w_to-dwi_mode-image_desc-affine_xfm.mat',
    'warp': 'xfm/*_from-T1w_to-dwi_mode-image_desc-warp_xfm.nii.gz',
    'inverse_warp': 'xfm/*_from-dwi_to-T1w_mode-image_desc-warp_xfm.nii.gz',
}


BRANCH_INPUTS = {
    'tractography': ['tractogram', 'atlas', 'lut', 'b0'],
    'connectivity': ['tractogram', 'atlas', 'lut', 'b0', 'atlas_dilated'],
    'nuclei': ['tractogram', 'atlas', 'lut', 'b0', 't1', 'affine', 'warp', 'freesurfer'],
    'microstructure': ['tractogram', 'atlas', 'lut', 'b0', 't1', 'affine', 'warp', 'freesurfer', 'fa', 'md', 'rd', 'ad'],
    # Current orchestration still couples reference-space preparation to all DTI maps.
    'reference': ['tractogram', 'atlas', 'lut', 'b0', 't1', 'mask', 'affine', 'warp', 'inverse_warp', 'fa', 'md', 'rd', 'ad'],
}


def normalize_selection(value, prefix):
    if value is None or value == '':
        return None
    tokens = value if isinstance(value, list) else str(value).split(',')
    tokens = [str(x).strip() for x in tokens]
    if len(tokens) == 1 and tokens[0].lower() == 'all':
        return None
    if not tokens or any(not re.fullmatch(r'(?:' + prefix + r'-)?[A-Za-z0-9]+', t) or t.lower() == 'all' for t in tokens):
        raise ValueError(f'Invalid {prefix} selection: {value!r}')
    return {t if t.startswith(prefix + '-') else prefix + '-' + t for t in tokens}


def read_population(path):
    if not path:
        return None
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not reader.fieldnames or 'participant_id' not in reader.fieldnames:
            raise ValueError('participants.tsv requires participant_id')
        rows = list(reader)
    population = {}
    seen = set()
    for row in rows:
        subjects = normalize_selection(row['participant_id'], 'sub')
        sessions = normalize_selection(row.get('session_id'), 'ses')
        if not subjects or len(subjects) != 1 or (sessions is not None and len(sessions) != 1):
            raise ValueError('Each population row must identify one participant and optionally one session')
        subject = next(iter(subjects))
        session = next(iter(sessions)) if sessions else None
        if (subject, session) in seen:
            raise ValueError(f'Duplicate population row: {subject}/{session}')
        seen.add((subject, session))
        population.setdefault(subject, set()).add(session)
    if not population:
        raise ValueError('participants.tsv contains no observations')
    return population


def entities(path):
    return dict(re.findall(r'(?:^|_)(sub|ses|acq|run|seg|space)-([^_\.]+)', Path(path).name))


def validate_headers(files):
    """Check readable headers and voxel-index compatibility where required.

    Does not resample, repair images, or inspect every streamline/voxel.
    ANTs displacement fields deliberately retain their vector dimensions.
    """
    import nibabel as nib
    import numpy as np
    images, problems = {}, []
    for key, path in files.items():
        if not str(path).endswith(('.nii', '.nii.gz')):
            continue
        try:
            img = nib.load(path)
            if min(img.shape[:3]) <= 0 or not np.isfinite(img.affine).all() or abs(np.linalg.det(img.affine[:3, :3])) < 1e-12:
                raise ValueError('invalid spatial dimensions or affine')
            if key not in ('warp', 'inverse_warp') and len(img.shape) != 3:
                raise ValueError('expected a scalar 3-D image')
            images[key] = img
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            problems.append(f'{key}:unreadable_or_invalid_header:{exc}')
    # These maps are indexed against DWI density maps by the current
    # microstructure algorithm; an affine mismatch is not safe to ignore.
    if 'b0' in images:
        reference = images['b0']
        for key in ('fa', 'md', 'rd', 'ad'):
            if key in images and (images[key].shape != reference.shape or not np.allclose(images[key].affine, reference.affine, rtol=0, atol=1e-4)):
                problems.append(f'{key}:grid_differs_from_dwi_reference')
    if 'tractogram' in files:
        try:
            tract = nib.streamlines.load(files['tractogram'], lazy_load=True)
            if not np.isfinite(tract.tractogram.affine_to_rasmm).all():
                raise ValueError('non-finite tractogram affine')
        except (OSError, ValueError, nib.streamlines.tractogram_file.HeaderError) as exc:
            problems.append(f'tractogram:unreadable_or_invalid_header:{exc}')
    return problems


def choose_tracts(tracks, strategy):
    choices = {
        'pft': [p for p in tracks if '_track-pft_' in p.name],
        'sdstream_ensemble': [p for p in tracks if '_track-sdstream_desc-ensemble_' in p.name],
        'sdstream': [p for p in tracks if '_track-sdstream_' in p.name and '_desc-ensemble_' not in p.name],
    }
    if strategy == 'auto':
        return next((paths for paths in choices.values() if paths), [])
    if strategy not in choices:
        raise ValueError(f'Unknown tractogram strategy: {strategy}')
    return choices[strategy]


def validate_observation(observation, settings, explicit):
    subject, session = observation['subject'], observation['session']
    source_session = None if session == 'ses-no-session' else session
    meta = dict(id=f'{subject}-{session}', subject=subject, session=session)
    record = dict(meta=meta, files={}, candidates={}, entities={}, branches={}, reasons=[])
    if not observation['selected']:
        return dict(record, status='EXCLUDED', reasons=['outside_population_or_selection'])
    files = [Path(value) for value in observation['inputs']]
    names = [(f, f'{f.parent.name}/{f.name}') for f in files]
    candidates = {key: [f for f, name in names if fnmatchcase(name, pattern)]
                  for key, pattern in PATTERNS.items()}
    if explicit is None:
        tracks = [f for f, name in names if fnmatchcase(name, 'dwi/*_tract-wholebrain_track-*_tractogram.trk')]
        candidates['tractogram'] = choose_tracts(tracks, settings.get('whole_brain_strategy','pft'))
    else:
        candidates['tractogram'] = [p for p in map(Path, explicit) if
            (p.parent.parent.name == subject if source_session is None else
             p.parent.parent.name == session and p.parent.parent.parent.name == subject)]
    candidates['freesurfer'] = [Path(observation['freesurfer'])] if observation['freesurfer'] else []
    for key, values in candidates.items():
        record['candidates'][key] = [str(p.resolve()) for p in values]
        # FreeSurfer candidates are directories selected by the exact
        # observation key above, not BIDS filenames. Parsing a directory
        # sub-X-ses-Y as a filename incorrectly makes sub='X-ses-Y'.
        record['entities'][key] = (
            [{'sub': subject[4:], **({'ses': source_session[4:]} if source_session else {})} for p in values]
            if key == 'freesurfer' else [entities(p) for p in values]
        )
        if len(values) == 1:
            record['files'][key] = str(values[0].resolve())
    ambiguous = [key for key, values in candidates.items() if len(values) > 1]
    if ambiguous:
        record.update(status='AMBIGUOUS_INPUT', reasons=[f'multiple_candidates:{key}' for key in ambiguous])
    else:
        required_branches = settings.get('required_branches', list(BRANCH_INPUTS))
        unknown_branches = [branch for branch in required_branches if branch not in BRANCH_INPUTS]
        if unknown_branches:
            raise ValueError(f'Unknown required branches: {unknown_branches}')

        for branch in required_branches:
            required = BRANCH_INPUTS[branch]
            missing = [key for key in required if key not in record['files']]
            if 'freesurfer' in missing and settings.get('run_freesurfer') and 't1' in record['files']:
                missing.remove('freesurfer')
            record['branches'][branch] = {'status': 'MISSING_INPUT' if missing else 'VALID', 'missing': missing}
        record['status'] = 'VALID' if any(b['status'] == 'VALID' for b in record['branches'].values()) else 'MISSING_INPUT'
        record['reasons'] = [f'{branch}:missing:{",".join(value["missing"])}' for branch, value in record['branches'].items() if value['missing']]
        atlas_names = {entities(record['files'][k]).get('seg') for k in ['atlas', 'atlas_dilated', 'lut'] if k in record['files']}
        if len(atlas_names) > 1:
            record.update(status='INVALID_INPUT', reasons=record['reasons'] + ['atlas_entities_disagree'])
        meta['atlas'] = next(iter(atlas_names)) if len(atlas_names) == 1 else None
        identity_problems = []
        if not re.fullmatch(r'sub-[A-Za-z0-9]+', subject) or not re.fullmatch(r'ses-[A-Za-z0-9-]+', session):
            identity_problems.append('invalid_subject_or_session_identifier')

        for key, paths in record['entities'].items():
            for identifiers in paths:
                subject_mismatch = identifiers.get('sub', subject[4:]) != subject[4:]

                # Non-sessioned source filenames legitimately contain
                # no ses-* entity. ses-no-session exists only in the
                # NeuroLines observation identity.
                if source_session is None:
                    session_mismatch = 'ses' in identifiers
                else:
                    session_mismatch = identifiers.get('ses', source_session[4:]) != source_session[4:]

                if subject_mismatch or session_mismatch:
                    identity_problems.append(f'{key}:filename_identity_differs_from_directory')
        content_problems = validate_headers(record['files']) if settings.get('validate_content', True) else []
        if identity_problems or content_problems:
            record.update(status='INVALID_INPUT', reasons=record['reasons'] + identity_problems + content_problems)
    return record


def build_contract(root, settings, participants=None):
    """Compatibility input adapter for standalone callers passing a derivative root."""
    root = Path(root).resolve(strict=True)
    subjects = normalize_selection(settings.get('participant_label'), 'sub')
    sessions = normalize_selection(settings.get('session_label'), 'ses')
    members = read_population(participants)
    rows = []
    for directory in sorted(root.glob('sub-*')):
        if not directory.is_dir():
            continue
        subject = directory.name
        for visit in sorted(p for p in directory.glob('ses-*') if p.is_dir()) or [directory]:
            physical = visit.name if visit != directory else None
            session = physical or 'ses-no-session'
            allowed = members.get(subject, set()) if members is not None else {None}
            selected = ((not subjects or subject in subjects) and (not sessions or session in sessions)
                        and (None in allowed or physical in allowed))
            paths = [str(p) for group in ('anat','dwi','xfm') for p in sorted((visit/group).glob('*'))] if selected else []
            fs = Path(settings['freesurfer_dir']) / (f'{subject}-{session}' if physical else subject) if settings.get('freesurfer_dir') else None
            rows.append(dict(subject=subject,session=session,selected=selected,inputs=paths,
                             freesurfer=str(fs) if selected and fs and (fs/'mri/aseg.mgz').is_file() else None))
    explicit = settings.get('whole_brain_tractogram')
    header = dict(requested=subjects or [], declared=members or {}, tracks=glob.glob(explicit) if explicit else None)
    return observation_contract(rows, header, settings, participants)


def observation_contract(observations, header, settings, participants=None):
    observations = sorted(observations, key=lambda row: (row['subject'], row['session']))
    identities = [(row['subject'], row['session']) for row in observations]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate subject/session in observation manifest')
    discovered = {row['subject'] for row in observations}
    records = [validate_observation(row, settings, header['tracks']) for row in observations]
    counts = {status: sum(r['status'] == status for r in records) for status in ['VALID', 'EXCLUDED', 'MISSING_INPUT', 'AMBIGUOUS_INPUT', 'INVALID_INPUT']}
    return {'schema_version': '1.0', 'adapter': 'neurolines_derivatives_v1', 'validation_scope': ('discovery_cardinality_identity_headers_dti_grid' if settings.get('validate_content', True) else 'stub_discovery_cardinality_identity_only'), 'observation_unit': 'subject/session',
            'population_source': 'input_observations', 'explicit_population_filter': str(participants) if participants else None,
            'unmatched_requested_subjects': sorted(set(header["requested"]) - discovered),
            'unmatched_population_subjects': sorted(set(header["declared"]) - discovered),
            'branch_required': {branch: BRANCH_INPUTS[branch] for branch in settings.get('required_branches', list(BRANCH_INPUTS))},
            'counts': counts, 'observations': records}


def input_contract(args):
    settings = read_json(args.settings)
    if bool(args.root) == bool(args.observations):
        raise ValueError('Supply exactly one of --root or --observations')
    if args.observations:
        with Path(args.observations).open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        header, = [row for row in rows if 'requested' in row]
        report = observation_contract([row for row in rows if 'subject' in row], header, settings, args.participants)
    else:
        report = build_contract(args.root, settings, args.participants)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'input_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    with (output / 'input_contract.tsv').open('w', newline='') as stream:
        fields = ['subject', 'session', 'id', 'status', 'reason'] + list(PATTERNS) + ['tractogram', 'freesurfer']
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for record in report['observations']:
            writer.writerow({**{k: record['meta'][k] for k in ['subject', 'session', 'id']},
                             'status': record['status'], 'reason': ';'.join(record['reasons']), **record['files']})


class LabelContractError(ValueError):
    """Raised before scientific computation when a label asset is invalid."""


REQUIRED_COLUMNS = ("label_id", "name", "hemisphere", "parent_region", "enabled")


OPTIONAL_COLUMNS = ("canonical_order", "provider", "parcellation_id", "structure_class", "provenance")


ALLOWED_COLUMNS = set(REQUIRED_COLUMNS + OPTIONAL_COLUMNS)


HEMISPHERES = {"left", "right", "bilateral", "midline", "none"}


TRUE = {"true", "1", "yes"}; FALSE = {"false", "0", "no"}


def read_runtime_lut(path: Path, *, full_name: bool = False,
                     allow_missing: bool = False) -> dict[int, str]:
    """Read numeric LUTs while preserving each caller's historical name rule."""
    labels: dict[int, str] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.strip().split()
            if not parts or line.lstrip().startswith("#"):
                continue
            try:
                label_id = int(parts[0])
            except ValueError:
                continue
            if len(parts) < 2 and not allow_missing:
                continue
            if full_name:
                words = []
                for token in parts[1:]:
                    if token.lstrip("-").isdigit():
                        break
                    words.append(token)
                name = " ".join(words) if words else f"label_{label_id}"
            else:
                name = parts[1] if len(parts) > 1 else f"label_{label_id}"
            labels[label_id] = name
    return labels


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_labels(path: Path) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    if not path.is_file():
        raise LabelContractError(f"labels file does not exist: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise LabelContractError(f"labels file is empty: {path}")
        header = tuple(item.strip() for item in reader.fieldnames)
        if len(header) != len(set(header)):
            raise LabelContractError(f"labels header has duplicate column: {path}")
        missing = [item for item in REQUIRED_COLUMNS if item not in header]
        unknown = [item for item in header if item not in ALLOWED_COLUMNS]
        if missing:
            raise LabelContractError(f"labels header missing required column(s): {', '.join(missing)}")
        if unknown:
            raise LabelContractError(f"labels header has unsupported column(s): {', '.join(unknown)}")
        rows = list(reader)
    if not rows:
        raise LabelContractError(f"labels file has no data rows: {path}")
    result: list[dict[str, Any]] = []; ids: set[int] = set()
    for number, raw in enumerate(rows, start=2):
        if None in raw or any(value is None for value in raw.values()):
            raise LabelContractError(f"labels row {number} is ambiguous")
        row = {key: (raw.get(key) or "").strip() for key in header}
        try: label_id = int(row["label_id"])
        except ValueError as exc: raise LabelContractError(f"labels row {number}: label_id must be an integer") from exc
        if label_id == 0: raise LabelContractError(f"labels row {number}: label_id 0 is image background, not an anatomical label")
        if label_id in ids: raise LabelContractError(f"labels row {number}: duplicate label_id {label_id}")
        ids.add(label_id)
        if not row["name"]: raise LabelContractError(f"labels row {number}: name is required")
        if row["hemisphere"] not in HEMISPHERES: raise LabelContractError(f"labels row {number}: invalid hemisphere {row['hemisphere']!r}")
        if not row["parent_region"]: raise LabelContractError(f"labels row {number}: parent_region is required")
        enabled = row["enabled"].lower()
        if enabled in TRUE: enabled_bool = True
        elif enabled in FALSE: enabled_bool = False
        else: raise LabelContractError(f"labels row {number}: enabled must be a boolean")
        canonical = row.get("canonical_order", "")
        if canonical:
            try: canonical_value = int(canonical)
            except ValueError as exc: raise LabelContractError(f"labels row {number}: canonical_order must be an integer") from exc
        else: canonical_value = label_id
        result.append({**row, "label_id": label_id, "enabled": enabled_bool, "canonical_order": canonical_value})
    return sorted(result, key=lambda item: (item["canonical_order"], item["label_id"])), header


def select_semantic_labels(
    rows: list[dict[str, Any]],
    *,
    structure_class: str | None = None,
    parent_region: str | None = None,
    hemisphere: str | None = None,
    enabled_only: bool = True,
) -> list[dict[str, Any]]:
    """Select labels from canonical metadata, never from label-name heuristics."""
    if hemisphere is not None and hemisphere not in HEMISPHERES:
        raise LabelContractError(f"invalid hemisphere selector: {hemisphere!r}")

    selected = []

    for row in rows:
        if enabled_only and not bool(row.get("enabled", False)):
            continue

        if structure_class is not None:
            value = str(row.get("structure_class", "")).strip()
            if not value or value == "unresolved":
                raise LabelContractError(
                    f"label {row['label_id']} ({row['name']}): "
                    "structure_class is required for semantic selection"
                )
            if value != structure_class:
                continue

        if parent_region is not None:
            value = str(row.get("parent_region", "")).strip()
            if not value:
                raise LabelContractError(
                    f"label {row['label_id']} ({row['name']}): "
                    "parent_region is required for semantic selection"
                )
            if value != parent_region:
                continue
        if hemisphere is not None and row["hemisphere"] != hemisphere:
            continue

        selected.append(row)

    return selected


def labels_by_id(
    rows: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Return canonical label metadata indexed by label_id."""
    return {int(row["label_id"]): row for row in rows}


def reconcile(contract, events, run_subject=True):
    observed = {}
    known = {record['meta']['id'] for record in contract['observations']}
    for event in events:
        key = (event['id'], event['branch'])
        if key in observed:
            raise ValueError(f'Duplicate branch completion: {key}')
        if event['id'] not in known:
            raise ValueError(f'Unexpected completed observation: {key}')
        if event['branch'] not in contract['branch_required']:
            raise ValueError(f'Unknown completed branch: {key}')
        observed[key] = event
    rows = []
    for record in contract['observations']:
        for branch in contract['branch_required']:
            expected = record.get('branches', {}).get(branch, {}).get('status', record['status'])
            event = observed.get((record['meta']['id'], branch))
            if record['status'] != 'VALID':
                status = record['status']
            elif not run_subject:
                status = 'NOT_REQUESTED'
            elif event:
                status = 'COMPLETED'
            elif expected == 'VALID':
                status = 'FAILED'
            else:
                status = expected
            if event and (not run_subject or record['status'] != 'VALID' or expected != 'VALID'):
                raise ValueError(f'Output violates input branch contract: {record["meta"]["id"]}/{branch}')
            rows.append({**{key: record['meta'][key] for key in ('subject', 'session', 'id')},
                         'branch': branch, 'input_status': expected, 'status': status,
                         'reason': 'expected_output_not_emitted' if status == 'FAILED' else
                                   ','.join(record.get('branches', {}).get(branch, {}).get('missing', []))})
    counts = {}
    for branch in contract['branch_required']:
        subset = [row for row in rows if row['branch'] == branch]
        counts[branch] = {
            'n_supplied': len(subset),
            'n_expected': sum(row['status'] != 'EXCLUDED' for row in subset),
            'n_valid': sum(row['input_status'] == 'VALID' for row in subset),
            'n_contributing': sum(row['status'] == 'COMPLETED' for row in subset),
            'n_missing': sum(row['status'] in ('MISSING_INPUT', 'FAILED') for row in subset),
            'n_excluded': sum(row['status'] == 'EXCLUDED' for row in subset),
        }
    return {'schema_version': '1.0', 'observation_unit': 'subject/session',
            'session_selection': 'explicit_user_filters_only', 'branches': counts, 'observations': rows,
            'errors': sum(row['status'] == 'FAILED' for row in rows)}


def reconcile_run(args):
    report = reconcile(read_json(Path(args.contract)), read_json(Path(args.events)), args.run_subject == 'true')
    Path('observation_execution.json').write_text(json.dumps(report, indent=2) + '\n')
    with Path('observation_execution.tsv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['subject', 'session', 'id', 'branch', 'input_status', 'status', 'reason'], delimiter='\t')
        writer.writeheader()
        writer.writerows(report['observations'])
    return 1 if report['errors'] else 0


def parse_source(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            f"Invalid --source '{value}', expected NAME=PATH"
        )
    name, path = value.split("=", 1)
    return name, Path(path)


def publish_slim(args):
    sources = dict(parse_source(v) for v in args.source)
    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    rules = config.get("files", [])
    if not isinstance(rules, list):
        raise ValueError("subject_slim.yml: 'files' must be a list")
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    destinations = set()
    for index, rule in enumerate(rules, start=1):
        if not isinstance(rule, dict):
            raise ValueError(f"Rule {index} is not a mapping")

        source_name = rule.get("source")
        pattern = rule.get("glob")
        destination = rule.get("destination")

        if not source_name or not pattern or not destination:
            raise ValueError(
                f"Rule {index} requires source, glob and destination"
            )

        if source_name not in sources:
            raise ValueError(
                f"Unknown Slim source '{source_name}' in rule {index}"
            )

        source_root = sources[source_name]
        if not source_root.exists():
            raise FileNotFoundError(
                f"Slim source does not exist: {source_root}"
            )

        matches = sorted(
            p for p in source_root.glob(pattern)
            if p.is_file()
        )

        # Fail loudly: a whitelist entry that silently matches nothing
        # is almost always a typo or an output-contract regression.
        if not matches:
            raise FileNotFoundError(
                f"Rule {index} matched no files: "
                f"{source_name}:{pattern}"
            )

        dest_root = output_root / destination
        dest_root.mkdir(parents=True, exist_ok=True)

        for src in matches:
            dest = dest_root / src.name

            rel_dest = dest.relative_to(output_root).as_posix()

            if rel_dest in destinations:
                raise RuntimeError(
                    f"Duplicate Slim destination: {rel_dest}"
                )

            destinations.add(rel_dest)
            shutil.copy2(src, dest)

            records.append(
                (
                    source_name,
                    pattern,
                    src.as_posix(),
                    rel_dest,
                )
            )
    with open(args.manifest, "w") as handle:
        handle.write(
            "source\tpattern\tsource_file\tdestination\n"
        )
        for record in records:
            handle.write("\t".join(record) + "\n")
    print(f"Published {len(records)} additional Slim subject files")
