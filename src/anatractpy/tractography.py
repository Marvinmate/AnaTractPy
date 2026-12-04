"""NeuroLines tractography operations."""
from __future__ import annotations
from .io import read_json, read_tsv_records as load_tsv_rows

import csv
from pathlib import Path
import numpy as np
import yaml
from nibabel.affines import apply_affine
from .contracts import read_runtime_lut
import json
import shutil
from collections import Counter
import nibabel as nib
from nibabel.streamlines import load as load_tractogram
from nibabel.orientations import aff2axcodes
from nibabel.streamlines import Tractogram, load, save
from nibabel.streamlines.trk import TrkFile
from .contracts import load_labels, select_semantic_labels


def base_id(subject: str, session: str) -> str:
    return f"{subject}_{session}" if session else subject


def load_classification(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        classification = yaml.safe_load(handle)

    if not isinstance(classification, dict):
        raise RuntimeError(
            f"Classification configuration must contain a YAML object: {path}"
        )

    return classification


def selector_matches_label(
    label_id: int,
    label_name: str,
    selector: dict,
) -> bool:
    selector_type = str(selector.get("selector_type", "")).strip().lower()
    selector_values = selector.get("selector_values", [])

    if selector_values is None:
        selector_values = []

    if selector_type == "fallback":
        return False

    if selector_type == "prefix":
        normalized_name = label_name.casefold()

        return any(
            normalized_name == str(value).casefold()
            or normalized_name.startswith(f"{str(value).casefold()}_")
            for value in selector_values
        )

    if selector_type in {"name", "exact_name"}:
        normalized_name = label_name.casefold()

        return normalized_name in {
            str(value).casefold()
            for value in selector_values
        }

    if selector_type in {"id", "label_id"}:
        wanted = set()

        for value in selector_values:
            try:
                wanted.add(int(value))
            except (TypeError, ValueError):
                pass

        return label_id in wanted

    raise RuntimeError(
        f"Unsupported classification selector_type: {selector_type!r}"
    )


def build_classification_lookup(
    lut: dict[int, str],
    classification: dict,
) -> tuple[dict[int, str], list[str], str]:

    groups = [
        group
        for group in classification.get("groups", [])
        if group.get("enabled", True)
    ]

    if not groups:
        raise RuntimeError(
            "No enabled classification groups found in classification configuration."
        )

    fallback_group = str(
        classification.get("fallback_group", "")
    ).strip()

    if not fallback_group:
        fallback_candidates = [
            str(group.get("output_id", "")).strip()
            for group in groups
            if str(
                group.get("target_labels", {}).get(
                    "selector_type",
                    "",
                )
            ).lower() == "fallback"
        ]

        if len(fallback_candidates) != 1:
            raise RuntimeError(
                "Unable to determine a unique fallback classification group."
            )

        fallback_group = fallback_candidates[0]

    ordered_groups = sorted(
        groups,
        key=lambda group: (
            int(group.get("priority", 999999)),
            int(group.get("order", 999999)),
            str(group.get("output_id", "")),
        ),
    )

    output_ids: list[str] = []

    for group in sorted(
        groups,
        key=lambda group: (
            int(group.get("order", 999999)),
            int(group.get("priority", 999999)),
            str(group.get("output_id", "")),
        ),
    ):
        output_id = str(group.get("output_id", "")).strip()

        if output_id and output_id not in output_ids:
            output_ids.append(output_id)

    if fallback_group not in output_ids:
        output_ids.append(fallback_group)

    lookup: dict[int, str] = {}

    for label_id, label_name in lut.items():
        assigned = fallback_group

        for group in ordered_groups:
            output_id = str(group.get("output_id", "")).strip()

            if not output_id:
                continue

            selector = group.get("target_labels", {}) or {}

            if str(
                selector.get("selector_type", "")
            ).strip().lower() == "fallback":
                continue

            if selector_matches_label(
                label_id,
                label_name,
                selector,
            ):
                assigned = output_id
                break

        lookup[label_id] = assigned

    return lookup, output_ids, fallback_group


def resolve_source_labels(
    labels_path: Path,
    lut: dict[int, str],
) -> set[int]:

    rows = load_tsv_rows(labels_path)
    selected: set[int] = set()

    for row in rows:
        enabled = str(
            row.get("enabled", "true")
        ).strip().lower()

        if enabled not in {"1", "true", "yes", "y"}:
            continue

        selector_type = str(
            row.get("selector_type", "")
        ).strip().lower()

        selector_value = str(
            row.get("selector_value", "")
        ).strip()

        label_id_raw = str(
            row.get("label_id", "")
        ).strip()

        if selector_type in {"id", "label_id"}:
            candidate = label_id_raw or selector_value

            try:
                selected.add(int(candidate))
            except ValueError as exc:
                raise RuntimeError(
                    f"Invalid source label ID: {candidate!r}"
                ) from exc

        elif selector_type == "prefix":
            normalized_selector = selector_value.casefold()

            for label_id, label_name in lut.items():
                normalized_name = label_name.casefold()

                if (
                    normalized_name == normalized_selector
                    or normalized_name.startswith(
                        f"{normalized_selector}_"
                    )
                ):
                    selected.add(label_id)

        elif selector_type in {"name", "exact_name"}:
            normalized_selector = selector_value.casefold()

            for label_id, label_name in lut.items():
                if label_name.casefold() == normalized_selector:
                    selected.add(label_id)

        else:
            raise RuntimeError(
                "Unsupported source label selector_type: "
                f"{selector_type!r}"
            )

    if not selected:
        raise RuntimeError(
            f"No source labels resolved from {labels_path}"
        )

    return selected


def point_to_label(
    point_mm: np.ndarray,
    atlas_data: np.ndarray,
    inv_affine: np.ndarray,
) -> int:

    ijk = np.round(
        apply_affine(inv_affine, point_mm)
    ).astype(int)

    i, j, k = map(int, ijk)

    if i < 0 or j < 0 or k < 0:
        return 0

    if (
        i >= atlas_data.shape[0]
        or j >= atlas_data.shape[1]
        or k >= atlas_data.shape[2]
    ):
        return 0

    return int(atlas_data[i, j, k])


def bundle_filename(
    base: str,
    bundle_name: str,
) -> str:

    return (
        f"{base}_tract-thalamus_"
        f"{bundle_name}_v3.tck"
    )


def prepare(args):
    lut = read_runtime_lut(args.lut_txt)
    config = load_classification(args.classification_config)
    lookup, names, fallback = build_classification_lookup(lut, config)
    source = resolve_source_labels(args.source_labels, lut)
    image = nib.load(str(args.atlas_dwi))
    atlas = np.asarray(image.dataobj).astype(np.int32)
    grouped = np.zeros(atlas.shape, dtype=np.uint16)
    for label in np.unique(atlas):
        label = int(label)
        if label in source:
            grouped[atlas == label] = 1
        elif label:
            grouped[atlas == label] = names.index(lookup.get(label, fallback)) + 2
    nib.save(nib.Nifti1Image(grouped, image.affine, image.header), args.grouped_atlas)
    args.policy.write_text(json.dumps({
        "names": names, "fallback": fallback,
        "source": sorted(source), "lookup": lookup, "lut": lut,
        "classification_id": config.get("id"),
        "classification_version": config.get("classification_version"),
    }, indent=2) + "\n")


def assignment_rows(path):
    with path.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            yield tuple(int(value) for value in line.split())


def correct(args):
    policy = read_json(args.policy)
    names = policy["names"]
    fallback = policy["fallback"]
    source = set(policy["source"])
    lookup = {int(k): v for k, v in policy["lookup"].items()}
    lut = {int(k): v for k, v in policy["lut"].items()}
    image = nib.load(str(args.atlas_dwi))
    atlas = np.asarray(image.dataobj).astype(np.int32)
    inv_affine = np.linalg.inv(image.affine)
    streamlines = load_tractogram(str(args.source_tck), lazy_load=True).tractogram.streamlines
    raw_assignments = assignment_rows(args.raw_assignments)
    counts = Counter()
    labels = Counter()
    corrections = Counter()
    with args.corrected_assignments.open("w") as output:
        for index, streamline in enumerate(streamlines):
            pair = next(raw_assignments, None)
            if pair is None:
                raise ValueError(f"MRtrix assignments ended before streamline {index}")
            counts["input"] += 1
            if len(streamline) < 2:
                group = fallback
                target = None
            else:
                first = point_to_label(streamline[0], atlas, inv_affine)
                last = point_to_label(streamline[-1], atlas, inv_affine)
                target = next((label for label in (first, last)
                               if label and label not in source), None)
                group = lookup.get(target, fallback) if target is not None else None
            if target is not None:
                labels[target] += 1
            if group is None:
                counts["source_only"] += 1
                corrected = (0, 0)
            else:
                counts[group] += 1
                corrected = (1, names.index(group) + 2)
            if pair != corrected and pair != corrected[::-1]:
                corrections["changed"] += 1
            output.write(f"{corrected[0]} {corrected[1]}\n")
    if next(raw_assignments, None) is not None:
        raise ValueError("MRtrix assignments contain more rows than streamlines")
    args.statistics.write_text(json.dumps({
        "counts": dict(counts), "labels": dict(labels),
        "mrtrix_assignments_corrected": corrections["changed"],
        "names": names, "lut": lut,
    }, indent=2) + "\n")


def finalize(args):
    policy = read_json(args.policy)
    stats = read_json(args.statistics)
    names = policy["names"]
    counts = stats["counts"]
    base = base_id(args.subject, args.session)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundles = args.output_dir / "bundles"
    bundles.mkdir(exist_ok=True)
    files = {}
    records = []
    for node, name in enumerate(names, 2):
        count = int(counts.get(name, 0))
        source = args.edges_dir / f"edge1-{node}.tck"
        if count:
            if not source.exists():
                raise ValueError(f"Missing MRtrix bundle for {name}: {source}")
            target = bundles / bundle_filename(base, name)
            # Nextflow stages the upstream edges directory as a symlink.  A
            # move would drain the producer's cached output and break -resume.
            shutil.copy2(source, target)
            value = str(target.resolve())
        else:
            value = None
        files[name] = value
        records.append({
            "bundle_name": name, "bundle_id": name, "space": "DWI",
            "tracking_source": "classified_source_connected",
            "bundle_empty": count == 0, "streamline_count": count,
            "saved": value is not None, "bundle_file": value,
        })
    labels = {int(k): v for k, v in stats["labels"].items()}
    lut = {int(k): v for k, v in stats["lut"].items()}
    lookup = {int(k): v for k, v in policy["lookup"].items()}
    report = {
        "meta": {"id": base, "subject": args.subject, "session": args.session},
        "configuration": {
            "classification_config": str(args.classification_config.resolve()),
            "source_labels": str(args.source_labels.resolve()),
            "classification_id": policy["classification_id"],
            "classification_version": policy["classification_version"],
            "fallback_group": policy["fallback"],
        },
        "inputs": {
            "source_tck": str(args.source_tck.resolve()),
            "atlas_dwi": str(args.atlas_dwi.resolve()),
            "lut_txt": str(args.lut_txt.resolve()),
        },
        "counts": {name: int(counts.get(name, 0)) for name in names},
        "source_only_count": int(counts.get("source_only", 0)),
        "bundle_files": files, "bundle_records": records,
        "top_target_labels": [{
            "label_id": label, "label_name": lut.get(label, f"label_{label}"),
            "streamline_count": count,
            "classification": lookup.get(label, policy["fallback"]),
        } for label, count in sorted(labels.items(), key=lambda item: -item[1])[:20]],
        "mrtrix_assignments_corrected": stats["mrtrix_assignments_corrected"],
    }
    (args.output_dir / "bundle_inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output_dir / "bundle_inventory.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "id", "subject", "session", "bundle", "streamline_count",
            "saved", "bundle_file"], delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow({
                "id": base, "subject": args.subject, "session": args.session,
                "bundle": record["bundle_name"],
                "streamline_count": record["streamline_count"],
                "saved": str(record["saved"]).lower(),
                "bundle_file": record["bundle_file"] or "",
            })


def classify(args):
    {"prepare": prepare, "correct": correct, "finalize": finalize}[args.stage](args)


def endpoint_label(point, values, inverse):
    index = np.rint(apply_affine(inverse, point)).astype(int)
    if np.any(index < 0) or np.any(index >= values.shape):
        return 0, False
    return values[tuple(index)], True


def select_streamlines(candidate, source, atlas, inverse):
    selected = []
    candidate_count = 0
    for streamline in load(str(candidate), lazy_load=True).tractogram.streamlines:
        candidate_count += 1
        if len(streamline) < 2:
            continue
        first_source, first_valid = endpoint_label(streamline[0], source, inverse)
        last_source, last_valid = endpoint_label(streamline[-1], source, inverse)
        if not (first_valid and last_valid) or bool(first_source) == bool(last_source):
            continue
        distal = streamline[-1] if first_source else streamline[0]
        distal_label, _ = endpoint_label(distal, atlas, inverse)
        if distal_label:
            selected.append(np.asarray(streamline, dtype=np.float32))
    return selected, candidate_count


def extract(args):
    image = nib.load(str(args.source_mask))
    atlas_image = nib.load(str(args.atlas))
    if image.shape != atlas_image.shape or not np.allclose(image.affine, atlas_image.affine, atol=1e-5, rtol=0):
        raise ValueError('atlas and source mask have different geometry')
    source = np.asarray(image.dataobj)
    if source.ndim != 3 or not np.all(np.isin(source, (0, 1))):
        raise ValueError('source mask must be finite, binary and 3D')
    atlas = np.asarray(atlas_image.dataobj)
    selected, candidate_count = select_streamlines(
        args.candidate_tck, source, atlas, np.linalg.inv(image.affine))
    if candidate_count > args.input_count:
        raise ValueError('candidate count exceeds whole-brain count')
    base = args.subject + (f'_{args.session}' if args.session else '')
    stem = f'{base}_tract-{args.region}_to_brain'
    raw_tck = Path(f'{stem}_1.tck')
    raw_trk = Path(f'{stem}.trk')
    tractogram = Tractogram(selected, affine_to_rasmm=np.eye(4))
    save(tractogram, str(raw_tck))
    if args.original_tractogram.suffix.lower() == '.trk':
        original_header = load(str(args.original_tractogram), lazy_load=True).header.copy()
    else:
        original_header = TrkFile.create_empty_header()
        original_header['dimensions'] = np.asarray(image.shape, dtype=np.int16)
        original_header['voxel_sizes'] = np.asarray(image.header.get_zooms()[:3], dtype=np.float32)
        original_header['voxel_to_rasmm'] = np.asarray(image.affine, dtype=np.float32)
        original_header['voxel_order'] = ''.join(aff2axcodes(image.affine)).encode('ascii')
    save(tractogram, str(raw_trk), header=original_header)
    inventory = {
        'input_streamlines': args.input_count,
        'candidate_streamlines': candidate_count,
        'selected_streamlines': len(selected),
        'rejected_streamlines': args.input_count - len(selected),
        'selection_mode': 'either_endpoint',
        'endpoint_tolerance_mm': 0.0,
        'minimum_length': None,
        'maximum_length': None,
        'minimum_source_points': 1,
        'require_other_endpoint_in_nonzero_atlas': True,
        'implementation_mode': 'mrtrix_roi_plus_exact_endpoint_adapter',
        'status': 'ok',
        'outputs': {'tck': raw_tck.name, 'trk': raw_trk.name},
    }
    Path('region_region-streamline-inventory.json').write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + '\n')
    with Path('region_region-streamline-inventory.tsv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory), delimiter='\t')
        writer.writeheader()
        writer.writerow(inventory)
    report = {
        'meta': {'id': base, 'subject': args.subject, 'session': args.session,
                 'analysis_region': args.region},
        'inputs': {'whole_brain_tractogram': args.original_tractogram.name,
                   'atlas_dwi': args.atlas.name, 'lut_txt': args.lut.name,
                   'canonical_labels': args.canonical_labels.name},
        'outputs': {
            'raw_source_tck': raw_tck.name, 'raw_source_trk': raw_trk.name,
            'mask_region_all': f'{base}_space-DWI_mask-{args.region}_all.nii.gz',
            'mask_region_left': f'{base}_space-DWI_mask-{args.region}_left.nii.gz',
            'mask_region_right': f'{base}_space-DWI_mask-{args.region}_right.nii.gz',
        },
        'counts': {'input_streamlines': args.input_count,
                   'selected_streamlines': len(selected)},
        'selection': {'analysis_region': args.region, 'selection_mode': 'either_endpoint',
                      'minimum_source_points': 1,
                      'other_endpoint_in_nonzero_atlas': True},
        'implementation': 'mrtrix_roi_plus_exact_endpoint_adapter',
    }
    Path('source_extraction.json').write_text(json.dumps(report, indent=2) + '\n')
    fields = ('id', 'subject', 'session', 'analysis_region',
              'whole_brain_tractogram', 'input_streamlines', 'selected_streamlines',
              'raw_source_tck', 'raw_source_trk')
    row = {**report['meta'], **report['inputs'], **report['counts'], **report['outputs']}
    with Path('source_extraction.tsv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerow({field: row[field] for field in fields})


def world_center_of_mass(image: nib.Nifti1Image) -> np.ndarray:
    data = np.asarray(image.dataobj) > 0
    coordinates = np.argwhere(data)

    if coordinates.size == 0:
        raise RuntimeError("A region mask is empty.")

    voxel_center = coordinates.mean(axis=0)
    homogeneous = np.append(voxel_center, 1.0)

    return image.affine @ homogeneous


def hemisphere_masks(args):
    reference = nib.load(args.reference)
    left_region = nib.load(args.left_region)
    right_region = nib.load(args.right_region)
    reference_shape = reference.shape[:3]
    for name, image in (
        ("left region", left_region),
        ("right region", right_region),
    ):
        if image.shape[:3] != reference_shape:
            raise RuntimeError(
                f"{name} dimensions differ from the reference B0."
            )

        if not np.allclose(
            image.affine,
            reference.affine,
            rtol=0.0,
            atol=1e-4,
        ):
            raise RuntimeError(
                f"{name} affine differs from the reference B0."
            )
    left_center = world_center_of_mass(left_region)
    right_center = world_center_of_mass(right_region)
    left_x = float(left_center[0])
    right_x = float(right_center[0])
    if np.isclose(left_x, right_x):
        raise RuntimeError(
            "Left and right region centres have indistinguishable X coordinates."
        )
    midline_x = (left_x + right_x) / 2.0
    indices = np.indices(reference_shape, dtype=np.float64)
    homogeneous_voxels = np.stack(
        (
            indices[0].ravel(),
            indices[1].ravel(),
            indices[2].ravel(),
            np.ones(indices[0].size, dtype=np.float64),
        ),
        axis=0,
    )
    world_coordinates = reference.affine @ homogeneous_voxels
    world_x = world_coordinates[0].reshape(reference_shape)
    if left_x < right_x:
        left_mask = world_x <= (midline_x - args.tolerance)
        right_mask = world_x >= (midline_x + args.tolerance)
        orientation = "left_x_lower_than_right_x"
    else:
        left_mask = world_x >= (midline_x + args.tolerance)
        right_mask = world_x <= (midline_x - args.tolerance)
        orientation = "left_x_higher_than_right_x"
    if not np.any(left_mask) or not np.any(right_mask):
        raise RuntimeError("At least one half-space mask is empty.")
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    left_output = Path(args.left_output)
    right_output = Path(args.right_output)
    report_output = Path(args.report_output)
    left_output.parent.mkdir(parents=True, exist_ok=True)
    right_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(
        nib.Nifti1Image(
            left_mask.astype(np.uint8),
            reference.affine,
            header,
        ),
        left_output,
    )
    nib.save(
        nib.Nifti1Image(
            right_mask.astype(np.uint8),
            reference.affine,
            header,
        ),
        right_output,
    )
    with report_output.open("w", encoding="utf-8") as report:
        report.write(
            "left_region_x_mm\t"
            "right_region_x_mm\t"
            "used_midline_x_mm\t"
            "tolerance_mm\t"
            "orientation\t"
            "left_halfspace_voxels\t"
            "right_halfspace_voxels\n"
        )

        report.write(
            f"{left_x:.6f}\t"
            f"{right_x:.6f}\t"
            f"{midline_x:.6f}\t"
            f"{args.tolerance:.6f}\t"
            f"{orientation}\t"
            f"{int(left_mask.sum())}\t"
            f"{int(right_mask.sum())}\n"
        )
    print(f"Left region X        : {left_x:.6f} mm")
    print(f"Right region X       : {right_x:.6f} mm")
    print(f"Subject midline X      : {midline_x:.6f} mm")
    print(f"Neutral tolerance      : ±{args.tolerance:.6f} mm")
    print(f"Left half-space voxels : {int(left_mask.sum())}")
    print(f"Right half-space voxels: {int(right_mask.sum())}")


FIELDS = (
    "selector_type", "selector_value", "requested_name", "requested_hemisphere",
    "matched_label_id", "matched_label_name", "matched_hemisphere",
    "voxel_count", "status", "message",
)


SELECTOR_FIELDS = (
    "selector_type", "selector_value", "label_id", "name", "hemisphere",
    "group", "enabled",
)


def write_canonical_selectors(labels_path: Path, parent_region: str,
                              selectors_path: Path) -> None:
    rows, _ = load_labels(labels_path)
    selected = select_semantic_labels(rows, parent_region=parent_region,
                                      enabled_only=True)
    if not selected:
        raise ValueError(f"No enabled labels found for parent_region={parent_region!r}")
    with selectors_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SELECTOR_FIELDS,
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in selected:
            writer.writerow({"selector_type": "label_id",
                             "selector_value": row["label_id"],
                             "label_id": row["label_id"], "name": row["name"],
                             "hemisphere": row["hemisphere"],
                             "group": f"{parent_region}_source", "enabled": "true"})


def atlas_labels(path: Path) -> dict[int, tuple[str, str]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError("atlas label table is empty")
    labels = {}
    if "\t" in lines[0] and any(key in lines[0].split("\t")
                                 for key in ("label_id", "id", "name")):
        entries = ((row.get("label_id") or row.get("id") or "",
                    row.get("name") or "", row.get("hemisphere") or "")
                   for row in csv.DictReader(lines, delimiter="\t"))
    else:
        entries = ((parts[0], parts[1], "") for line in lines
                   if len(parts := line.split()) >= 2)
    for raw_id, raw_name, raw_side in entries:
        if not str(raw_id).strip() or not str(raw_name).strip():
            raise ValueError("atlas label table needs id and name")
        name = str(raw_name).strip()
        side = str(raw_side).strip()
        if side not in {"left", "right", "midline", "none"}:
            side = "left" if name.lower().endswith("_l") else (
                "right" if name.lower().endswith("_r") else "none")
        label_id = int(raw_id)
        if label_id in labels:
            raise ValueError(f"duplicate atlas label ID: {label_id}")
        labels[label_id] = (name, side)
    if not labels:
        raise ValueError("atlas label table has no readable rows")
    return labels


def build(atlas_path: Path, selectors_path: Path, labels_path: Path,
          output_dir: Path) -> None:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    image = nib.load(str(atlas_path))
    data = np.asarray(image.dataobj)
    if data.ndim != 3 or not np.all(np.isfinite(data)) or not np.allclose(data, np.rint(data), atol=1e-5, rtol=0):
        raise ValueError("atlas must be a finite 3D integer-valued image")
    values, counts = np.unique(np.rint(data).astype(np.int64), return_counts=True)
    voxel_counts = dict(zip(values.tolist(), counts.tolist()))
    labels = atlas_labels(labels_path)
    with selectors_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or tuple(reader.fieldnames[:len(SELECTOR_FIELDS)]) != SELECTOR_FIELDS:
            raise ValueError("selectors TSV has an incompatible header")
        selectors = list(reader)
    selected = {"all": set(), "left": set(), "right": set()}
    used, records = set(), []
    for row in selectors:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("selectors TSV has a malformed row")
        if row["enabled"] == "false":
            continue
        if row["enabled"] != "true" or row["selector_type"] not in {"id", "label_id"}:
            raise ValueError("only generated canonical label_id selectors are supported")
        side = row["hemisphere"].strip()
        if side not in {"left", "right", "bilateral", "midline", "none"}:
            raise ValueError("invalid selector hemisphere")
        label_id = int(row["selector_value"].strip())
        if label_id == 0:
            raise ValueError("canonical anatomical selectors cannot use background label 0")
        base = {"selector_type": row["selector_type"], "selector_value": row["selector_value"],
                "requested_name": row["name"].strip(), "requested_hemisphere": side}
        if label_id not in labels:
            records.append({**base, "matched_label_id": "", "matched_label_name": "",
                            "matched_hemisphere": "", "voxel_count": 0,
                            "status": "missing", "message": "no label matched"})
            continue
        name, atlas_side = labels[label_id]
        if side in {"left", "right"} and side != atlas_side:
            records.append({**base, "matched_label_id": str(label_id),
                            "matched_label_name": name, "matched_hemisphere": atlas_side,
                            "voxel_count": 0, "status": "hemisphere_mismatch",
                            "message": "matched label is on another side"})
            continue
        if label_id in used:
            raise ValueError(f"duplicate matched label: {label_id}")
        used.add(label_id)
        selected["all"].add(label_id)
        if side == atlas_side and side in {"left", "right"}:
            selected[side].add(label_id)
        elif side == "bilateral" and atlas_side in {"left", "right"}:
            selected[atlas_side].add(label_id)
        records.append({**base, "matched_label_id": str(label_id),
                        "matched_label_name": name, "matched_hemisphere": atlas_side,
                        "voxel_count": int(voxel_counts.get(label_id, 0)),
                        "status": "matched", "message": ""})
    if any(row["status"] == "missing" for row in records):
        raise ValueError("one or more enabled selectors did not match")
    if not any(voxel_counts.get(value, 0) for value in selected["all"]):
        raise ValueError("global mask is empty")
    output_dir.mkdir(parents=True)
    with (output_dir / "region_inventory.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(records)
    payload = {
        "atlas": str(atlas_path.resolve()), "selectors": str(selectors_path.resolve()),
        "shape": list(image.shape), "affine": image.affine.tolist(),
        "axcodes": list(nib.aff2axcodes(image.affine)),
        "selected_label_ids": {key: sorted(value) for key, value in selected.items()},
        "records": records,
    }
    (output_dir / "region_inventory.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "mask_ids.json").write_text(
        json.dumps({key: [label for label in sorted(value) if voxel_counts.get(label, 0)]
                    for key, value in selected.items()}, sort_keys=True) + "\n",
        encoding="utf-8")
    (output_dir / "mask_datatype.txt").write_text(
        image.header.get_data_dtype().name + "\n", encoding="utf-8")


def mask_inventory(args):
    if args.canonical_labels is not None:
        if not args.parent_region:
            args._parser.error("--parent-region is required with --canonical-labels")
        write_canonical_selectors(args.canonical_labels, args.parent_region,
                                  args.selectors)
    build(args.atlas, args.selectors, args.atlas_labels, args.output_dir)
