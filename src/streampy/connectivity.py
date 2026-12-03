"""NeuroLines connectivity operations."""
from __future__ import annotations
from .io import read_json

import csv
import json
from pathlib import Path
import numpy as np
from .io import read_numeric_matrix, save_labeled_heatmap
from .contracts import labels_by_id, load_labels, read_runtime_lut, select_semantic_labels




TOP_K_DEFAULT = 30


MAIN_RADIATIONS = ["ATR", "STR", "PTR", "ITR"]


def label_side(name: str) -> str | None:
    if name.endswith("_L"):
        return "L"
    if name.endswith("_R"):
        return "R"

    parts = name.split("_")
    if len(parts) >= 2 and parts[1] in {"L", "R"}:
        return parts[1]

    return None


def load_matrix(
    path: Path,
    expected_label_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = read_numeric_matrix(path)

    if raw.ndim != 2:
        raise ValueError(
            f"Connectivity matrix must be 2D: {path}; "
            f"shape={raw.shape}"
        )

    if raw.shape[0] != raw.shape[1]:
        raise ValueError(
            f"Connectivity matrix must be square: {path}; "
            f"shape={raw.shape}"
        )

    expected_shape = (
        expected_label_count,
        expected_label_count,
    )

    background_shape = (
        expected_label_count + 1,
        expected_label_count + 1,
    )

    if raw.shape == expected_shape:
        anatomical = raw

    elif raw.shape == background_shape:
        # Some connectome backends explicitly preserve label 0
        # as the first matrix node. The canonical anatomical
        # contract deliberately excludes this background node.
        anatomical = raw[1:, 1:]

    else:
        raise ValueError(
            "Connectivity matrix dimension does not match the "
            "canonical atlas contract: "
            f"path={path}, "
            f"matrix_shape={raw.shape}, "
            f"expected={expected_shape}, "
            f"expected_with_background={background_shape}"
        )

    symmetrized = anatomical + anatomical.T

    return raw, anatomical, symmetrized


def get_source_info(
    labels_map: dict[int, str],
    source_label_ids: list[int],
) -> tuple[list[str], list[int], list[int]]:

    source_names = [
        labels_map.get(
            label_id,
            f"label_{label_id}",
        )
        for label_id in source_label_ids
    ]

    left_rows = [
        index
        for index, name in enumerate(source_names)
        if label_side(name) == "L"
    ]

    right_rows = [
        index
        for index, name in enumerate(source_names)
        if label_side(name) == "R"
    ]

    return source_names, left_rows, right_rows


def extract_source_block(
    matrix: np.ndarray,
    source_label_ids: list[int],
    atlas_label_ids: list[int],
) -> np.ndarray:

    atlas_index_by_id = {
        label_id: index
        for index, label_id in enumerate(atlas_label_ids)
    }

    missing = [
        label_id
        for label_id in source_label_ids
        if label_id not in atlas_index_by_id
    ]

    if missing:
        raise ValueError(
            "Source atlas labels are absent from canonical atlas ordering: "
            + ", ".join(map(str, missing))
        )

    matrix_indices = np.asarray(
        [atlas_index_by_id[label_id] for label_id in source_label_ids],
        dtype=int,
    )

    if matrix.shape[0] != len(atlas_label_ids):
        raise ValueError(
            "Connectivity matrix dimension does not match canonical atlas "
            f"ordering: matrix rows={matrix.shape[0]}, "
            f"canonical labels={len(atlas_label_ids)}"
        )

    return matrix[matrix_indices, :]


def select_top_k_cortical_targets(
    submatrix: np.ndarray,
    atlas_label_ids: list[int],
    cortical_label_ids: set[int],
    top_k: int,
) -> np.ndarray:

    strengths = submatrix.sum(axis=0)

    cortical_indices = np.asarray(
        [
            index
            for index, label_id in enumerate(atlas_label_ids)
            if label_id in cortical_label_ids
        ],
        dtype=int,
    )

    if cortical_indices.size == 0:
        return np.array([], dtype=int)

    cortical_strengths = strengths[cortical_indices]
    order = np.argsort(cortical_strengths)[::-1]
    ordered_global_indices = cortical_indices[order]

    return ordered_global_indices[
        : min(top_k, len(ordered_global_indices))
    ]


def build_summary_rows(
    subject: str,
    session: str,
    matrix_name: str,
    side_name: str,
    full_matrix: np.ndarray,
    labels_map: dict[int, str],
    row_indices_local: list[int],
    source_names: list[str],
    source_label_ids: list[int],
    atlas_label_ids: list[int],
    cortical_label_ids: set[int],
    top_k: int,
) -> tuple[list[dict[str, object]], list[str], np.ndarray]:
    source_block = extract_source_block(
        full_matrix,
        source_label_ids,
        atlas_label_ids,
    )
    submatrix = source_block[row_indices_local, :]

    atlas_names = [
        labels_map.get(label_id, f"label_{label_id}")
        for label_id in atlas_label_ids
    ]

    keep_indices = select_top_k_cortical_targets(
        submatrix,
        atlas_label_ids,
        cortical_label_ids,
        top_k,
    )

    if keep_indices.size == 0:
        return [], [], np.zeros((len(row_indices_local), 0), dtype=float)

    top_matrix = submatrix[:, keep_indices]
    rows: list[dict[str, object]] = []

    row_labels = [source_names[index] for index in row_indices_local]
    column_labels = [atlas_names[index] for index in keep_indices]

    for row_index, source_name in enumerate(row_labels):
        for column_index, cortex_name in enumerate(column_labels):
            rows.append(
                {
                    "subject": subject,
                    "session": session,
                    "matrix_name": matrix_name,
                    "side": side_name,
                    "source_region": source_name,
                    "target_region": cortex_name,
                    "streamlines": float(top_matrix[row_index, column_index]),
                    "log_streamlines": float(np.log1p(top_matrix[row_index, column_index])),
                }
            )

    return rows, column_labels, top_matrix


def save_table(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subject",
                "session",
                "matrix_name",
                "side",
                "source_region",
                "target_region",
                "streamlines",
                "log_streamlines",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_plot(
    matrix_name: str,
    side_name: str,
    row_labels: list[str],
    column_labels: list[str],
    plot_matrix: np.ndarray,
    output_png: Path,
    subject: str,
    top_k: int,
) -> None:
    save_labeled_heatmap(output_png, np.log1p(plot_matrix), row_labels, column_labels,
        f"{subject} | {matrix_name} | {side_name} source to top {top_k} targets (log1p)",
        "log(streamlines + 1)", figsize=(18, 6))


def read_manifest(manifest_path: Path, *, validate_entries=True) -> list[dict[str, str]]:
    raw_manifest = read_json(manifest_path)
    if not isinstance(raw_manifest, list):
        raise ValueError(f"Matrix manifest must be a JSON list: {manifest_path}")

    manifest: list[dict[str, str]] = []
    for entry in raw_manifest:
        if validate_entries and not isinstance(entry, dict):
            raise ValueError(f"Invalid matrix manifest entry: {entry!r}")
        connectome_name = str(entry["connectome_name"])
        matrix_file_name = entry.get("matrix_file_name")
        manifest.append(
            {
                "connectome_name": connectome_name,
                "matrix_file_name": matrix_file_name,
                "state": entry.get('state', 'VALID'),
            }
        )

    return manifest


def subject_summary(args):
    subject = args.subject
    session = args.session
    output_dir = Path(args.output_dir).resolve()
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    labels_map = read_runtime_lut(Path(args.lut_txt).resolve())
    canonical_rows, _ = load_labels(
        Path(args.labels_tsv).resolve()
    )
    canonical_by_id = labels_by_id(canonical_rows)
    runtime_ids = set(labels_map)
    runtime_anatomical_ids = runtime_ids - {0}
    canonical_ids = set(canonical_by_id)
    missing_in_runtime = sorted(
        canonical_ids - runtime_anatomical_ids
    )
    unknown_in_runtime = sorted(
        runtime_anatomical_ids - canonical_ids
    )
    if missing_in_runtime:
        raise ValueError(
            "Canonical labels absent from runtime LUT: "
            + ", ".join(map(str, missing_in_runtime))
        )
    if unknown_in_runtime:
        raise ValueError(
            "Runtime LUT contains labels absent from canonical contract: "
            + ", ".join(map(str, unknown_in_runtime))
        )
    atlas_label_ids = [
        int(row["label_id"])
        for row in canonical_rows
        if bool(row.get("enabled", False))
    ]
    cortical_label_ids = {
        int(row["label_id"])
        for row in select_semantic_labels(
            canonical_rows,
            structure_class="cortex",
        )
    }
    source_rows = select_semantic_labels(
        canonical_rows,
        parent_region=args.analysis_region,
    )
    source_label_ids = sorted(
        int(row["label_id"])
        for row in source_rows
    )
    if not source_label_ids:
        raise ValueError(
            f"No enabled atlas labels found for analysis region "
            f"'{args.analysis_region}'"
        )
    manifest_path = Path(args.matrix_manifest).resolve()
    manifest_dir = manifest_path.parent
    manifest = read_manifest(manifest_path)
    matrix_map: dict[str, np.ndarray] = {}
    matrix_sources: dict[str, str] = {}
    matrix_shapes: dict[str, list[int]] = {}
    for entry in manifest:
        connectome_name = entry["connectome_name"]
        if entry['state'] == 'VALID_EMPTY':
            if entry['matrix_file_name'] is not None:
                raise ValueError('Empty bundle cannot supply a numerical matrix')
            continue
        if entry['state'] != 'VALID' or not entry['matrix_file_name']:
            raise ValueError(f"Invalid matrix state for {connectome_name}: {entry['state']}")
        matrix_path = manifest_dir / entry["matrix_file_name"]
        _, _, symmetrized = load_matrix(
            matrix_path,
            expected_label_count=len(atlas_label_ids),
        )
        matrix_map[connectome_name] = symmetrized
        matrix_sources[connectome_name] = str(matrix_path)
        matrix_shapes[connectome_name] = [int(dim) for dim in symmetrized.shape]
    empty_names = {entry['connectome_name'] for entry in manifest if entry['state'] == 'VALID_EMPTY'}
    missing = [name for name in ["THALtoBRAIN", *MAIN_RADIATIONS, "OTHER"] if name not in matrix_map and name not in empty_names]
    if missing:
        raise ValueError(f"Missing required matrices for summary generation: {', '.join(missing)}")
    if all(name in matrix_map for name in MAIN_RADIATIONS):
        matrix_map["MAIN_RADIATIONS"] = sum(matrix_map[name] for name in MAIN_RADIATIONS)
        matrix_sources["MAIN_RADIATIONS"] = "derived:ATR+STR+PTR+ITR"
        matrix_shapes["MAIN_RADIATIONS"] = [int(dim) for dim in matrix_map["MAIN_RADIATIONS"].shape]
    source_names, left_rows, right_rows = get_source_info(labels_map, source_label_ids)
    summary_rows: list[dict[str, object]] = []
    outputs: list[dict[str, object]] = []
    for matrix_name in ["THALtoBRAIN", "MAIN_RADIATIONS", "OTHER"]:
        if matrix_name not in matrix_map:
            outputs.append({'matrix_name': matrix_name, 'status': 'NOT_EVALUABLE',
                            'reason': 'valid_empty_bundle; no zero matrix imputed'})
            continue
        for side_name, row_indices in [("LEFT", left_rows), ("RIGHT", right_rows)]:
            rows, column_labels, top_matrix = build_summary_rows(
                subject=subject,
                session=session,
                matrix_name=matrix_name,
                side_name=side_name,
                full_matrix=matrix_map[matrix_name],
                labels_map=labels_map,
                row_indices_local=row_indices,
                source_names=source_names,
                source_label_ids=source_label_ids,
                atlas_label_ids=atlas_label_ids,
                cortical_label_ids=cortical_label_ids,
                top_k=args.top_k,
            )

            table_path = tables_dir / f"{matrix_name}_{side_name}_SOURCE_to_TOP{args.top_k}.tsv"
            save_table(rows, table_path)

            figure_path = figures_dir / f"{matrix_name}_{side_name}_SOURCE_to_TOP{args.top_k}.png"
            if rows:
                row_labels = [source_names[index] for index in row_indices]
                save_plot(
                    matrix_name=matrix_name,
                    side_name=side_name,
                    row_labels=row_labels,
                    column_labels=column_labels,
                    plot_matrix=top_matrix,
                    output_png=figure_path,
                    subject=subject,
                    top_k=args.top_k,
                )

            summary_rows.append(
                {
                    "subject": subject,
                    "session": session,
                    "matrix_name": matrix_name,
                    "side": side_name,
                    "n_rows": len(row_indices),
                    "n_cols": len(column_labels),
                    "n_values": len(rows),
                    "total_streamlines": float(sum(row["streamlines"] for row in rows)),
                    "table_tsv": str(table_path),
                    "figure_png": str(figure_path) if rows else "",
                }
            )

            outputs.append(
                {
                    "matrix_name": matrix_name,
                    "side": side_name,
                    "table_tsv": str(table_path),
                    "figure_png": str(figure_path) if rows else None,
                }
            )
    report = {
        "status": 'partial' if empty_names else 'ok',
        "bundle_states": {entry['connectome_name']: entry['state'] for entry in manifest},
        "empty_bundle_policy": 'explicit_state_without_zero_imputation',
        "meta": {
            "subject": subject,
            "session": session,
            "top_k": args.top_k,
        },
        "inputs": {
            "lut_txt": str(Path(args.lut_txt).resolve()),
            "labels_tsv": str(Path(args.labels_tsv).resolve()),
            "source_atlas_labels": source_label_ids,
            "matrix_manifest": str(manifest_path),
        },
        "matrices": {
            name: {
                "source": matrix_sources[name],
                "shape": matrix_shapes[name],
            }
            for name in sorted(matrix_map)
        },
        "outputs": outputs,
    }
    report_json = output_dir / "connectivity_summary.json"
    report_tsv = output_dir / "connectivity_summary.tsv"
    report_json.write_text(json.dumps(report, indent=2) + "\n")
    with report_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subject",
                "session",
                "matrix_name",
                "side",
                "n_rows",
                "n_cols",
                "n_values",
                "total_streamlines",
                "table_tsv",
                "figure_png",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)
    return 0


REQUIRED_CONNECTOMES = ["THALtoBRAIN", "ATR", "STR", "PTR", "ITR", "OTHER"]


def load_validation_matrix(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a connectome matrix.

    NeuroLines matrices are already generated without the LUT background
    node. Therefore a LUT containing labels 0..N corresponds to an
    N x N connectome matrix representing labels 1..N.

    No row or column must be removed here.
    """
    matrix = read_numeric_matrix(path)

    if not np.isfinite(matrix).all():
        raise ValueError(f'matrix contains {int((~np.isfinite(matrix)).sum())} non-finite value(s) (NaN or Inf)')

    symmetrized = matrix + matrix.T
    return matrix, symmetrized


def matrix_stats(name: str, matrix_path: Path, expected_dim: int) -> dict[str, object]:
    matrix, symmetrized = load_validation_matrix(matrix_path)

    symmetry_delta = (
        float(np.max(np.abs(matrix - matrix.T)))
        if matrix.shape[0] == matrix.shape[1]
        else float("inf")
    )
    sym_symmetry_delta = float(np.max(np.abs(symmetrized - symmetrized.T)))

    return {
        "connectome_name": name,
        "matrix_path": str(matrix_path),
        "matrix_shape": [int(dim) for dim in matrix.shape],
        "expected_dim": expected_dim,
        "dim_matches_labels": (
            matrix.shape[0] == expected_dim
            and matrix.shape[1] == expected_dim
        ),
        "square": matrix.shape[0] == matrix.shape[1],
        "symmetry_delta": symmetry_delta,
        "symmetrized_symmetry_delta": sym_symmetry_delta,
        "minimum_value": float(np.min(matrix)),
        "maximum_value": float(np.max(matrix)),
        "sum": float(np.sum(matrix)),
        "nonzero": int(np.count_nonzero(matrix)),
    }


def validate(args):
    subject = args.subject
    session = args.session
    lut_path = Path(args.lut_txt).resolve()
    manifest_path = Path(args.matrix_manifest).resolve()
    manifest_dir = manifest_path.parent
    labels_map = read_runtime_lut(lut_path, allow_missing=True)
    expected_dim = sum(1 for label_id in labels_map if label_id != 0)
    manifest = read_manifest(manifest_path, validate_entries=False)
    manifest_names = [entry["connectome_name"] for entry in manifest]
    errors: list[str] = []
    warnings: list[str] = []
    rows: list[dict[str, object]] = []
    seen_names: set[str] = set()
    for required_name in REQUIRED_CONNECTOMES:
        if required_name not in manifest_names:
            errors.append(f"Missing required connectome: {required_name}")
    for entry in manifest:
        name = entry["connectome_name"]
        if name in seen_names:
            errors.append(f"Duplicate connectome entry: {name}")
            continue
        seen_names.add(name)

        if entry['state'] == 'VALID_EMPTY':
            if entry['matrix_file_name'] is not None:
                errors.append(f'{name}: empty bundle must not declare a numerical matrix')
            continue
        if entry['state'] != 'VALID' or not entry['matrix_file_name']:
            errors.append(f"{name}: invalid matrix state {entry['state']}")
            continue
        matrix_path = manifest_dir / entry["matrix_file_name"]
        try:
            stats = matrix_stats(name, matrix_path, expected_dim)
        except Exception as exc:
            errors.append(f"{name}: failed to load matrix ({exc})")
            continue

        rows.append(stats)

        if not stats["square"]:
            errors.append(f"{name}: matrix is not square")
        if stats["minimum_value"] < 0:
            errors.append(f"{name}: matrix contains negative values")
        if not stats["dim_matches_labels"]:
            warnings.append(
                f"{name}: matrix dimension {stats['matrix_shape']} does not match "
                f"the {expected_dim} non-background LUT labels"
            )
    unique_shapes = sorted({tuple(row["matrix_shape"]) for row in rows})
    if len(unique_shapes) > 1:
        errors.append(f"Matrix shapes differ across connectomes: {unique_shapes}")
    report = {
        "meta": {
            "subject": subject,
            "session": session,
        },
        "inputs": {
            "lut_txt": str(lut_path),
            "matrix_manifest": str(manifest_path),
        },
        "expected": {
            "required_connectomes": REQUIRED_CONNECTOMES,
            "lut_non_background_label_count": expected_dim,
        },
        "bundle_states": {entry['connectome_name']: entry['state'] for entry in manifest},
        "connectomes": rows,
        "warnings": warnings,
        "errors": errors,
        "status": "error" if errors else ("warning" if warnings else "ok"),
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n")
    with Path(args.report_tsv).open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "connectome_name",
                "matrix_path",
                "matrix_shape",
                "expected_dim",
                "dim_matches_labels",
                "square",
                "symmetry_delta",
                "symmetrized_symmetry_delta",
                "minimum_value",
                "maximum_value",
                "sum",
                "nonzero",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return 1 if errors and args.fail_on_validation_error else 0
