"""NeuroLines nucleus connectivity operations."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np
from .io import save_labeled_heatmap, streamline_cmap, read_numeric_matrix
from .contracts import labels_by_id, load_labels, read_runtime_lut, select_semantic_labels




CMAP = streamline_cmap()


SVG_CMAP = LinearSegmentedColormap.from_list(
    "historical_raw_streamlines", ["#00ffe6", "#ff006e"]
)


plt.rcParams["svg.fonttype"] = "none"


def load_nuclei_selector(path: Path) -> set[str]:
    selected: set[str] = set()

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")

        required = {"name", "enabled"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(
                "Nuclei selector missing required column(s): "
                + ", ".join(sorted(missing))
            )

        for row in reader:
            enabled = str(row["enabled"]).strip().lower()
            if enabled in {"true", "1", "yes"}:
                nucleus = str(row["name"]).strip()
                if nucleus:
                    selected.add(nucleus)

    if not selected:
        raise RuntimeError("Nuclei selector contains no enabled nuclei")

    return selected


def load_matrix(path: Path) -> np.ndarray:
    return np.atleast_2d(read_numeric_matrix(path, csv_text=True)).astype(float)


def strengths(matrix: np.ndarray) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    all_scores: dict[int, float] = {}
    row_scores: dict[int, float] = {}
    col_scores: dict[int, float] = {}
    n = matrix.shape[0]

    for label_id in range(1, n + 1):
        row_sum = float(np.sum(matrix[label_id - 1, :]))
        col_sum = float(np.sum(matrix[:, label_id - 1]))
        if row_sum > 0:
            row_scores[label_id] = row_sum
        if col_sum > 0:
            col_scores[label_id] = col_sum
        if row_sum + col_sum > 0:
            all_scores[label_id] = row_sum + col_sum
    return all_scores, row_scores, col_scores


def write_long_tsv(path: Path, per_nucleus: dict[str, dict[int, float]], labels: dict[int, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["nucleus", "region_id", "region_name", "count"])
        for nucleus in sorted(per_nucleus):
            for region_id, count in sorted(per_nucleus[nucleus].items(), key=lambda item: item[1], reverse=True):
                writer.writerow([nucleus, region_id, labels.get(region_id, f"Label_{region_id}"), f"{count:.6f}"])


def write_wide_tsv(path: Path, per_nucleus: dict[str, dict[int, float]], labels: dict[int, str], ordered_regions: list[int]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        header = ["nucleus"] + [f"{region_id}:{labels.get(region_id, f'Label_{region_id}')}" for region_id in ordered_regions]
        writer.writerow(header)
        for nucleus in sorted(per_nucleus):
            row = [nucleus] + [f"{per_nucleus[nucleus].get(region_id, 0.0):.6f}" for region_id in ordered_regions]
            writer.writerow(row)


def write_top_files(directory: Path, suffix: str, per_nucleus: dict[str, dict[int, float]], labels: dict[int, str], top_k: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for nucleus in sorted(per_nucleus):
        out_path = directory / f"{nucleus}_{suffix}_top{top_k}.tsv"
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["nucleus", "region_id", "region_name", "count"])
            for region_id, count in sorted(per_nucleus[nucleus].items(), key=lambda item: item[1], reverse=True)[:top_k]:
                writer.writerow([nucleus, region_id, labels.get(region_id, f"Label_{region_id}"), f"{count:.6f}"])


def write_single_nucleus_vectors(directory: Path, per_nucleus: dict[str, dict[int, float]], labels: dict[int, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for nucleus in sorted(per_nucleus):
        out_path = directory / f"{nucleus}_vector.tsv"
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["region_id", "region_name", "count"])
            for region_id, count in sorted(per_nucleus[nucleus].items(), key=lambda item: item[1], reverse=True):
                writer.writerow([region_id, labels.get(region_id, f"Label_{region_id}"), f"{count:.6f}"])


def render_matrix(
    path: Path,
    title: str,
    per_nucleus: dict[str, dict[int, float]],
    labels: dict[int, str],
    ordered_regions: list[int],
    *,
    log1p: bool,
) -> None:
    nuclei = [
        nucleus
        for nucleus in sorted(per_nucleus)
        if per_nucleus[nucleus]
    ]
    if not nuclei or not ordered_regions:
        return

    matrix = np.asarray(
        [
            [
                per_nucleus[nucleus].get(region_id, 0.0)
                for region_id in ordered_regions
            ]
            for nucleus in nuclei
        ],
        dtype=float,
    )

    values = np.log1p(matrix) if log1p else matrix

    width = max(12.0, min(30.0, 0.18 * len(ordered_regions) + 5.0))
    height = max(5.0, 0.35 * len(nuclei) + 2.5)

    cmap = CMAP if log1p else (SVG_CMAP if np.any(values) else ListedColormap(["#ffffff"]))
    save_labeled_heatmap(path, values, nuclei,
        [labels.get(region_id, str(region_id)) for region_id in ordered_regions], title,
        "log1p(streamline count)" if log1p else "Streamline count",
        figsize=(width, height), cmap=cmap, vmin=0, x_fontsize=6, y_fontsize=8)


def nucleus_connectomes(args):
    tractograms_dir = Path(args.tractograms_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    raw_dir = output_dir / "raw"
    top_dir = output_dir / "top30"
    figures_dir = output_dir / "figures"
    single_dir = output_dir / "single_nucleus"
    label_map_tsv = output_dir / "atlas_label_mapping.tsv"
    target_labels_tsv = output_dir / "target_labels.tsv"
    for path in [output_dir, raw_dir, top_dir, figures_dir, single_dir]:
        path.mkdir(parents=True, exist_ok=True)
    labels = read_runtime_lut(Path(args.lut_txt).resolve())
    canonical_labels_path = Path(args.labels_tsv).resolve()
    canonical_rows, _ = load_labels(
        canonical_labels_path
    )
    canonical_by_id = labels_by_id(canonical_rows)
    target_labels_tsv.write_text(
        canonical_labels_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    runtime_ids = set(labels)
    runtime_anatomical_ids = runtime_ids - {0}
    canonical_ids = set(canonical_by_id)
    missing_in_runtime = sorted(
        canonical_ids - runtime_anatomical_ids
    )
    unknown_in_runtime = sorted(
        runtime_anatomical_ids - canonical_ids
    )
    if missing_in_runtime:
        raise RuntimeError(
            "Canonical labels absent from runtime LUT: "
            + ", ".join(map(str, missing_in_runtime))
        )
    if unknown_in_runtime:
        raise RuntimeError(
            "Runtime LUT contains labels absent from canonical contract: "
            + ", ".join(map(str, unknown_in_runtime))
        )
    cortical_left = {
        row["label_id"]
        for row in select_semantic_labels(
            canonical_rows,
            structure_class="cortex",
            hemisphere="left",
        )
    }
    cortical_right = {
        row["label_id"]
        for row in select_semantic_labels(
            canonical_rows,
            structure_class="cortex",
            hemisphere="right",
        )
    }
    with label_map_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["region_id", "region_name"])
        for region_id in sorted(labels):
            writer.writerow([region_id, labels[region_id]])
    nucleus_records: list[dict[str, object]] = []
    per_nucleus_all: dict[str, dict[int, float]] = {}
    per_nucleus_ctx: dict[str, dict[int, float]] = {}
    per_nucleus_left_ctx: dict[str, dict[int, float]] = {}
    per_nucleus_right_ctx: dict[str, dict[int, float]] = {}
    selected_nuclei = load_nuclei_selector(
        Path(args.nuclei_selector).resolve()
    )
    available_tractograms = {
        path.name.replace("_tracts.tck", ""): path
        for path in tractograms_dir.glob("*_tracts.tck")
    }
    available_selected_nuclei = sorted(
        selected_nuclei & set(available_tractograms)
    )
    unavailable_selected_nuclei = sorted(
        selected_nuclei - set(available_tractograms)
    )
    if args.phase == "prepare":
        if args.matrix_plan is None:
            raise ValueError("--matrix-plan is required in prepare phase")
        with args.matrix_plan.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["tractogram", "matrix"])
            for nucleus in available_selected_nuclei:
                writer.writerow([available_tractograms[nucleus], raw_dir / f"{nucleus}_to_atlas.csv"])
        return 0
    for nucleus in available_selected_nuclei:
        tractogram_path = available_tractograms[nucleus]
        raw_matrix = raw_dir / f"{nucleus}_to_atlas.csv"

        matrix = load_matrix(raw_matrix)
        all_scores, row_scores, col_scores = strengths(matrix)

        ctx_scores: dict[int, float] = {}
        left_scores: dict[int, float] = {}
        right_scores: dict[int, float] = {}
        if nucleus.startswith("Left"):
            for region_id in cortical_left:
                if region_id in all_scores:
                    ctx_scores[region_id] = all_scores[region_id]
                    left_scores[region_id] = all_scores[region_id]
        elif nucleus.startswith("Right"):
            for region_id in cortical_right:
                if region_id in all_scores:
                    ctx_scores[region_id] = all_scores[region_id]
                    right_scores[region_id] = all_scores[region_id]

        per_nucleus_all[nucleus] = all_scores
        per_nucleus_ctx[nucleus] = ctx_scores
        per_nucleus_left_ctx[nucleus] = left_scores
        per_nucleus_right_ctx[nucleus] = right_scores

        nucleus_records.append(
            {
                "nucleus_name": nucleus,
                "tractogram_path": str(tractogram_path),
                "matrix_path": str(raw_matrix),
                "matrix_shape": list(matrix.shape),
                "nonzero_entries": int(np.count_nonzero(matrix)),
                "row_targets": len(row_scores),
                "column_targets": len(col_scores),
                "ctx_targets": len(ctx_scores),
            }
        )
    all_regions = sorted({region_id for scores in per_nucleus_all.values() for region_id in scores})
    ctx_regions = sorted({region_id for scores in per_nucleus_ctx.values() for region_id in scores})
    left_ctx_regions = sorted({region_id for scores in per_nucleus_left_ctx.values() for region_id in scores})
    right_ctx_regions = sorted({region_id for scores in per_nucleus_right_ctx.values() for region_id in scores})
    write_long_tsv(output_dir / "all_regions_long.tsv", per_nucleus_all, labels)
    write_wide_tsv(output_dir / "all_regions_wide.tsv", per_nucleus_all, labels, all_regions)
    write_long_tsv(output_dir / "cortical_regions_long.tsv", per_nucleus_ctx, labels)
    write_wide_tsv(output_dir / "cortical_regions_wide.tsv", per_nucleus_ctx, labels, ctx_regions)
    write_long_tsv(output_dir / "left_cortical_regions_long.tsv", per_nucleus_left_ctx, labels)
    write_wide_tsv(output_dir / "left_cortical_regions_wide.tsv", per_nucleus_left_ctx, labels, left_ctx_regions)
    write_long_tsv(output_dir / "right_cortical_regions_long.tsv", per_nucleus_right_ctx, labels)
    write_wide_tsv(output_dir / "right_cortical_regions_wide.tsv", per_nucleus_right_ctx, labels, right_ctx_regions)
    write_top_files(top_dir, "ctx", per_nucleus_ctx, labels, args.top_k)
    write_single_nucleus_vectors(single_dir, per_nucleus_ctx, labels)
    render_matrix(figures_dir / "cortical_regions_matrix.svg", "Nucleus to cortical targets", per_nucleus_ctx, labels, ctx_regions, log1p=False)
    render_matrix(figures_dir / "left_cortical_regions_matrix.svg", "Left nuclei to left cortical targets", per_nucleus_left_ctx, labels, left_ctx_regions, log1p=False)
    render_matrix(figures_dir / "right_cortical_regions_matrix.svg", "Right nuclei to right cortical targets", per_nucleus_right_ctx, labels, right_ctx_regions, log1p=False)
    render_matrix(
        figures_dir / "cortical_regions_matrix_log1p.png",
        "Nucleus to cortical targets (log1p)",
        per_nucleus_ctx,
        labels,
        ctx_regions,
        log1p=True,
    )
    render_matrix(
        figures_dir / "left_cortical_regions_matrix_log1p.png",
        "Left nuclei to left cortical targets (log1p)",
        per_nucleus_left_ctx,
        labels,
        left_ctx_regions,
        log1p=True,
    )
    render_matrix(
        figures_dir / "right_cortical_regions_matrix_log1p.png",
        "Right nuclei to right cortical targets (log1p)",
        per_nucleus_right_ctx,
        labels,
        right_ctx_regions,
        log1p=True,
    )
    base = f"{args.subject}_{args.session}" if args.session else args.subject
    report = {
        "meta": {
            "id": base,
            "subject": args.subject,
            "session": args.session,
        },
        "inputs": {
            "tractograms_dir": str(tractograms_dir),
            "atlas_dwi": str(Path(args.atlas_dwi).resolve()),
            "lut_txt": str(Path(args.lut_txt).resolve()),
        },
        "outputs": {
            "raw_dir": str(raw_dir),
            "top_dir": str(top_dir),
            "figures_dir": str(figures_dir),
            "single_dir": str(single_dir),
            "label_map_tsv": str(label_map_tsv),
        },
        "summary": {
            "nucleus_connectome_count": len(nucleus_records),
            "selector_requested_count": len(selected_nuclei),
            "selector_available_count": len(available_selected_nuclei),
            "selector_unavailable_count": len(unavailable_selected_nuclei),
            "selector_unavailable_nuclei": unavailable_selected_nuclei,
            "raw_files_count": len(list(raw_dir.glob("*_to_atlas.csv"))),
            "ctx_regions_count": len(ctx_regions),
            "left_ctx_regions_count": len(left_ctx_regions),
            "right_ctx_regions_count": len(right_ctx_regions),
            "top_k": args.top_k,
        },
        "nucleus_records": nucleus_records,
    }
    report_json = output_dir / "thalamic_nuclei_connectomes.json"
    report_tsv = output_dir / "thalamic_nuclei_connectomes.tsv"
    report_json.write_text(json.dumps(report, indent=2) + "\n")
    with report_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "nucleus_name",
                "tractogram_path",
                "matrix_path",
                "matrix_shape",
                "nonzero_entries",
                "row_targets",
                "column_targets",
                "ctx_targets",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for record in nucleus_records:
            writer.writerow(record)
    return 0
