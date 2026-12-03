"""NeuroLines qc operations."""
from __future__ import annotations
from .io import read_json

import csv
import json
from pathlib import Path
import pandas as pd
from .io import read_json as load_json, write_multiqc_table
import numpy as np


def subject(args):
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    bundle_inventory = load_json(
        args.bundle_inventory_json
    )
    thalamic_segmentation = load_json(
        args.thalamic_segmentation_json
    )
    nuclei_inventory = load_json(
        args.nuclei_inventory_json
    )
    nuclei_connectomes = load_json(
        args.nuclei_connectomes_json
    )
    connectivity_validation = load_json(
        args.connectivity_validation_json
    )
    microstructure = load_json(
        args.microstructure_json
    )
    microstructure_df = pd.read_csv(
        args.microstructure_csv
    )
    warnings: list[str] = []
    errors: list[str] = []
    validation_status = connectivity_validation.get(
        "status",
        "unknown",
    )
    if validation_status != "ok":
        warnings.append(
            f"connectivity_validation_status={validation_status}"
        )
    validation_errors = connectivity_validation.get(
        "errors",
        [],
    )
    if validation_errors:
        errors.extend(
            str(item)
            for item in validation_errors
        )
    bundle_counts_raw = (
        bundle_inventory.get("counts", {})
        or {}
    )
    bundle_files_raw = (
        bundle_inventory.get("bundle_files", {})
        or {}
    )
    legacy_bundle_records = (
        bundle_inventory.get("bundle_records", [])
        or []
    )
    bundle_streamline_counts = {}
    for name, value in bundle_counts_raw.items():

        try:
            bundle_streamline_counts[
                str(name)
            ] = int(value)

        except (TypeError, ValueError):
            continue
    if bundle_files_raw:

        bundle_total_count = len(
            bundle_files_raw
        )

        bundle_saved_count = sum(
            1
            for path in bundle_files_raw.values()
            if path
        )

    elif bundle_streamline_counts:

        bundle_total_count = len(
            bundle_streamline_counts
        )

        bundle_saved_count = sum(
            1
            for value in bundle_streamline_counts.values()
            if value > 0
        )

    else:

        bundle_total_count = len(
            legacy_bundle_records
        )

        bundle_saved_count = sum(
            bool(record.get("saved"))
            for record in legacy_bundle_records
        )
    if bundle_saved_count == 0:
        errors.append(
            "no_saved_bundle"
        )
    nuclei_summary = nuclei_inventory.get(
        "summary",
        {},
    )
    skipped_nuclei = int(
        nuclei_summary.get(
            "skipped_count",
            0,
        )
    )
    nuclei_success_count = int(
        nuclei_summary.get(
            "success_count",
            0,
        )
    )
    nuclei_requested_count = int(
        nuclei_summary.get(
            "requested_nuclei_count",
            0,
        )
    )
    if nuclei_success_count == 0:
        errors.append(
            "no_successful_thalamic_nucleus"
        )
    nuclei_connectome_count = int(
        nuclei_connectomes
        .get("summary", {})
        .get(
            "nucleus_connectome_count",
            0,
        )
    )
    microstructure_summary = microstructure.get(
        "summary",
        {},
    )
    microstructure_counts = (
        microstructure_summary.get(
            "structure_type_counts",
            {},
        )
        or {}
    )
    if not microstructure_counts:
        errors.append(
            "missing_microstructure_rows"
        )
    microstructure_row_count = int(
        microstructure_summary.get(
            "row_count",
            len(microstructure_df),
        )
    )
    status = "ok"
    if errors:
        status = "error"

    elif warnings:
        status = "warning"
    subject_id = (
        f"{args.subject}_{args.session}"
        if args.session
        else args.subject
    )
    summary = {

        "meta": {
            "id": subject_id,
            "subject": args.subject,
            "session": args.session,
        },

        "status": status,

        "warnings": warnings,

        "errors": errors,

        "anatomy": {
            "existing_freesurfer":
                thalamic_segmentation
                .get("inputs", {})
                .get("fs_dir"),

            "thalamic_segmentation_source":
                thalamic_segmentation
                .get("methods", {})
                .get("segmentation_source"),
        },

        "counts": {

            "bundle_saved_count":
                bundle_saved_count,

            "bundle_total_count":
                bundle_total_count,

            "bundle_streamline_counts":
                bundle_streamline_counts,

            "nuclei_requested_count":
                nuclei_requested_count,

            "nuclei_success_count":
                nuclei_success_count,

            "nuclei_skipped_count":
                skipped_nuclei,

            "nuclei_connectome_count":
                nuclei_connectome_count,

            "microstructure_row_count":
                microstructure_row_count,

            "microstructure_global_count":
                int(
                    microstructure_counts.get(
                        "global",
                        0,
                    )
                ),

            "microstructure_tract_count":
                int(
                    microstructure_counts.get(
                        "tract",
                        0,
                    )
                ),

            "microstructure_nucleus_count":
                int(
                    microstructure_counts.get(
                        "nucleus",
                        0,
                    )
                ),
        },

        "upstream": {

            "bundle_inventory_json":
                str(
                    Path(
                        args.bundle_inventory_json
                    ).resolve()
                ),

            "thalamic_segmentation_json":
                str(
                    Path(
                        args.thalamic_segmentation_json
                    ).resolve()
                ),

            "nuclei_inventory_json":
                str(
                    Path(
                        args.nuclei_inventory_json
                    ).resolve()
                ),

            "nuclei_connectomes_json":
                str(
                    Path(
                        args.nuclei_connectomes_json
                    ).resolve()
                ),

            "connectivity_validation_json":
                str(
                    Path(
                        args.connectivity_validation_json
                    ).resolve()
                ),

            "microstructure_json":
                str(
                    Path(
                        args.microstructure_json
                    ).resolve()
                ),

            "microstructure_csv":
                str(
                    Path(
                        args.microstructure_csv
                    ).resolve()
                ),
        },
    }
    report_json = (
        output_dir /
        "subject_qc.json"
    )
    report_json.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )
    report_tsv = (
        output_dir /
        "subject_qc.tsv"
    )
    fieldnames = [
        "id",
        "subject",
        "session",
        "status",
        "bundle_saved_count",
        "bundle_total_count",
        "nuclei_requested_count",
        "nuclei_success_count",
        "nuclei_skipped_count",
        "nuclei_connectome_count",
        "microstructure_row_count",
        "microstructure_global_count",
        "microstructure_tract_count",
        "microstructure_nucleus_count",
        "warning_count",
        "error_count",
    ]
    with report_tsv.open(
        "w",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
        )

        writer.writeheader()

        row = {key: summary["meta"][key] for key in ("id", "subject", "session")}
        row["status"] = summary["status"]
        row.update({key: summary["counts"][key] for key in fieldnames if key in summary["counts"]})
        row["warning_count"] = len(warnings)
        row["error_count"] = len(errors)
        writer.writerow(row)
    custom_dir = output_dir / "subject_qc_custom"
    write_multiqc_table(custom_dir, "neurolines_subject_status", "Subject QC status",
                        pd.DataFrame([{"id": subject_id, "status": status,
                                       "warning_count": len(warnings),
                                       "error_count": len(errors)}]))
    count_rows = [
        {"metric": key, "value": value}
        for key, value in summary["counts"].items()
        if key != "bundle_streamline_counts"
    ]
    count_rows.extend(
        {"metric": f"bundle_streamlines:{name}", "value": value}
        for name, value in summary["counts"]["bundle_streamline_counts"].items()
    )
    write_multiqc_table(custom_dir, "neurolines_subject_counts", "Subject QC counts",
                        pd.DataFrame(count_rows))
    write_multiqc_table(custom_dir, "neurolines_subject_anatomy", "Anatomical sources",
                        pd.DataFrame([summary["anatomy"]]).fillna("unavailable"))
    write_multiqc_table(custom_dir, "neurolines_subject_warnings", "Subject QC warnings",
                        pd.DataFrame({"warning": warnings or ["none"]}))
    write_multiqc_table(custom_dir, "neurolines_subject_errors", "Subject QC errors",
                        pd.DataFrame({"error": errors or ["none"]}))
    return 0


ROBUST_WARNING = 3.5


ROBUST_STRONG = 5.0


MIN_OUTLIER_N = 20


def robust_summary(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if x.size == 0:
        return {
            "n": 0,
            "median": np.nan,
            "mad": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "minimum": np.nan,
            "maximum": np.nan,
        }

    median = float(np.median(x))
    mad = float(np.median(np.abs(x - median)))

    return {
        "n": int(x.size),
        "median": median,
        "mad": mad,
        "q1": float(np.percentile(x, 25)),
        "q3": float(np.percentile(x, 75)),
        "minimum": float(np.min(x)),
        "maximum": float(np.max(x)),
    }


def load_subject_qc(paths):
    rows = []

    for path in paths:
        p = Path(path)

        d = read_json(p)

        meta = d.get("meta", {})
        counts = d.get("counts", {})
        bundles = counts.get("bundle_streamline_counts", {}) or {}

        row = {
            "subject": meta.get("subject"),
            "session": meta.get("session"),
            "subject_qc_status": d.get("status"),
            "warning_count": len(d.get("warnings", [])),
            "error_count": len(d.get("errors", [])),
            "bundle_saved_count": counts.get("bundle_saved_count"),
            "bundle_total_count": counts.get("bundle_total_count"),
            "nuclei_requested_count": counts.get("nuclei_requested_count"),
            "nuclei_success_count": counts.get("nuclei_success_count"),
            "nuclei_skipped_count": counts.get("nuclei_skipped_count"),
            "nuclei_connectome_count": counts.get("nuclei_connectome_count"),
            "microstructure_row_count": counts.get("microstructure_row_count"),
        }

        for name, value in sorted(bundles.items()):
            row[f"streamlines_{name}"] = value

        rows.append(row)

    return pd.DataFrame(rows)


def load_microstructure(paths):
    frames = []

    for path in paths:
        p = Path(path)
        df = pd.read_csv(p)
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def append_metric(rows, outliers, values, identity, scope, structure_type,
                  structure, metric):
    """Apply the same robust summary and alert policy to either QC source."""
    rows.append({"scope": scope, "structure_type": structure_type,
                 "structure": structure, "metric": metric,
                 **robust_summary(values)})
    for i, z in enumerate(robust_z(values, min_outlier_n=MIN_OUTLIER_N)):
        if not np.isfinite(z) or abs(z) < ROBUST_WARNING:
            continue
        subject, session = identity(i)
        outliers.append({
            "subject": subject, "session": session, "scope": scope,
            "structure_type": structure_type, "structure": structure,
            "metric": metric, "value": values[i], "robust_z": z,
            "severity": "strong" if abs(z) > ROBUST_STRONG else "warning",
        })


def cohort(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    subject_df = load_subject_qc(args.subject_qc)
    micro_df = load_microstructure(args.microstructure_csv)
    global_rows = micro_df[
        micro_df["structure_type"].astype(str) == "global"
    ].copy()
    wanted_global = [
        "streamline_count",
        "anatomical_voxel_count",
        "nucleus_visited_voxels",
        "nucleus_density_sum",
        "projection_visited_voxels",
        "projection_density_sum",
        "FA_projection_mean",
        "FA_projection_weighted_mean",
        "FA_nucleus_mean",
        "FA_nucleus_density_weighted_mean",
        "MD_projection_mean",
        "MD_projection_weighted_mean",
        "MD_nucleus_mean",
        "MD_nucleus_density_weighted_mean",
        "RD_projection_mean",
        "RD_projection_weighted_mean",
        "RD_nucleus_mean",
        "RD_nucleus_density_weighted_mean",
        "AD_projection_mean",
        "AD_projection_weighted_mean",
        "AD_nucleus_mean",
        "AD_nucleus_density_weighted_mean",
    ]
    for _, row in global_rows.iterrows():
        mask = (
            subject_df["subject"].astype(str).eq(str(row["subject"]))
            &
            subject_df["session"].astype(str).eq(str(row["session"]))
        )

        for metric in wanted_global:
            if metric in row.index:
                subject_df.loc[mask, f"global_{metric}"] = row[metric]
    subject_df.to_csv(
        out / "cohort_qc_subjects.tsv",
        sep="\t",
        index=False,
    )
    metric_rows = []
    outlier_rows = []
    excluded = {
        "subject",
        "session",
        "subject_qc_status",
    }
    preferred_subject_metrics = [
        "bundle_saved_count",
        "bundle_total_count",
        "nuclei_requested_count",
        "nuclei_success_count",
        "nuclei_skipped_count",
        "nuclei_connectome_count",
        "microstructure_row_count",
        "streamlines_ATR",
        "streamlines_STR",
        "streamlines_PTR",
        "streamlines_ITR",
        "streamlines_OTHER",
        "global_streamline_count",
        "global_anatomical_voxel_count",
        "global_nucleus_visited_voxels",
        "global_nucleus_density_sum",
        "global_projection_visited_voxels",
        "global_projection_density_sum",
        "global_FA_projection_mean",
        "global_FA_projection_weighted_mean",
        "global_FA_nucleus_mean",
        "global_FA_nucleus_density_weighted_mean",
        "global_MD_projection_mean",
        "global_MD_projection_weighted_mean",
        "global_MD_nucleus_mean",
        "global_MD_nucleus_density_weighted_mean",
        "global_RD_projection_mean",
        "global_RD_projection_weighted_mean",
        "global_RD_nucleus_mean",
        "global_RD_nucleus_density_weighted_mean",
        "global_AD_projection_mean",
        "global_AD_projection_weighted_mean",
        "global_AD_nucleus_mean",
        "global_AD_nucleus_density_weighted_mean",
    ]
    numeric_cols = [
        col
        for col in preferred_subject_metrics
        if col in subject_df.columns
        and pd.api.types.is_numeric_dtype(subject_df[col])
    ]
    for metric in numeric_cols:
        vals = pd.to_numeric(
            subject_df[metric],
            errors="coerce",
        ).to_numpy(dtype=float)

        append_metric(metric_rows, outlier_rows, vals,
                      lambda i: (subject_df.iloc[i]["subject"], subject_df.iloc[i]["session"]),
                      "subject", "subject", "ALL", metric)
    ignore_micro_cols = {
        "subject",
        "session",
        "structure",
        "structure_type",
        "source_tck_file",
        "source_density_file",
        "source_anatomical_mask_file",
    }
    micro_numeric_cols = [
        col
        for col in micro_df.columns
        if col not in ignore_micro_cols
        and pd.api.types.is_numeric_dtype(micro_df[col])
    ]
    for (stype, structure), group in micro_df.groupby(
        ["structure_type", "structure"],
        dropna=False,
    ):

        for metric in micro_numeric_cols:
            vals = pd.to_numeric(
                group[metric],
                errors="coerce",
            ).to_numpy(dtype=float)

            append_metric(metric_rows, outlier_rows, vals,
                          lambda i: (group.iloc[i]["subject"], group.iloc[i]["session"]),
                          "microstructure", stype, structure, metric)
    metrics_df = pd.DataFrame(metric_rows)
    outliers_df = pd.DataFrame(outlier_rows)
    metrics_df.to_csv(
        out / "cohort_qc_metrics.tsv",
        sep="\t",
        index=False,
    )
    if outliers_df.empty:
        outliers_df = pd.DataFrame(columns=[
            "subject",
            "session",
            "scope",
            "structure_type",
            "structure",
            "metric",
            "value",
            "robust_z",
            "severity",
        ])
    outliers_df.to_csv(
        out / "cohort_qc_outliers.tsv",
        sep="\t",
        index=False,
    )
    status_counts = (
        subject_df["subject_qc_status"]
        .value_counts(dropna=False)
        .to_dict()
    )
    summary = {
        "n_subjects": int(
            subject_df["subject"].nunique()
        ),
        "n_subject_sessions": int(
            len(subject_df)
        ),
        "subject_status_counts": {
            str(k): int(v)
            for k, v in status_counts.items()
        },
        "n_metrics": int(len(metrics_df)),
        "n_outliers": int(len(outliers_df)),
        "n_warning_outliers": int(
            (outliers_df["severity"] == "warning").sum()
        ),
        "n_strong_outliers": int(
            (outliers_df["severity"] == "strong").sum()
        ),
        "robust_z": {
            "formula": "0.6745 * (x - median) / MAD",
            "minimum_n": MIN_OUTLIER_N,
            "enabled": int(len(subject_df)) >= MIN_OUTLIER_N,
            "warning_threshold": ROBUST_WARNING,
            "strong_threshold": ROBUST_STRONG,
        },
    }
    report = {
        "status": (
            "warning"
            if summary["n_strong_outliers"] > 0
            else "ok"
        ),
        "summary": summary,
    }
    (out / "cohort_qc.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=True,
        ) + "\n"
    )
    print(json.dumps(report, indent=2))


def robust_z(values, min_outlier_n=20):
    """Historical unscaled MAD rule; missing and small samples stay NaN."""
    x = np.asarray(values, dtype=float)
    finite = np.isfinite(x)
    out = np.full(x.shape, np.nan, dtype=float)
    if finite.sum() < min_outlier_n:
        return out
    xf = x[finite]
    median = np.median(xf)
    mad = np.median(np.abs(xf - median))
    if mad != 0:
        out[finite] = 0.6745 * (xf - median) / mad
    return out
