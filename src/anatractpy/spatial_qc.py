"""NeuroLines spatial qc operations."""
from __future__ import annotations
from .io import manifest_inputs
import tempfile

import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from .qc import robust_z


TRACTS = (
    "THALtoBRAIN",
    "ATR",
    "STR",
    "PTR",
    "ITR",
    "OTHER",
)


CONSENSUS_THRESHOLDS = (0.50, 0.75, 0.90)


MIN_OUTLIER_N = 20


ROBUST_WARNING = 3.5


ROBUST_STRONG = 5.0


SPATIAL_QC_METRICS = (
    "dice",
    "reference_coverage",
)


RELATIVE_OUTLIER_THRESHOLD = 0.50


def load_mask(path: Path):
    """
    Load only the binary support required for spatial QC.

    Using the array proxy directly avoids the unnecessary float64
    conversion performed by get_fdata().
    """
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if not np.isfinite(data).all():
        raise ValueError(f'Non-finite density values cannot be evaluated by spatial_qc: {path}')

    return img, np.asarray(data > 0, dtype=bool)


def check_geometry(ref_img, img, path):
    if ref_img.shape != img.shape:
        raise ValueError(
            f"Geometry mismatch for {path}: "
            f"{img.shape} != {ref_img.shape}"
        )

    if not np.allclose(ref_img.affine, img.affine, atol=1e-5, rtol=0):
        raise ValueError(
            f"Affine mismatch for {path}"
        )


def overlap_metrics(subject_mask, reference_mask):
    subject_voxels = int(subject_mask.sum())
    reference_voxels = int(reference_mask.sum())

    intersection = int(
        np.logical_and(subject_mask, reference_mask).sum()
    )

    union = int(
        np.logical_or(subject_mask, reference_mask).sum()
    )

    if subject_voxels + reference_voxels > 0:
        dice = (
            2.0 * intersection /
            (subject_voxels + reference_voxels)
        )
    else:
        dice = np.nan

    jaccard = (
        intersection / union
        if union > 0
        else np.nan
    )

    reference_coverage = (
        intersection / reference_voxels
        if reference_voxels > 0
        else np.nan
    )

    subject_coverage = (
        intersection / subject_voxels
        if subject_voxels > 0
        else np.nan
    )

    return {
        "subject_voxels": subject_voxels,
        "reference_voxels": reference_voxels,
        "intersection_voxels": intersection,
        "union_voxels": union,
        "dice": dice,
        "jaccard": jaccard,
        "reference_coverage": reference_coverage,
        "subject_coverage": subject_coverage,
    }


def subject_maps_from_inputs(values, tracts=TRACTS):
    subjects = {}

    for value in values or []:
        parts = value.split("|", 3)

        if len(parts) != 4:
            raise ValueError(
                f"Invalid --input value: {value}"
            )

        subject, session, tract, path = parts

        if tract not in tracts:
            continue

        key = (subject, session)
        if tract in subjects.get(key, {}):
            raise ValueError(f'Duplicate spatial QC input: {subject}/{session}/{tract}')
        subjects.setdefault(key, {})[tract] = Path(path)

    return subjects


def discover_subject_maps(subject_root: Path, session: str, tracts=TRACTS):
    subjects = {}

    for subject_dir in sorted(subject_root.glob("sub-*")):
        if not subject_dir.is_dir():
            continue

        subject = subject_dir.name

        density_dir = (
            subject_dir /
            session /
            "06_mni_niphd" /
            "density_maps"
        )

        if not density_dir.exists():
            continue

        tract_maps = {}

        for tract in tracts:
            pattern = (
                f"{subject}_{session}_tract-{tract}_"
                "space-NIHPD_density.nii.gz"
            )

            path = density_dir / pattern

            if path.exists():
                tract_maps[tract] = path

        if tract_maps:
            subjects[(subject, session)] = tract_maps

    return subjects


def spatial(args):
    tracts = tuple(getattr(args, 'tracts', None) or TRACTS)
    if not tracts or len(set(tracts)) != len(tracts):
        raise ValueError('QC tract identities must be unique')
    thresholds = [float(value) for value in args.thresholds.split(',')]
    if not thresholds or any(not np.isfinite(value) or not 0 <= value <= 1 for value in thresholds) or len(set(thresholds)) != len(thresholds):
        raise ValueError('Presence thresholds must be unique finite fractions in [0,1]')
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    inputs = manifest_inputs(args)
    if inputs:
        # Normal Nextflow execution:
        # density maps and their metadata are supplied directly by the
        # workflow, so no published subject directory needs to be scanned.
        subjects = subject_maps_from_inputs(inputs, tracts)
    elif args.subject_root:
        # Standalone/manual fallback:
        # discover already-published NIHPD density maps from disk.
        subject_root = Path(args.subject_root)
        subjects = discover_subject_maps(
            subject_root,
            args.session, tracts,
        )
    else:
        raise SystemExit(
            "Provide either --input or --subject-root."
        )
    subject_ids = sorted(subjects)
    if not subject_ids:
        raise SystemExit(
            "No observations supplied to spatial cohort QC."
        )
    rows = []
    manifest = {
        "sessions": sorted({session for subject, session in subjects}),
        "n_observations": len(subject_ids),
        "observation_unit": "subject/session",
        "n_subjects": len({subject for subject, session in subject_ids}),
        "tracts": {},
        "leave_one_out": True,
        "consensus_thresholds": list(
            thresholds
        ),
        "minimum_outlier_n": MIN_OUTLIER_N,
    }
    for tract in tracts:
        tract_subjects = [
            subject
            for subject in subject_ids
            if tract in subjects[subject]
        ]

        if len(tract_subjects) < 2:
            manifest["tracts"][tract] = {
                "n_subjects": len(tract_subjects),
                "status": "insufficient_subjects",
            }
            for subject in tract_subjects:
                for threshold in thresholds:
                    rows.append({
                        'subject': subject[0], 'session': subject[1], 'tract': tract,
                        'threshold': threshold, 'n_reference_subjects': 0,
                        'dice': np.nan, 'jaccard': np.nan,
                        'reference_coverage': np.nan, 'subject_coverage': np.nan,
                    })
            continue

        with tempfile.TemporaryDirectory(prefix='spatial-masks-', dir=outdir) as cache:
            masks = {}
            ref_img = None
            total_occurrence = None

            for subject in tract_subjects:
                path = subjects[subject][tract]

                print(
                    f"[spatial-qc] loading {tract}: "
                    f"{subject} -> {path}",
                    flush=True,
                )

                img, mask = load_mask(path)

                if ref_img is None:
                    ref_img = img
                    total_occurrence = np.zeros(
                        mask.shape,
                        dtype=np.uint32,
                    )
                else:
                    check_geometry(
                        ref_img,
                        img,
                        path,
                    )

                packed = Path(cache) / f"{len(masks):05d}.npy"
                np.save(packed, np.packbits(mask))
                masks[subject] = packed

                # Incremental voxel-wise subject count.
                # This replaces construction of a 4-D cohort stack.
                total_occurrence += mask

            manifest["tracts"][tract] = {
                "n_subjects": len(tract_subjects),
                "status": "ok",
            }

            n_reference_subjects = len(tract_subjects) - 1

            for subject in tract_subjects:
                subject_mask = np.unpackbits(np.load(masks[subject], mmap_mode='r'),
                    count=total_occurrence.size).reshape(total_occurrence.shape).astype(bool)

                # Exact leave-one-out occurrence:
                #
                #   sum(other masks) / (N - 1)
                #
                # Algebraically identical to the previous
                # np.stack(others).mean(axis=0), without creating
                # a large 4-D array for every subject.
                loo_occurrence = (
                    total_occurrence - subject_mask
                ).astype(np.float32) / n_reference_subjects

                for threshold in thresholds:
                    reference = (
                        loo_occurrence >= threshold
                    )

                    metrics = overlap_metrics(
                        subject_mask,
                        reference,
                    )

                    rows.append({
                        "subject": subject[0],
                        "session": subject[1],
                        "tract": tract,
                        "threshold": threshold,
                        "n_reference_subjects": n_reference_subjects,
                        **metrics,
                    })
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(
            "No spatial QC rows were generated."
        )
    df["decision_evaluable"] = True
    outlier_rows = []
    for (
        tract,
        threshold,
    ), group in df.groupby(
        ["tract", "threshold"],
        sort=True,
    ):

        # Preserve robust-z for all descriptive metrics.
        for metric in (
            "dice",
            "jaccard",
            "reference_coverage",
            "subject_coverage",
        ):
            values = group[metric].to_numpy(dtype=float)
            rz = robust_z(values, min_outlier_n=MIN_OUTLIER_N)

            df.loc[
                group.index,
                f"{metric}_robust_z"
            ] = rz

        # Formal QC decision only uses Dice and reference coverage.
        for metric in SPATIAL_QC_METRICS:

            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            )

            finite_values = values[
                np.isfinite(values)
            ]

            if finite_values.empty:
                df.loc[group.index, 'decision_evaluable'] = False
                continue

            cohort_median = float(
                np.median(
                    finite_values.to_numpy(dtype=float)
                )
            )

            if not np.isfinite(cohort_median) or cohort_median <= 0:
                df.loc[group.index, 'decision_evaluable'] = False
                continue

            for idx in group.index:

                value = float(df.loc[idx, metric])

                if not np.isfinite(value):
                    df.loc[idx, 'decision_evaluable'] = False
                    continue

                relative_deficit = (
                    cohort_median - value
                ) / cohort_median

                # Values equal to or above the cohort median cannot
                # represent a low spatial-agreement outlier.
                if relative_deficit < RELATIVE_OUTLIER_THRESHOLD:
                    continue

                r = df.loc[idx]

                outlier_rows.append({
                    "subject": r["subject"],
                    "session": r["session"],
                    "tract": tract,
                    "threshold": threshold,
                    "metric": metric,
                    "value": value,
                    "cohort_median": cohort_median,
                    "relative_deficit": relative_deficit,
                    "percent_difference": (
                        -100.0 * relative_deficit
                    ),
                    "robust_z": r.get(
                        f"{metric}_robust_z",
                        np.nan,
                    ),
                    "severity": "outlier",
                })
    outliers = pd.DataFrame(outlier_rows)
    if outliers.empty:
        outliers = pd.DataFrame(columns=[
            "subject",
            "session",
            "tract",
            "threshold",
            "metric",
            "value",
            "cohort_median",
            "relative_deficit",
            "percent_difference",
            "robust_z",
            "severity",
        ])
    df.to_csv(
        outdir / "spatial_qc_subjects.tsv",
        sep="\t",
        index=False,
    )
    outliers.to_csv(
        outdir / "spatial_qc_outliers.tsv",
        sep="\t",
        index=False,
    )
    summary_rows = []
    for (
        tract,
        threshold,
    ), group in df.groupby(
        ["tract", "threshold"],
        sort=True,
    ):

        for metric in (
            "dice",
            "jaccard",
            "reference_coverage",
            "subject_coverage",
        ):
            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            ).dropna().to_numpy(dtype=float)

            if len(values) == 0:
                continue

            med = float(np.median(values))
            mad = float(
                np.median(
                    np.abs(values - med)
                )
            )

            summary_rows.append({
                "tract": tract,
                "threshold": threshold,
                "metric": metric,
                "n": len(values),
                "median": med,
                "mad": mad,
                "q1": float(
                    np.percentile(values, 25)
                ),
                "q3": float(
                    np.percentile(values, 75)
                ),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "outlier_detection_enabled": (
                    len(values) >= MIN_OUTLIER_N
                ),
            })
    summary_df = pd.DataFrame(summary_rows, columns=['tract', 'threshold', 'metric', 'n', 'median', 'mad', 'q1', 'q3', 'minimum', 'maximum', 'outlier_detection_enabled'])
    summary_df.to_csv(
        outdir / "spatial_qc_metrics.tsv",
        sep="\t",
        index=False,
    )
    bundle_decision_rows = []
    for subject, observation_session in sorted(set(df[['subject', 'session']].itertuples(index=False, name=None))):

        subject_df = df[
            df["subject"].astype(str).eq(subject) & df['session'].astype(str).eq(observation_session)
        ]

        session_values = (
            subject_df["session"]
            .dropna()
            .astype(str)
            .unique()
        )

        session = (
            session_values[0]
            if len(session_values)
            else ""
        )

        for tract in tracts:

            tract_df = subject_df[
                subject_df["tract"].astype(str).eq(tract)
            ]

            if tract_df.empty:
                # Missing QC evidence is not an anatomical zero or VALID_EMPTY.
                bundle_decision_rows.append({
                    'subject': subject, 'session': session, 'tract': tract,
                    'status': 'NOT_EVALUABLE', 'reason': 'missing_qc_result',
                    'n_outlier_metrics': 0,
                })
                continue

            tract_flags = outliers[
                outliers["subject"].astype(str).eq(subject)
                & outliers['session'].astype(str).eq(observation_session)
                & outliers["tract"].astype(str).eq(tract)
            ]

            missing_thresholds = set(tract_df['threshold']) != set(thresholds)
            evaluable = (not missing_thresholds
                         and bool(tract_df['decision_evaluable'].all())
                         and np.isfinite(tract_df[list(SPATIAL_QC_METRICS)].to_numpy(dtype=float)).all())
            status = ('NOT_EVALUABLE' if not evaluable else ('OUTLIER' if not tract_flags.empty else 'PASS'))

            reason = ("" if evaluable else "missing_qc_result" if missing_thresholds
                      else "non_calculable_measurement_or_reference")

            if evaluable and not tract_flags.empty:
                pieces = []

                for _, flag in tract_flags.iterrows():
                    pieces.append(
                        (
                            f"{flag['metric']} "
                            f"@{float(flag['threshold']):.2f}: "
                            f"{float(flag['value']):.4f} vs "
                            f"median {float(flag['cohort_median']):.4f} "
                            f"({float(flag['percent_difference']):.1f}%)"
                        )
                    )

                reason = "; ".join(pieces)

            bundle_decision_rows.append({
                "subject": subject,
                "session": session,
                "tract": tract,
                "status": status,
                "reason": reason,
                "n_outlier_metrics": int(
                    len(tract_flags)
                ),
            })
    bundle_decisions = pd.DataFrame(
        bundle_decision_rows
    )
    bundle_decisions.to_csv(
        outdir / "spatial_qc_bundles.tsv",
        sep="\t",
        index=False,
    )
    subject_decision_rows = []
    for subject, observation_session in sorted(set(bundle_decisions[['subject', 'session']].itertuples(index=False, name=None))):
        s = bundle_decisions[
            bundle_decisions['subject'].astype(str).eq(subject)
            & bundle_decisions['session'].astype(str).eq(observation_session)
        ]

        outlier_bundles = sorted(
            s.loc[
                s["status"].astype(str).eq("OUTLIER"),
                "tract",
            ]
            .astype(str)
            .unique()
        )

        status = ('NOT_EVALUABLE' if s['status'].eq('NOT_EVALUABLE').any() else ('OUTLIER' if outlier_bundles else 'PASS'))

        session_values = (
            s["session"]
            .dropna()
            .astype(str)
            .unique()
        )

        subject_decision_rows.append({
            "subject": subject,
            "session": (
                session_values[0]
                if len(session_values)
                else ""
            ),
            "spatial_qc_status": status,
            "outlier_bundles": ",".join(
                outlier_bundles
            ),
            "n_outlier_bundles": len(
                outlier_bundles
            ),
        })
    subject_decisions = pd.DataFrame(
        subject_decision_rows
    )
    subject_decisions.to_csv(
        outdir / "spatial_qc_decisions.tsv",
        sep="\t",
        index=False,
    )
    status_counts = (
        subject_decisions[
            "spatial_qc_status"
        ]
        .value_counts()
        .to_dict()
    )
    report = {
        "policy": "spatial_qc",
        "completeness": {
            "required_tracts": list(tracts), "required_thresholds": thresholds,
            "missing_qc_result": "NOT_EVALUABLE",
            "non_calculable_measurement_or_reference": "NOT_EVALUABLE",
            "valid_empty": "anatomical_state_not_inferred_from_missing_qc_evidence",
        },
        "unification": "deferred_by_user",
        "status": (
            "not_evaluable"
            if status_counts.get("NOT_EVALUABLE", 0) > 0 else "warning"
            if status_counts.get("OUTLIER", 0) > 0
            else (
                "warning"
                if status_counts.get("WARNING", 0) > 0
                else "ok"
            )
        ),
        "summary": {
            "n_observations": len(subject_ids),
        "observation_unit": "subject/session",
        "n_subjects": len({subject for subject, session in subject_ids}),
            "n_rows": len(df),
            "n_metric_flags": len(outliers),
            "n_pass_subjects": int(
                status_counts.get("PASS", 0)
            ),
            "n_outlier_subjects": int(
                status_counts.get("OUTLIER", 0)
            ),
            "leave_one_out": True,
            "minimum_outlier_n": MIN_OUTLIER_N,
            "outlier_detection_enabled": (
                len(subject_ids) >= MIN_OUTLIER_N
            ),
            "tracts": list(tracts),
            "thresholds": list(
                thresholds
            ),
        },
        "manifest": manifest,
    }
    (
        outdir / "spatial_qc.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        ) + "\n"
    )
    print(
        json.dumps(
            report,
            indent=2,
        )
    )
