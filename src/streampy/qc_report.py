"""NeuroLines qc report operations."""
from __future__ import annotations

import math
import json
import shutil
from pathlib import Path
import pandas as pd
from .io import write_multiqc_table


WARNING_DEFICIT = 0.40


REVIEW_DEFICIT = 0.50


BUNDLES = (
    "ATR",
    "ITR",
    "PTR",
    "STR",
    "OTHER",
)


STREAMLINE_COLUMNS = {
    "ATR": "streamlines_ATR",
    "ITR": "streamlines_ITR",
    "PTR": "streamlines_PTR",
    "STR": "streamlines_STR",
    "OTHER": "streamlines_OTHER",
}


def read_tsv(path):
    return pd.read_csv(path, sep="\t")


def compare_policies(spatial, rendered, keys, spatial_status, html_status):
    """Compare recorded decisions without selecting or recomputing an authority.

    OUTLIER and REVIEW remain different labels. The concern comparison only
    contrasts PASS versus a flagged observation, never conflating unavailable
    decisions with agreement.
    """
    frames = []
    for frame, column, policy in ((spatial, spatial_status, 'spatial_qc'),
                                  (rendered, html_status, 'html_qc')):
        frame = frame.copy()
        if 'session' not in frame:
            frame['session'] = ''
        frame['session'] = frame['session'].fillna('')
        if frame.duplicated(keys).any():
            raise ValueError(f'Duplicate observation in {policy} decisions')
        frames.append(frame[keys + [column]].rename(columns={column: policy}))
    result = frames[0].merge(frames[1], on=keys, how='outer', validate='one_to_one')
    result[['spatial_qc', 'html_qc']] = result[['spatial_qc', 'html_qc']].fillna('MISSING')
    calculable = {'PASS', 'OUTLIER', 'REVIEW', 'WARNING'}
    result['comparison'] = [
        ('NOT_EVALUABLE' if a not in calculable or b not in calculable else
         'SAME_LABEL' if a == b else 'DIFFERENT_LABEL')
        for a, b in zip(result.spatial_qc, result.html_qc)
    ]
    result['concern_comparison'] = [
        ('NOT_EVALUABLE' if a not in calculable or b not in calculable else
         'AGREE' if (a == 'PASS') == (b == 'PASS') else 'DIVERGE')
        for a, b in zip(result.spatial_qc, result.html_qc)
    ]
    return result.sort_values(keys).reset_index(drop=True)


def find_figures(
    cohort_root=None,
    connectivity_dir=None,
    connectograms_dir=None,
):
    roots = []

    if connectivity_dir:
        roots.append(Path(connectivity_dir))

    if connectograms_dir:
        roots.append(Path(connectograms_dir))

    if cohort_root:
        roots.append(Path(cohort_root))

    figures = []
    seen = set()

    for root in roots:
        if not root.exists():
            continue

        for figure_path in sorted(root.rglob("*")):
            if not figure_path.is_file():
                continue

            if figure_path.suffix.lower() not in {
                ".png",
                ".jpg",
                ".jpeg",
            }:
                continue

            resolved = str(figure_path.resolve())

            if resolved in seen:
                continue

            seen.add(resolved)
            figures.append(figure_path)

    return figures


def build_contract(subjects, spatial):
    """Keep legacy html_qc rules; identify independent input observations."""
    subjects, spatial = subjects.copy(), spatial.copy()
    identities = {}
    for frame in (subjects, spatial):
        if 'session' not in frame:
            frame['session'] = ''
        frame['session'] = frame['session'].fillna('').astype(str)
        keys = []
        for subject, session in frame[['subject', 'session']].itertuples(index=False, name=None):
            key = json.dumps([str(subject), session], separators=(',', ':'))
            identities[key] = (str(subject), session)
            keys.append(key)
        frame['subject'] = keys
    if subjects['subject'].duplicated().any():
        raise ValueError('Duplicate subject/session observation in quantitative QC input')
    if spatial.duplicated(['subject', 'tract', 'threshold']).any():
        raise ValueError('Duplicate observation/tract/threshold in spatial QC input')
    results = _build_contract_by_observation(subjects, spatial)
    for frame in results:
        keys = frame['subject'].tolist()
        frame['observation_id'] = keys
        frame['session'] = [identities[key][1] for key in keys]
        frame['subject'] = [identities[key][0] for key in keys]
    return results


def _build_contract_by_observation(
    subjects: pd.DataFrame,
    spatial: pd.DataFrame,
):
    subject_ids = sorted(
        subjects["subject"]
        .dropna()
        .astype(str)
        .unique()
    )

    streamline_medians = {}

    for tract, column in STREAMLINE_COLUMNS.items():
        streamline_medians[tract] = float(
            pd.to_numeric(
                subjects.get(column, pd.Series(dtype=float)),
                errors="coerce",
            ).median()
        )

    event_rows = []

    for (
        tract,
        threshold,
    ), group in spatial.groupby(
        ["tract", "threshold"],
        sort=True,
    ):
        tract = str(tract)

        if tract not in BUNDLES:
            continue

        dice_values = pd.to_numeric(
            group["dice"],
            errors="coerce",
        )

        ref_values = pd.to_numeric(
            group["reference_coverage"],
            errors="coerce",
        )

        dice_median = float(
            dice_values.median()
        )

        ref_median = float(
            ref_values.median()
        )


        for _, row in group.iterrows():
            subject = str(row["subject"])

            dice = float(row["dice"])
            ref = float(
                row["reference_coverage"]
            )

            evaluable = all(math.isfinite(v) for v in (dice, ref, dice_median, ref_median)) and dice_median > 0 and ref_median > 0
            dice_deficit = (dice_median - dice) / dice_median if evaluable else float('nan')
            ref_deficit = (ref_median - ref) / ref_median if evaluable else float('nan')

            if not evaluable:
                spatial_status = "NOT_EVALUABLE"
            elif (
                dice_deficit >= REVIEW_DEFICIT
                and ref_deficit >= REVIEW_DEFICIT
            ):
                spatial_status = "REVIEW"

            elif (
                dice_deficit >= WARNING_DEFICIT
                and ref_deficit >= WARNING_DEFICIT
            ):
                spatial_status = "WARNING"

            else:
                spatial_status = "PASS"

            srow = subjects[
                subjects["subject"]
                .astype(str)
                .eq(subject)
            ]

            if len(srow) > 1:
                raise ValueError(f'Duplicate observation for HTML QC: {subject}')

            streamline_column = (
                STREAMLINE_COLUMNS[tract]
            )

            streamline_value = float(srow.iloc[0].get(streamline_column, float('nan'))) if not srow.empty else float('nan')

            streamline_median = float(
                streamline_medians[tract]
            )

            quantitative_evaluable = math.isfinite(streamline_value) and math.isfinite(streamline_median) and streamline_median > 0
            streamline_deficit = (streamline_median - streamline_value) / streamline_median if quantitative_evaluable else float('nan')
            if not quantitative_evaluable:
                spatial_status = 'NOT_EVALUABLE' 

            quantitative_support = (
                streamline_deficit
                >= REVIEW_DEFICIT
            )

            concordant_review = (
                spatial_status == "REVIEW"
                and quantitative_support
            )

            event_rows.append({
                "subject": subject,
                "tract": tract,
                "threshold": float(threshold),

                "dice": dice,
                "dice_cohort_median":
                    dice_median,
                "dice_deficit_pct":
                    100.0 * dice_deficit,

                "reference_coverage":
                    ref,
                "reference_coverage_cohort_median":
                    ref_median,
                "reference_coverage_deficit_pct":
                    100.0 * ref_deficit,

                "streamlines":
                    streamline_value,
                "streamline_cohort_median":
                    streamline_median,
                "streamline_deficit_pct":
                    100.0 * streamline_deficit,

                "spatial_status":
                    spatial_status,
                "quantitative_support":
                    quantitative_support,
                "concordant_review":
                    concordant_review,
            })

    event_columns = ['subject', 'tract', 'threshold', 'dice', 'dice_cohort_median', 'dice_deficit_pct',
                     'reference_coverage', 'reference_coverage_cohort_median', 'reference_coverage_deficit_pct',
                     'streamlines', 'streamline_cohort_median', 'streamline_deficit_pct',
                     'spatial_status', 'quantitative_support', 'concordant_review']
    events = pd.DataFrame(event_rows) if event_rows else pd.DataFrame(columns=event_columns)

    bundle_rows = []
    # Thresholds are supplied by the spatial policy; do not impose new defaults.
    expected_thresholds = set(events['threshold'])

    for (
        subject,
        tract,
    ), group in events.groupby(
        ["subject", "tract"],
        sort=True,
    ):
        concordant = group[
            group["concordant_review"]
        ]

        spatial_review = group[
            group["spatial_status"].eq("REVIEW")
        ]

        spatial_warning = group[
            group["spatial_status"].eq("WARNING")
        ]

        incomplete = set(group['threshold']) != expected_thresholds
        if incomplete or group['spatial_status'].eq('NOT_EVALUABLE').any():
            status = 'NOT_EVALUABLE'
        elif not concordant.empty:
            status = "REVIEW"

        elif (
            not spatial_review.empty
            or not spatial_warning.empty
        ):
            status = "WARNING"

        else:
            status = "PASS"

        bundle_rows.append({
            "subject": subject,
            "tract": tract,
            "status": status,
            "n_concordant_review_thresholds":
                len(concordant),
            'reason': ('missing_qc_result' if incomplete else
                       'non_calculable_measurement_or_reference' if status == 'NOT_EVALUABLE' else ''),
        })

    present = {(row['subject'], row['tract']) for row in bundle_rows}
    for subject in subject_ids:
        for tract in BUNDLES:
            if (subject, tract) not in present:
                # No QC measurement does not establish anatomical VALID_EMPTY.
                bundle_rows.append({'subject': subject, 'tract': tract,
                                    'status': 'NOT_EVALUABLE', 'n_concordant_review_thresholds': 0,
                                    'reason': 'missing_qc_result'})

    bundle_qc = pd.DataFrame(bundle_rows, columns=['subject', 'tract', 'status', 'n_concordant_review_thresholds', 'reason'])

    subject_rows = []

    for subject in subject_ids:
        group = bundle_qc[
            bundle_qc["subject"].eq(subject)
        ]

        review_bundles = sorted(
            group.loc[
                group["status"].eq("REVIEW"),
                "tract",
            ].tolist()
        )

        warning_bundles = sorted(
            group.loc[
                group["status"].eq("WARNING"),
                "tract",
            ].tolist()
        )

        if group.empty or group['status'].eq('NOT_EVALUABLE').any():
            final_qc = 'NOT_EVALUABLE'
        elif len(review_bundles) >= 2:
            final_qc = "REVIEW"

        elif (
            len(review_bundles) == 1
            or len(warning_bundles) >= 1
        ):
            final_qc = "WARNING"

        else:
            final_qc = "PASS"

        subject_rows.append({
            "subject": subject,
            "final_qc": final_qc,
            "n_review_bundles":
                len(review_bundles),
            "review_bundles":
                ",".join(review_bundles),
            "n_warning_bundles":
                len(warning_bundles),
            "warning_bundles":
                ",".join(warning_bundles),
        })

    subject_qc = pd.DataFrame(subject_rows, columns=['subject', 'final_qc', 'n_review_bundles', 'review_bundles', 'n_warning_bundles', 'warning_bundles'])

    review_subjects = set(
        subject_qc.loc[
            subject_qc["final_qc"].eq("REVIEW"),
            "subject",
        ]
    )

    review_details = events[
        events["subject"].isin(
            review_subjects
        )
        &
        events["concordant_review"]
    ].copy()

    return (
        events,
        bundle_qc,
        subject_qc,
        review_details,
    )


def summarize_distribution(values):
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "n": len(numeric), "median": numeric.median(),
        "q1": numeric.quantile(0.25), "q3": numeric.quantile(0.75),
        "minimum": numeric.min(), "maximum": numeric.max(),
    }


def report(args):
    subjects = read_tsv(args.cohort_subjects_tsv)
    metrics = read_tsv(args.cohort_metrics_tsv)
    spatial = read_tsv(args.spatial_subjects_tsv)
    events, bundle_qc, subject_qc, review_details = build_contract(subjects, spatial)
    policy_dir = Path(args.output).parent
    policy_dir.mkdir(parents=True, exist_ok=True)
    custom_dir = args.custom_content_dir or policy_dir / "multiqc_custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    comparisons = {}
    for input_path, decisions, keys, spatial_column, html_column, name in (
        (args.spatial_decisions_tsv, subject_qc, ['subject', 'session'],
         'spatial_qc_status', 'final_qc', 'observations'),
        (args.spatial_bundles_tsv, bundle_qc, ['subject', 'session', 'tract'],
         'status', 'status', 'bundles'),
    ):
        if input_path:
            comparison = compare_policies(
                read_tsv(input_path), decisions, keys, spatial_column, html_column
            )
            comparison.to_csv(policy_dir / f'qc_policy_comparison_{name}.tsv',
                              sep='\t', index=False)
            comparisons[name] = comparison
    subject_qc.assign(policy='html_qc').to_csv(
        policy_dir / 'html_qc_decisions.tsv', sep='\t', index=False
    )
    bundle_qc.assign(policy='html_qc').to_csv(
        policy_dir / 'html_qc_bundles.tsv', sep='\t', index=False
    )
    (policy_dir / 'html_qc_policy.json').write_text(json.dumps({
        'policy': 'html_qc', 'unification': 'deferred_by_user',
        'warning_deficit': WARNING_DEFICIT, 'review_deficit': REVIEW_DEFICIT,
        'non_evaluable_status': 'NOT_EVALUABLE',
        'completeness': {
            'required_bundles': list(BUNDLES),
            'threshold_source': 'thresholds supplied in spatial measurements',
            'missing_qc_result': 'NOT_EVALUABLE',
            'non_calculable_measurement_or_reference': 'NOT_EVALUABLE',
            'valid_empty': 'anatomical_state_not_inferred_from_missing_qc_evidence',
        },
        'distinct_from': 'spatial_qc',
        'description': 'Both spatial metrics plus quantitative support; subject combination unchanged for evaluable inputs.'
    }, indent=2) + '\n')
    write_multiqc_table(custom_dir, 'neurolines_subject_qc',
                        'HTML QC decisions by observation', subject_qc)
    write_multiqc_table(custom_dir, 'neurolines_bundle_qc',
                        'HTML QC decisions by bundle', bundle_qc)
    for name, comparison in comparisons.items():
        write_multiqc_table(custom_dir, f'neurolines_policy_{name}',
                            f'Spatial versus HTML QC policy: {name}', comparison)
    if not comparisons:
        write_multiqc_table(custom_dir, 'neurolines_policy_unavailable',
                            'QC policy comparison',
                            pd.DataFrame([{'status': 'Spatial policy decisions were not supplied'}]))
    counts = subject_qc['final_qc'].value_counts()
    count_table = pd.DataFrame([
        {'status': status, 'observations': int(counts.get(status, 0))}
        for status in ('PASS', 'WARNING', 'REVIEW', 'NOT_EVALUABLE')
    ])
    write_multiqc_table(custom_dir, 'neurolines_qc_counts',
                        'QC status counts', count_table)
    tract_cols = [*STREAMLINE_COLUMNS.values(), 'global_streamline_count']
    tract_summary = pd.DataFrame([
        {'metric': column, **summarize_distribution(subjects[column])}
        for column in tract_cols
    ])
    write_multiqc_table(custom_dir, 'neurolines_tract_summary',
                        'Tractography summary', tract_summary)
    micro = metrics.loc[
        metrics['scope'].astype(str).eq('subject') &
        metrics['metric'].astype(str).str.match(r'global_(FA|MD|RD|AD)_')
    ].copy()
    micro = micro[[column for column in
                   ('metric', 'n', 'median', 'mad', 'q1', 'q3', 'minimum', 'maximum')
                   if column in micro.columns]]
    write_multiqc_table(custom_dir, 'neurolines_microstructure',
                        'Microstructure summary', micro)
    spatial_rows = []
    for (tract, threshold), group in spatial.groupby(['tract', 'threshold'], sort=True):
        for metric in ('dice', 'reference_coverage'):
            spatial_rows.append({'tract': tract, 'threshold': threshold,
                                 'metric': metric,
                                 **summarize_distribution(group[metric])})
    write_multiqc_table(custom_dir, 'neurolines_spatial_summary',
                        'Spatial QC summary', pd.DataFrame(spatial_rows))
    review_rows = review_details.merge(
        subject_qc[['observation_id', 'n_review_bundles', 'review_bundles']],
        on='observation_id', how='left', validate='many_to_one'
    )
    review_rows = review_rows[[
        'subject', 'session', 'tract', 'threshold', 'dice', 'dice_cohort_median',
        'dice_deficit_pct', 'reference_coverage',
        'reference_coverage_cohort_median', 'reference_coverage_deficit_pct',
        'streamlines', 'streamline_cohort_median', 'streamline_deficit_pct',
        'n_review_bundles', 'review_bundles',
    ]]
    write_multiqc_table(custom_dir, 'neurolines_review_details',
                        'Observations requiring review', review_rows)
    warnings = subject_qc.loc[subject_qc['final_qc'].eq('WARNING'),
                              ['subject', 'session', 'review_bundles', 'warning_bundles']]
    write_multiqc_table(custom_dir, 'neurolines_warnings',
                        'Observations with warnings', warnings)
    output_path = Path(args.output).resolve()
    cohort_root = output_path.parent.parent
    connectivity_dir = Path(args.connectivity_dir) if args.connectivity_dir else cohort_root / 'connectivity'
    connectograms_dir = Path(args.connectograms_dir) if args.connectograms_dir else cohort_root / 'connectograms'
    figure_paths = find_figures(connectivity_dir=connectivity_dir,
                                connectograms_dir=connectograms_dir)
    for index, figure in enumerate(figure_paths):
        target = custom_dir / f'neurolines_figure_{index:04d}_{figure.stem}_mqc{figure.suffix.lower()}'
        shutil.copy2(figure, target)
    print(f'PASS: HTML QC policy and MultiQC inputs written to {policy_dir}')
    print(subject_qc['final_qc'].value_counts().reindex(
        ['PASS', 'WARNING', 'REVIEW', 'NOT_EVALUABLE'], fill_value=0).to_string())
