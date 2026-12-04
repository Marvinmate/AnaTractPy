"""Diagnostics for the historical equal-quota consensus; no selection changes."""
import csv
import json
from pathlib import Path


def _identity(key):
    subject, session = json.loads(key)
    return subject, session


def annotate_and_write(report, destination, *, bundle_name=None):
    """Annotate existing reports (including legacy reports) and export a long TSV.

    Status describes eligibility for this threshold, not overall subject QC.
    A valid zero count is retained in the census, never automatically excluded.
    """
    with Path(destination).open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(('subject', 'session', 'bundle', 'threshold', 'total_streamlines',
                         'qualifying_streamlines', 'percentage_qualifying', 'quota_status'))
        bundles = report['bundles']
        if bundle_name is not None:
            bundles = {bundle_name: bundles[bundle_name]}
        for name, bundle in sorted(bundles.items()):
            if bundle.get('status') == 'skipped' and bundle.get('reason') == 'fewer_than_2_subjects':
                continue  # No scores were calculated; do not invent zero counts.
            totals = bundle['input_streamlines_per_subject']
            if len(totals) != bundle['n_subjects'] or not totals:
                raise ValueError(f'{name}: inconsistent consensus observation census')
            for label, entry in sorted(bundle['thresholds'].items(), key=lambda item: float(item[0])):
                counts = entry['qualifying_per_subject']
                if set(counts) != set(totals) or any(
                    type(totals[k]) is not int or type(v) is not int or not 0 <= v <= totals[k]
                    for k, v in counts.items()
                ):
                    raise ValueError(f'{name}/{label}: invalid qualifying observation counts')
                quota = min(counts.values())
                expected = 'completed' if quota else 'skipped'
                if (entry['balanced_streamlines_per_subject'] != quota or entry['status'] != expected
                        or entry['final_streamline_count'] != quota * len(totals)):
                    raise ValueError(f'{name}/{label}: inconsistent balanced quota')
                empty = sum(totals[k] == 0 for k in counts)
                nonempty_zero = sum(totals[k] > 0 and counts[k] == 0 for k in counts)
                entry['n_empty_input_observations'] = empty
                entry['n_nonempty_without_qualifying'] = nonempty_zero
                entry['n_observations_without_qualifying'] = empty + nonempty_zero
                if quota == 0:
                    entry['reason'] = 'zero_global_balanced_quota'
                for key in sorted(totals, key=_identity):
                    subject, session = _identity(key)
                    total, qualifying = totals[key], counts[key]
                    state = ('empty_input_tractogram' if total == 0 else
                             'no_qualifying_streamlines' if qualifying == 0 else 'has_qualifying_streamlines')
                    writer.writerow((subject, session, name, label, total, qualifying,
                                     format(100 * qualifying / total, '.10g') if total else 'NA', state))


def centroid_report(n_observations, quota, n_families, counts):
    """Distinguish a missing Geomean50 quota from empty threshold products."""
    if quota < 0 or n_families < 0 or any(not 0 <= n <= n_families for n in counts.values()):
        raise ValueError('Invalid centroid quota or family counts')
    if quota == 0 and n_families:
        raise ValueError('Families cannot be discovered with zero input quota')
    reason = ('geomean_50_zero_balanced_quota' if quota == 0 else
              'no_discovered_families' if n_families == 0 else None)
    report = dict(status='skipped' if reason else 'completed', reason=reason,
                  n_subjects=n_observations, geomean_50_quota=quota,
                  n_discovered_families=n_families, thresholds={})
    for label, count in counts.items():
        report['thresholds'][str(label)] = dict(
            status='completed' if count else 'skipped', final_streamline_count=count,
            reason=None if count else reason or 'no_family_meets_threshold')
    return report
