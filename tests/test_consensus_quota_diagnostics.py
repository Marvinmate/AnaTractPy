"""Historical quota diagnostics, independent of imaging libraries."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from anatractpy.consensus_diagnostics import annotate_and_write, centroid_report


def make_report(totals, thresholds):
    ids = [json.dumps([f'sub-{i:04}', 'ses-1'], separators=(',', ':')) for i in range(len(totals))]
    entries = {}
    for label, counts in thresholds.items():
        quota = min(counts)
        entries[label] = dict(status='completed' if quota else 'skipped',
                              qualifying_per_subject=dict(zip(ids, counts)),
                              balanced_streamlines_per_subject=quota,
                              final_streamline_count=quota*len(ids))
    return dict(bundles={'THALtoBRAIN': dict(status='completed', n_subjects=len(totals),
                input_streamlines_per_subject=dict(zip(ids, totals)), thresholds=entries)})


class QuotaDiagnosticsTests(unittest.TestCase):
    def export(self, totals, thresholds):
        report = make_report(totals, thresholds)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'qc.tsv'
            annotate_and_write(report, path)
            with path.open(newline='') as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
        return report['bundles']['THALtoBRAIN']['thresholds'], rows

    def test_positive_quota_unchanged(self):
        entries, rows = self.export([5, 8], {'0.50': [3, 2]})
        self.assertEqual(entries['0.50']['balanced_streamlines_per_subject'], 2)
        self.assertEqual(entries['0.50']['final_streamline_count'], 4)
        self.assertEqual(rows[0]['percentage_qualifying'], '60')
        self.assertEqual(rows[1]['quota_status'], 'has_qualifying_streamlines')

    def test_empty_input_distinct_from_zero_eligible(self):
        entries, rows = self.export([0, 8, 2], {'0.50': [0, 0, 2]})
        self.assertEqual([r['quota_status'] for r in rows], [
            'empty_input_tractogram', 'no_qualifying_streamlines', 'has_qualifying_streamlines'])
        self.assertEqual([r['percentage_qualifying'] for r in rows], ['NA','0','100'])
        self.assertEqual(entries['0.50']['n_empty_input_observations'], 1)
        self.assertEqual(entries['0.50']['n_nonempty_without_qualifying'], 1)
        self.assertEqual(entries['0.50']['reason'], 'zero_global_balanced_quota')

    def test_all_scores_below_threshold(self):
        entries, rows = self.export([3, 4], {'0.90': [0, 0]})
        self.assertEqual(entries['0.90']['status'], 'skipped')
        self.assertEqual(entries['0.90']['n_observations_without_qualifying'], 2)
        self.assertEqual(len(rows), 2)

    def test_positive_50_and_zero_75_independent(self):
        entries, rows = self.export([3, 4], {'0.50': [2, 3], '0.75': [0, 1], '0.90': [0, 0]})
        self.assertEqual([entries[t]['final_streamline_count'] for t in ('0.50','0.75','0.90')], [4,0,0])
        self.assertEqual(len(rows), 6)

    def test_large_population_no_exclusion(self):
        n = 2813
        entries, rows = self.export([10]*n, {'0.50': [5]*(n-1)+[0], '0.75': [2]*(n-1)+[0], '0.90': [1]*(n-1)+[0]})
        self.assertEqual(len(rows), 3*n)
        self.assertEqual(len({r['subject'] for r in rows}), n)
        for entry in entries.values():
            self.assertEqual(entry['n_observations_without_qualifying'], 1)
            self.assertEqual(entry['balanced_streamlines_per_subject'], 0)

    def test_invalid_census_rejected(self):
        report = make_report([2, 3], {'0.50': [1, 1]})
        entry = report['bundles']['THALtoBRAIN']['thresholds']['0.50']
        entry['qualifying_per_subject'].pop(next(iter(entry['qualifying_per_subject'])))
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'invalid qualifying'):
            annotate_and_write(report, Path(tmp)/'qc.tsv')

    def test_centroid_dependency_and_empty_threshold(self):
        report = centroid_report(3, 0, 0, {50:0, 75:0, 90:0})
        self.assertEqual(report['reason'], 'geomean_50_zero_balanced_quota')
        self.assertEqual(report['thresholds']['50']['status'], 'skipped')
        report = centroid_report(3, 2, 4, {50:2, 75:1, 90:0})
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(report['thresholds']['90']['reason'], 'no_family_meets_threshold')
        self.assertEqual(centroid_report(3, 1, 0, {50:0})['reason'], 'no_discovered_families')

    def test_fewer_than_two_has_no_fabricated_counts(self):
        report = dict(bundles={'THALtoBRAIN':dict(status='skipped', reason='fewer_than_2_subjects', n_subjects=1)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'qc.tsv'
            annotate_and_write(report, path)
            self.assertEqual(len(path.read_text().splitlines()), 1)


if __name__ == '__main__':
    unittest.main()
