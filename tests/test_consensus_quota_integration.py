"""Exercise the real consensus and centroid stage boundaries on tiny fixtures."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from anatractpy import consensus
from anatractpy.population import products, stages, science, engine


class QuotaIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ref = self.root/'ref.nii.gz'
        nib.save(nib.Nifti1Image(np.ones((8,8,8), np.float32), np.eye(4)), self.ref)
        self.curves = np.array([[[1,1,1],[2,2,2]],[[3,3,3],[4,4,4]]],np.float32)

    def direct(self, scores):
        records, files = [], []
        for i, score in enumerate(scores):
            p = self.root/f'{i}.tck'
            science.save_tck(p, self.curves[:len(score)])
            files.append(p)
            records.append(f'sub-{i}|ses-1|THALtoBRAIN|{p}')
        n = len(scores)
        counts = {p:len(s) for p,s in zip(files,scores)}
        lookup = dict(zip(files,scores))
        def load_source(path, *a, **kw):
            return SimpleNamespace(streamlines=self.curves[:counts[Path(path)]], to_rasmm=lambda:None)
        def score(path,*a):
            return load_source(path), np.asarray(lookup[path],np.float64)
        out = self.root/'direct'
        args = SimpleNamespace(input=records,presence_maps=[self.ref]*n,loo_maps=[self.ref]*n,
            projected_tractograms=files,reference=self.ref,occurrence_map=self.ref,
            thresholds='0.50,0.75,0.90',seed=42,output_dir=out,streamed_tck_writer=science.save_tck)
        with patch.object(consensus,'load_presence_map',side_effect=lambda record,*a:(1,counts[record['tractogram']])), \
                patch.object(consensus,'load_tractogram',side_effect=load_source), \
                patch.object(consensus,'compute_geomean_scores',side_effect=score):
            consensus.cohort(args)
        report = out/'provenance/cohort_tractograms_summary.json'
        return out, report, files

    def test_direct_thresholds_and_actual_tck_counts(self):
        out, report, _ = self.direct([[.8,.6],[.7,.55]])
        data = json.loads(report.read_text())['bundles']['THALtoBRAIN']['thresholds']
        self.assertEqual(data['0.50']['balanced_streamlines_per_subject'],2)
        self.assertEqual(len(science.raw_tck(out/'tractograms'/data['0.50']['tractogram'],4)[1]),4)
        self.assertEqual(data['0.75']['reason'],'zero_global_balanced_quota')
        self.assertNotIn('tractogram',data['0.75'])
        self.assertEqual(len(list((out/'tractograms').glob('*.tck'))),1)

    def test_zero_quota_archived_geomean_and_centroid_stage(self):
        out, report, files = self.direct([[],[.4,.3],[.99,.98]])
        rows = [dict(subject=f'sub-{i}',session='ses-1',count=n,tck=str(p),tck_sha256=engine.digest(p))
                for i,(p,n) in enumerate(zip(files,(0,2,2)))]
        geomean = self.root/'geomean'
        with patch.object(products.subprocess,'run',side_effect=AssertionError('archive must not recompute')):
            quota = products.geomean(rows,self.ref,42,geomean,historical_report=report)
        self.assertEqual(quota,0)
        provenance = json.loads((geomean/'provenance.json').read_text())
        self.assertTrue(provenance['reused_from_archive'])
        with (geomean/'consensus_quota_diagnostics.tsv').open(newline='') as f:
            records = list(csv.DictReader(f,delimiter='\t'))
        self.assertEqual(len(records),9)
        self.assertEqual([r['quota_status'] for r in records[:3]],
            ['empty_input_tractogram','no_qualifying_streamlines','has_qualifying_streamlines'])
        for t in products.LEVELS:
            self.assertEqual(len(science.raw_tck(geomean/f'Consensus_Geomean_{t}.tck',0)[1]),0)
        geometry = self.root/'geometry'; geometry.mkdir()
        (geometry/'rows.json').write_text(json.dumps(rows))
        centroid = self.root/'centroid'
        stages.centroid(SimpleNamespace(geometry=geometry,geomean=geomean,out=centroid))
        status = json.loads((centroid/'status.json').read_text())
        self.assertEqual(status['reason'],'geomean_50_zero_balanced_quota')
        self.assertEqual(status['n_subjects'],3)
        self.assertEqual(np.load(centroid/'participant_family_counts.npy').shape,(3,0))
        for t in products.LEVELS:
            science.raw_tck(centroid/f'Consensus_Centroid_{t}.tck',0)

    def test_archive_positive_consensus_keeps_original_bytes(self):
        out, report, files = self.direct([[.99,.98],[.99,.98]])
        rows = [dict(subject=f'sub-{i}',session='ses-1',count=2,tck=str(p),tck_sha256=engine.digest(p))
                for i,p in enumerate(files)]
        geomean = self.root/'geomean'
        tracks = list((out/'tractograms').glob('*.tck'))
        with patch.object(products.subprocess,'run',side_effect=AssertionError('archive must not recompute')):
            quota = products.geomean(rows,self.ref,42,geomean,historical_report=report,historical_tracks=tracks)
        self.assertEqual(quota,2)
        for t in products.LEVELS:
            source = next(p for p in tracks if p.name.endswith(f'-{t/100:.2f}.tck'))
            self.assertEqual(source.read_bytes(), (geomean/f'Consensus_Geomean_{t}.tck').read_bytes())


if __name__ == '__main__':
    unittest.main()
