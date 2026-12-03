"""Input-contract regressions for immutable publications, live products and longitudinal data."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import nibabel as nib
import numpy as np

from test_population_fixture import build, dump

from anatractpy.population import inventory


class PopulationInventory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        archive,ref,mask = build(self.root)
        self.args = SimpleNamespace(root=archive, records=None, settings=self.root/'settings.json',
                                    reference=ref, mask=mask, previous=None, execution=None, bundle=None, out=self.root/'result')
        self.ledger = archive/'pipeline_info/observation_execution.json'

    def result(self):
        inventory.run(self.args)
        return json.loads((self.args.out/'rows.json').read_text())

    def test_live_and_archived_use_same_population(self):
        archived = self.result()
        self.args.root = None
        self.args.records = self.root/'records.json'
        self.args.execution = self.ledger
        self.args.out = self.root/'live'
        self.args.previous = self.root/'result/provenance.json'
        live = self.result()
        fields = ('cohort','subject','session','bundle','count','tck_sha256','density_sha256')
        self.assertEqual([[r[k] for k in fields] for r in live], [[r[k] for k in fields] for r in archived])
        self.assertEqual([r['count'] for r in live], [6,8,10,12])

    def test_staged_archive_records_preserve_provenance_and_missing_observations(self):
        legacy = self.result()
        provenance = inventory.read(self.args.out/'provenance.json')
        archive = self.args.root
        rows = inventory.read(self.root/'records.json')
        records = self.root/'staged.json'
        dump(records, [dict(row, source_index=0) for row in rows])
        source = dict(source=str(archive), manifest=str(archive/'pipeline_info/analysis_manifest.json'),
                      runtime=str(archive/'pipeline_info/parameters.json'), execution=str(self.ledger), census=None)
        self.args.archive_sources = self.root/'sources.json'
        dump(self.args.archive_sources, [source])
        self.args.root = None
        self.args.records = records
        self.args.out = self.root/'explicit'
        self.assertEqual(legacy, self.result())
        self.assertEqual(provenance, inventory.read(self.args.out/'provenance.json'))
        dump(records, [dict(row, source_index=0) for row in rows if row['subject'] != 'sub-01'])
        with self.assertRaisesRegex(ValueError, 'Missing requested bundle'):
            self.result()

    def test_missing_ledger_member_or_grid_is_detected(self):
        rows = self.result()
        p = Path(rows[0]['density'])
        img = nib.load(p)
        transform = img.affine.copy()
        transform[0,3] += 1
        data = np.asarray(img.dataobj).copy()
        nib.save(nib.Nifti1Image(data,transform),p)
        with self.assertRaisesRegex(ValueError,'affine'):
            self.result()
        shutil.rmtree(self.args.root/'subjects'/rows[0]['subject'])
        with self.assertRaisesRegex(ValueError,'Missing requested bundle'):
            self.result()

    def test_identity_census_and_qc(self):
        rows = self.result()
        p = Path(rows[0]['qc'])
        q = inventory.read(p)
        q.update(status='error',errors=['failed observation'])
        dump(p,q)
        self.assertEqual(len(self.result()),3)
        self.assertIn('subject_qc_error',(self.args.out/'excluded.tsv').read_text())
        q['meta']['subject'] = 'sub-foreign'
        dump(p,q)
        with self.assertRaisesRegex(ValueError,'QC identity mismatch'):
            self.result()

    def test_cohort_isolation_and_repeat_visits(self):
        data = inventory.read(self.root/'records.json')
        self.args.root = None
        self.args.records = self.root/'records.json'
        self.args.execution = self.ledger
        data[0]['cohort'] = 'OtherStudy'
        dump(self.args.records,data)
        with self.assertRaisesRegex(ValueError,'Mixed cohorts'):
            self.result()
        data[0]['cohort'] = 'Fixture'
        additions = [dict(r, session='ses-second', qc=None) for r in data if r['subject']=='sub-01']
        dump(self.args.records,data+additions)
        ledger = inventory.read(self.ledger)
        ledger['observations'] += [dict(r,session='ses-second') for r in ledger['observations']
                                   if r['subject']=='sub-01' and r['branch']!='microstructure']
        dump(self.ledger,ledger)
        with self.assertRaisesRegex(ValueError,'Multiple eligible sessions'):
            self.result()
        dump(self.args.settings,dict(cohort_id='Fixture',session_label='baseline'))
        self.assertEqual(len(self.result()),4)

    def test_archived_stub_hash_and_incomplete_execution(self):
        info = self.args.root/'pipeline_info'
        p = info/'parameters.json'
        original = inventory.read(p)
        dump(p,dict(original,stub_run=True))
        with self.assertRaisesRegex(ValueError,'stub_run'):
            self.result()
        dump(p,original)
        data = inventory.read(self.ledger)
        data['observations'][0]['status']='FAILED'
        dump(self.ledger,data)
        with self.assertRaisesRegex(ValueError, 'Failed required'):
            self.result()
        p=info/'analysis_manifest.json'
        bad=inventory.read(p)
        bad['resource_provenance']['template_t1']['sha256']='bad'
        dump(p,bad)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.result()

    def test_only_verified_zero_retains_its_denominator(self):
        self.args.bundle='ATR'
        row=self.result()[0]
        Path(row['tck']).unlink()
        Path(row['density']).unlink()
        with self.assertRaisesRegex(ValueError,'zero native'):
            self.result()
        p=Path(row['bundle_inventory'])
        record=inventory.read(p)
        record['counts']['ATR']=0
        dump(p,record)
        self.assertEqual([r['count'] for r in self.result()],[0,8,10,12])

    def test_output_identity_rejects_changed_input_or_smaller_budget(self):
        self.result()
        self.args.previous=self.root/'result/provenance.json'
        self.args.out=self.root/'repeat'
        settings=inventory.read(self.args.settings)
        dump(self.args.settings,dict(settings,participant_label=['01','02']))
        with self.assertRaisesRegex(ValueError,'different construction'):
            self.result()
        self.assertFalse(self.args.out.exists())

    def test_missing_provenance_and_corrupt_header(self):
        row=self.result()[0]
        Path(row['tck']).write_bytes(b'incorrect format')
        with self.assertRaisesRegex(ValueError,'TCK magic'):
            self.result()
        self.ledger.unlink()
        with self.assertRaisesRegex(ValueError,'ledger'):
            self.result()

    def test_explicit_multi_archive_population_and_id_collision(self):
        first = self.args.root
        second = self.root/'other_archive'
        shutil.copytree(first,second)
        self.args.root = [first,second]
        with self.assertRaisesRegex(ValueError,'ID collision'):
            self.result()
        for root, label, ids in [(first,'siteA',{'sub-01','sub-02'}),(second,'siteB',{'sub-03','sub-04'})]:
            parameters = root/'pipeline_info/parameters.json'
            dump(parameters,dict(inventory.read(parameters),cohort_id=label))
            ledger = root/'pipeline_info/observation_execution.json'
            dump(ledger,dict(observations=[r for r in inventory.read(ledger)['observations'] if r['subject'] in ids]))
            for subject in (root/'subjects').iterdir():
                if subject.name not in ids:
                    shutil.rmtree(subject)
        rows = self.result()
        self.assertEqual([r['cohort'] for r in rows],['siteA','siteA','siteB','siteB'])
        self.assertEqual(len({r['subject'] for r in rows}),4)
