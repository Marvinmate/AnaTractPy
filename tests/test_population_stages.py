"""Test portable file snapshots, the split workflow contracts and deterministic batch reduction."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from anatractpy.population.cli import COMMANDS, main
from anatractpy.population.files import snapshot_verified
from anatractpy.population.stages import batch_files, batch_range, stage_inputs


class PopulationStageTests(unittest.TestCase):
    def test_external_snapshot_isolated_from_inplace_writes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, dest = root/'original', root/'stage'
            original = b'participant data'
            source.write_bytes(original)
            fingerprint = sha256(original).hexdigest()
            snapshot_verified(source,dest,fingerprint)
            with source.open('r+b') as stream:
                stream.write(b'new')
            self.assertEqual(dest.read_bytes(), original)
            self.assertNotEqual(source.stat().st_ino, dest.stat().st_ino)
            with self.assertRaisesRegex(ValueError, 'changed since inventory'):
                snapshot_verified(source,root/'stale',fingerprint)
            self.assertFalse((root/'stale').exists())

    def test_domain_manifest_is_unchanged_after_fa_substitution(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for key in ('fa','tck','density'):
                (root/key).write_bytes(key.encode())
            manifest = root/'input.json'
            row = dict(subject='synthetic', session='visit', cohort='fixture', bundle='bundle', count=1)
            for key in ('fa','tck','density'):
                row[key] = key
                row[key+'_sha256'] = sha256(key.encode()).hexdigest()
            manifest.write_text(json.dumps([row]))
            for kind in ('metrics','geometry'):
                stage_inputs(manifest,kind,root/(kind+'1'))
            (root/'fa').write_bytes(b'changed')
            row['fa_sha256'] = sha256(b'changed').hexdigest()
            manifest.write_text(json.dumps([row]))
            for kind in ('metrics','geometry'):
                stage_inputs(manifest,kind,root/(kind+'2'))
            self.assertEqual((root/'geometry1/rows.json').read_bytes(),(root/'geometry2/rows.json').read_bytes())
            self.assertNotEqual((root/'metrics1/rows.json').read_bytes(),(root/'metrics2/rows.json').read_bytes())
            self.assertEqual((root/'metrics1/000000/fa.nii.gz').read_bytes(),b'fa')

    def test_batches_are_order_independent_and_require_complete_identity(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            paths=[]
            for start,stop in ((0,2),(2,3)):
                path=root/str(start);path.mkdir()
                (path/'batch.json').write_text(json.dumps(dict(start=start,stop=stop,identity='fixture')))
                for i in range(start,stop):
                    (path/f'{i}.npy').touch()
                paths.append(path)
            members=batch_files(paths[::-1],3,'fixture','{}.npy')
            self.assertEqual([members[i].name for i in range(3)],['0.npy','1.npy','2.npy'])
            self.assertEqual(list(batch_range(3,2,8)),[2])
            for malformed in (paths[:1],paths+paths[:1]):
                with self.assertRaises(ValueError):
                    batch_files(malformed,3,'fixture','{}.npy')
            with self.assertRaisesRegex(ValueError,'Incompatible'):
                batch_files(paths,3,'different','{}.npy')

    def test_each_command_exposes_documented_help_and_version(self):
        import contextlib
        import io
        for name in COMMANDS:
            for flag, required in (('--help','--out'),('--version',name)):
                with self.subTest(command=name,flag=flag):
                    buffer=io.StringIO()
                    with contextlib.redirect_stdout(buffer),self.assertRaises(SystemExit) as status:
                        main([flag],name)
                    self.assertEqual(status.exception.code,0)
                    self.assertIn(required,buffer.getvalue())


class GeometricPassTests(unittest.TestCase):
    def test_distributed_search_reproduces_both_passes_in_canonical_order(self):
        import shutil
        from types import SimpleNamespace
        import nibabel as nib
        import numpy as np
        from test_population_fixture import build
        from anatractpy.population import stages
        if not shutil.which('tckmap'):
            self.skipTest('MRtrix3 tckmap required')
        with TemporaryDirectory() as tmp:
            root=Path(tmp); archive,ref,mask=build(root)
            stages.inventory_stage(SimpleNamespace(bundle=None,roots=[archive],records=None,execution=None,
                settings=root/'settings.json',reference=ref,mask=mask,previous=None,participants=None,
                out=root/'inventory',geometry=root/'geometry',metrics=None))
            args=dict(geometry=root/'geometry',reference=ref)
            batches=[]
            for start in (0,2):
                batch=root/f'prep{start}'
                stages.prepare(SimpleNamespace(**args,start=start,count=2,out=batch))
                batches.append(batch)
            prep=root/'master'
            stages.master(SimpleNamespace(**args,batches=batches[::-1],mask=mask,seed=71,out=prep))
            def matching(prefix,queries):
                paths=[]
                for start in (0,2):
                    path=root/f'{prefix}{start}'
                    stages.match(SimpleNamespace(prepared=prep,queries=queries,start=start,count=2,workers=2,out=path))
                    paths.append(path)
                return paths[::-1]
            first=matching('first',None)
            query=root/'queries'
            stages.geometric_queries(SimpleNamespace(prepared=prep,matches=first,out=query))
            second=matching('second',query)
            common=dict(prepared=prep,reference=ref,mask=mask,method='geometric',workers=1)
            with self.assertRaisesRegex(ValueError,'Incompatible population batch'):
                stages.normative(SimpleNamespace(**common,matches=first,queries=query,geometric_matches=first,out=root/'wrong'))
            serial,distributed=root/'local',root/'distributed'
            stages.normative(SimpleNamespace(**common,matches=first,out=serial))
            stages.normative(SimpleNamespace(**common,matches=first,queries=query,geometric_matches=second,out=distributed))
            for f in (serial/'geometric').iterdir():
                other=distributed/'geometric'/f.name
                if f.name.endswith('.nii.gz'):
                    a,b=nib.load(f),nib.load(other)
                    np.testing.assert_array_equal(a.affine,b.affine)
                    np.testing.assert_array_equal(a.dataobj,b.dataobj)
                else:
                    self.assertEqual(f.read_bytes(),other.read_bytes(),f.name)
            for f in ('qc.json','statistics.json','participants.tsv'):
                self.assertEqual((serial/f).read_bytes(),(distributed/f).read_bytes())
