"""Independent tests of the optional Population Mean scientific core."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import nibabel as nib
import numpy as np
from dipy.segment.fss import FastStreamlineSearch
from dipy.tracking.streamline import set_number_of_points

from anatractpy.population import engine, science, stages
from types import SimpleNamespace


def prepare_case(args):
    rows = engine.read_manifest(args.manifest,args.bundle,args.cohort)
    root = args.out.parent/'prepared_batches'
    root.mkdir()
    reference = nib.load(args.reference)
    science.load_matcher(science.matcher_path())
    batches = {}
    for i, row in enumerate(rows):
        batches[i] = root/f'{i:06d}'
        engine.prepare_geometry(row,reference,batches[i])
    engine.prepare_master(args,batches)
    (args.out/'construction.json').write_text('{"test":"fixture"}')


def normative_case(args):
    batch = args.out.parent/'matches'
    stages.match(SimpleNamespace(prepared=args.prepared,start=0,count=100,workers=args.workers,out=batch))
    count = len(science.Population(args.prepared).rows)
    args.matches = stages.batch_files([batch],count,stages.digest(args.prepared/'construction.json'),'{:06d}.npz')
    engine.normative(args)


class TestMatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        science.load_matcher(science.matcher_path())

    def test_inclusive_endpoints_exclusive_mdf_both_orientations(self):
        x = np.column_stack([np.linspace(0, 30, 24), np.zeros((24, 2))]).astype('f4')
        end, translated = x.copy(), x.copy()
        end[-1, 1] = 6
        translated[:, 1] = 4
        with science.Tree(x[None]) as tree:
            self.assertEqual(tree.query(end[None], 4, 6)[0].tolist(), [0])
            self.assertEqual(tree.query(end[None], 4, 5.99)[0].tolist(), [-1])
            self.assertEqual(tree.query(translated[None], 4, 6)[0].tolist(), [-1])
            self.assertTrue(tree.query(x[::-1][None], 4, 6)[2][0])
        with science.Tree(np.empty((0,24,3),'f4')) as tree:
            self.assertEqual(tree.query(x[None], 4, 6)[0].tolist(), [-1])

    def test_against_dipy_fss_and_exhaustive_mdf(self):
        rng = np.random.default_rng(20261127)
        originals = []
        for _ in range(72):
            t = np.linspace(0,1,11)
            p = np.column_stack([t*25,np.sin(t*np.pi)*4,t*0])
            originals.append((p + rng.normal(0,1,p.shape) + rng.uniform(-4,4,(1,3))).astype('f4'))
        curves = np.stack(set_number_of_points(originals, nb_points=24)).astype('f4')
        raw_queries = [p[::-1].copy() for p in originals[:32]] + [p + np.array([0,4.1,-2],'f4') for p in originals[-20:]]
        query = np.stack(set_number_of_points(raw_queries, nb_points=24)).astype('f4')
        criterion = 4.
        candidates = FastStreamlineSearch(originals,max_radius=criterion,nb_mpts=6).radius_search(raw_queries,criterion)
        for cap in (1.,3.,6.):
            with science.Tree(curves) as tree:
                _,d,_ = tree.query(query,criterion,cap)
            fss = np.full(len(query),np.inf)
            target = curves[candidates.col][:,[0,-1]].copy()
            reverse = np.signbit(candidates.data)
            target[reverse] = target[reverse,::-1]
            valid = np.linalg.norm(target-query[candidates.row][:,[0,-1]],axis=-1).max(axis=1)<=cap
            np.minimum.at(fss,candidates.row[valid],abs(candidates.data[valid]))
            brute = []
            for q in query:
                pairs = np.linalg.norm(np.concatenate([curves,curves[:,::-1]])-q,axis=-1)
                allowed = (pairs[:,[0,-1]].max(axis=1)<=cap) & (pairs.mean(axis=1)<criterion)
                brute.append(pairs[allowed].mean(axis=1).min(initial=np.inf))
            np.testing.assert_allclose(d,fss,atol=4e-5,rtol=0)
            np.testing.assert_allclose(d,brute,atol=4e-5,rtol=0)

    def test_corrupt_payload_and_distinct_decimal_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad=Path(tmp)/'bad.tck'
            science.save_tck(bad,[np.zeros((2,3),'f4')])
            bad.write_bytes(bad.read_bytes()[:-12])
            with self.assertRaisesRegex(ValueError,'end-of-file'):
                science.raw_tck(bad)
        self.assertEqual(engine.threshold_table('0.70,0.701',100), [('0.7',70),('0.701',71)])


class TestFullMethod(unittest.TestCase):
    def test_all_zero_subdivision_retains_denominator(self):
        if not shutil.which('tckmap'):
            self.skipTest('MRtrix3 required')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root/'ref.nii.gz'
            nib.save(nib.Nifti1Image(np.ones((7,7,7),np.float32),np.eye(4)),ref)
            manifest = root/'rows.json'
            manifest.write_text(json.dumps([dict(subject=f'sub-{i}',session='ses-1',cohort='test',
                bundle='OTHER',count=0,density=None,tck=None) for i in range(3)]))
            prepared = root/'prepared'
            prepare_case(argparse.Namespace(out=prepared,reference=ref,mask=ref,manifest=manifest,
                                              bundle='OTHER',seed=1,cohort='test'))
            norm = root/'norm'
            normative_case(argparse.Namespace(out=norm,prepared=prepared,reference=ref,mask=ref,method='both',
                                                mdf=4.,endpoint=6.,workers=1,thresholds='0.5,0.75,0.9'))
            for v in ('stratified','geometric'):
                self.assertEqual(np.load(norm/v/'presence.npy').shape,(3,0))
                science.raw_tck(norm/v/'master.tck',expected=0)
                self.assertFalse(np.any(nib.load(norm/v/'master_density.nii.gz').dataobj))
            self.assertIn('no estimable geometry',json.loads((norm/'qc.json').read_text())['geometry_status'])

    def test_synthetic_normative_and_bootstrap_quota_selection(self):
        if not shutil.which('tckmap'):
            self.skipTest('MRtrix3 required')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=np.ones((36,28,22),np.float32)
            ref=root/'ref.nii.gz'
            nib.save(nib.Nifti1Image(data,np.eye(4)),ref)
            records=[]
            for i,count in enumerate([0,9,23,11,18]):
                subject=f'sub-{i}'
                paths={'tck':None,'density':None}
                if count:
                    tck=root/f'{subject}.tck'
                    density=root/f'{subject}.nii.gz'
                    curves=[]
                    for j in range(count):
                        t=np.linspace(0,1,7+j%3)
                        curves.append(np.array([4+t*20,4+9*(j%2)+i*.35+np.sin(t*3),5+t*(j%3)],np.float32).T)
                    science.save_tck(tck,curves)
                    nib.save(nib.Nifti1Image(data,np.eye(4)),density)
                    paths={'tck':str(tck),'density':str(density)}
                records.append({'subject':subject,'session':'ses-a','cohort':'trial','bundle':'ATR','count':count,**paths})
            manifest=root/'rows.json'
            manifest.write_text(json.dumps(records[::-1]))
            a=argparse.Namespace(out=root/'prepared',reference=ref,mask=ref,manifest=manifest,bundle='ATR',seed=74,cohort='trial')
            prepare_case(a)
            pop=science.Population(a.out)
            keys=np.concatenate([science.strata(pop.points(i),np.load(lengths)) for i,(_,lengths) in enumerate(pop.geometry)])
            ties=np.random.default_rng(pop.seed).permutation(len(keys))
            order=np.lexsort((ties,keys))
            np.testing.assert_array_equal(pop.ordered,order)
            owners=np.searchsorted(pop.start,order,side='right')-1
            for w in [np.ones(5,int),np.array([2,0,1,2,0]),np.array([5,0,0,0,0])]:
                target=round(np.dot(w,pop.n)/w.sum())
                counts=w[owners].cumsum()
                ranks=(np.arange(target)+np.random.default_rng(44).random())*(counts[-1]/target) if target else []
                expected=order[np.searchsorted(counts,ranks,side='right')]
                draw=pop.select(w,44)
                np.testing.assert_array_equal(pop.start[draw['owners']]+draw['local'],expected)
            cfg=argparse.Namespace(out=root/'norm',prepared=a.out,reference=ref,mask=ref,method='both',mdf=4.,
                                   endpoint=6.,workers=2,thresholds='0.50,0.75,0.90')
            normative_case(cfg)
            nominal=round(np.mean(pop.n))
            raw,ends=science.raw_tck(cfg.out/'stratified'/'master.tck',nominal)
            with np.load(cfg.out/'anchors.npz') as anchors:
                for k,(owner,local) in enumerate(zip(anchors['owners'],anchors['local'])):
                    original,idx=science.raw_tck(records[owner]['tck'])
                    np.testing.assert_array_equal(science.vertices(raw,ends,k),science.vertices(original,idx,local))
            for v in ('stratified','geometric'):
                matrix=np.load(cfg.out/v/'presence.npy')
                self.assertEqual(matrix.shape,(5,nominal))
                self.assertFalse(matrix[0].any())
                self.assertFalse((cfg.out/v/'presence-0.9.tsv').read_text().count('\n')>1)
                import csv
                prior=np.arange(nominal)
                for t,k in engine.threshold_table(cfg.thresholds,len(pop.rows)):
                    with (cfg.out/v/f'presence-{t}.tsv').open() as f:
                        rows=list(csv.DictReader(f,delimiter='\t'))
                    indices=np.array([int(r['master_index']) for r in rows],int)
                    np.testing.assert_array_equal(indices,np.flatnonzero(matrix.sum(axis=0)>=k))
                    self.assertTrue(np.all(np.isin(indices,prior)))
                    for row in rows:
                        i=int(row['master_index'])
                        s=int(row['source_participant'][4:])
                        self.assertEqual(float(row['frequency_excluding_source']),np.delete(matrix[:,i],s).mean())
                    prior=indices
            self.assertEqual(json.loads((cfg.out/'statistics.json').read_text())['rounded_master_count'],nominal)
            duplicate=records[1].copy()
            duplicate['session']='ses-b'
            manifest.write_text(json.dumps(records+[duplicate]))
            with self.assertRaisesRegex(ValueError,'one selected session'):
                engine.read_manifest(manifest,'ATR','trial')
            records[0]['cohort']='second'
            manifest.write_text(json.dumps(records))
            selected = engine.read_manifest(manifest,'ATR','trial')
            self.assertEqual({r['cohort'] for r in selected}, {'second','trial'})


if __name__=='__main__':
    unittest.main()
