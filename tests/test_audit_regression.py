#!/usr/bin/env python3
"""Read-only qualification checks using synthetic inputs; never uses research data.
Run against the installed candidate wheel. Expected failures expose current defects.
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
from anatractpy import consensus, nuclei, spatial_qc, tractography
from anatractpy.population import science, bootstrap_common


class AuditRegression(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='ana-audit-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.affine = np.eye(4)
        self.affine[0, 3] = 100

    def image(self, name, data=None, affine=None):
        path = self.root / (name + '.nii.gz')
        data = np.ones((3, 3, 3), np.uint8) if data is None else data
        nib.save(nib.Nifti1Image(data, self.affine if affine is None else affine), path)
        return path

    def test_spatial_qc_rejects_relative_translation(self):
        a = nib.load(self.image('reference'))
        b = self.affine.copy(); b[0, 3] += .0005
        img = nib.load(self.image('shifted', affine=b))
        with self.assertRaises(ValueError):
            spatial_qc.check_geometry(a, img, 'shifted')

    def test_restore_header_rejects_10mm_translation(self):
        a = self.image('segmentation')
        b = self.affine.copy(); b[0, 3] += 10
        mask = self.image('mask', affine=b)
        out = self.root / 'out.nii.gz'
        with self.assertRaises(ValueError):
            nuclei.restore_header(SimpleNamespace(segmentation=a, mask=mask, output=out))
        self.assertFalse(out.exists())

    def test_restore_header_accepts_rounding(self):
        a = self.image('segmentation')
        b = self.affine.copy(); b[1, 1] += 2**-23
        mask = self.image('mask', affine=b)
        out = self.root / 'out.nii.gz'
        nuclei.restore_header(SimpleNamespace(segmentation=a, mask=mask, output=out))
        np.testing.assert_array_equal(nib.load(out).affine, nib.load(a).affine)
        np.testing.assert_array_equal(nib.load(out).dataobj, nib.load(mask).dataobj)

    def test_atlas_rejects_fractional_label(self):
        path = self.image('atlas', np.full((3,3,3),10000.05,np.float32))
        with patch.object(tractography,'atlas_labels',side_effect=AssertionError('fractional labels passed validation')):
            with self.assertRaisesRegex(ValueError,'integer-valued'):
                tractography.build(path,self.root/'selectors.tsv',self.root/'labels.tsv',self.root/'out')

    def test_presence_rejects_nonbinary_uint8(self):
        folder = self.root/'stratified'; folder.mkdir()
        np.save(folder/'presence.npy',np.array([[0,1,2,255]],np.uint8))
        with self.assertRaises(ValueError):
            bootstrap_common.load_presence(self.root,'stratified')

    def test_presence_accepts_binary_uint8(self):
        folder = self.root/'stratified'; folder.mkdir()
        np.save(folder/'presence.npy',np.array([[0,1]],np.uint8))
        np.testing.assert_array_equal(bootstrap_common.load_presence(self.root,'stratified'),[[0,1]])

    def test_consensus_presence_accepts_rounding(self):
        ref = self.image('ref')
        b = self.affine.copy(); b[1,1] += 2**-23
        p = self.image('presence',affine=b)
        with patch.object(consensus,'load_tractogram',return_value=SimpleNamespace(streamlines=[])):
            self.assertEqual(consensus.load_presence_map({'presence_map':p,'tractogram':self.root/'empty.tck'},ref,nib.load(ref)),(27,0))

    def test_consensus_presence_rejects_real_shift(self):
        ref = self.image('ref')
        b = self.affine.copy(); b[0,3] += .01
        p = self.image('presence',affine=b)
        with patch.object(consensus,'load_tractogram',side_effect=AssertionError('invalid grid accepted')):
            with self.assertRaises(ValueError):
                consensus.load_presence_map({'presence_map':p,'tractogram':self.root/'empty.tck'},ref,nib.load(ref))

    def test_mdf_endpoints(self):
        science.load_matcher(science.matcher_path())
        r = np.zeros((1,24,3),np.float32); r[0,:,0] = np.arange(24)
        q = np.repeat(r,3,axis=0)
        q[:,-1,1] = [np.nextafter(np.float32(6),np.float32(0)),6,np.nextafter(np.float32(6),np.float32(10))]
        with science.Tree(r) as tree:
            ids, _, _ = tree.query(q,4,6)
        np.testing.assert_array_equal(ids,[0,0,-1])

    def test_mdf_near_cutoff_float64_oracle(self):
        science.load_matcher(science.matcher_path())
        r = np.zeros((1,24,3),np.float32); r[0,:,0] = np.arange(24)
        rng=np.random.default_rng(56)
        q=np.repeat(r,10000,axis=0)
        q[:,:,1]=4+rng.integers(-8,9,(len(q),24))*np.float32(2**-22)
        expected=q[:,:,1].astype(np.float64).mean(1)<4
        with science.Tree(r) as tree:
            ids,_,_=tree.query(q,4,6)
        wrong=np.count_nonzero((ids>=0)!=expected)
        self.assertEqual(wrong,0,f'{wrong}/10000 disagreements in deliberately near-threshold cases')

if __name__ == '__main__':
    unittest.main(verbosity=2)
