"""Ordered projection checks, independent synthetic fixtures."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import nibabel as nib
import numpy as np
from dipy.io.stateful_tractogram import StatefulTractogram, Space
from dipy.io.streamline import save_tractogram
from anatractpy import consensus


class ConsensusProjectionTests(unittest.TestCase):
    def setUp(self):
        self.curves = [np.array([[2., 3., 4.], [3., 4., 5.], [4., 5., 6.]], dtype=np.float32),
                       np.array([[8., 3., 4.], [9., 4., 5.], [10., 5., 6.]], dtype=np.float32)]
        self.values = [np.full((3, 1), .5), np.full((3, 1), .9)]

    def score(self, curves, values):
        source = Mock(streamlines=self.curves)
        projected = Mock(streamlines=curves, data_per_point={"occurrence": values})
        with patch.object(consensus, "load_tractogram", side_effect=[projected, source]):
            return consensus.compute_geomean_scores(Path("source.tck"), Path("ref.nii.gz"), Path("projected.trk"))[1]

    def test_valid_scores_unchanged(self):
        np.testing.assert_allclose(self.score(self.curves, self.values), [.5 + consensus.EPS, .9 + consensus.EPS], rtol=0, atol=1e-12)

    def test_roundoff_accepted(self):
        np.testing.assert_allclose(self.score([c + 1e-5 for c in self.curves], self.values), [.5 + consensus.EPS, .9 + consensus.EPS], rtol=0, atol=1e-12)

    def test_permuted_streamlines_rejected(self):
        with self.assertRaisesRegex(ValueError, "geometry/order"):
            self.score(self.curves[::-1], self.values[::-1])

    def test_reversed_or_shifted_streamline_rejected(self):
        for first in (self.curves[0][::-1], self.curves[0] + .01):
            with self.subTest(first=first), self.assertRaisesRegex(ValueError, "geometry/order"):
                self.score([first, self.curves[1]], self.values)

    def test_changed_vertex_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "geometry/order"):
            self.score([self.curves[0][:2], self.curves[1]], self.values)
        with self.assertRaisesRegex(ValueError, "vertex count"):
            self.score(self.curves, [self.values[0][:2], self.values[1]])

    def test_invalid_occurrences_rejected(self):
        for invalid in (np.nan, np.inf, -.01, 1.01):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "occurrence values"):
                self.score(self.curves, [np.full((3,1), invalid), self.values[1]])

    def test_invalid_coordinates_rejected(self):
        curve = self.curves[0].copy(); curve[1,0] = np.inf
        with self.assertRaisesRegex(ValueError, "geometry/order"):
            self.score([curve, self.curves[1]], self.values)

    def test_real_oblique_tck_trk_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            theta = .1
            affine = np.array([[np.cos(theta), -np.sin(theta), 0, -12],
                               [np.sin(theta), np.cos(theta), 0, -12],
                               [0, 0, 1.2, -12], [0, 0, 0, 1]])
            ref = nib.Nifti1Image(np.ones((40,40,40), np.uint8), affine)
            rp = root / "ref.nii.gz"; nib.save(ref, rp)
            sp, pp = root / "source.tck", root / "projected.trk"
            save_tractogram(StatefulTractogram(self.curves, ref, Space.RASMM), str(sp), bbox_valid_check=False)
            save_tractogram(StatefulTractogram(self.curves, ref, Space.RASMM, data_per_point={"occurrence": self.values}), str(pp), bbox_valid_check=False)
            _, scores = consensus.compute_geomean_scores(sp, rp, pp)
            np.testing.assert_allclose(scores, [.5 + consensus.EPS, .9 + consensus.EPS], rtol=0, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
