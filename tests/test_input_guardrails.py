"""Native-grid and C++ input validation regression tests (synthetic data only)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import nibabel as nib
import numpy as np
from anatractpy import microstructure
from anatractpy.population import science


class NativeGridTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = nib.Nifti1Image(np.ones((3, 3, 3), np.float32), np.eye(4))

    def write(self, name, data=None, shift=0, rounding=0):
        affine = np.eye(4)
        affine[0, 3] = shift
        affine[1, 1] += rounding
        path = self.root / (name + '.nii.gz')
        nib.save(nib.Nifti1Image(np.ones(self.ref.shape, np.float32) if data is None else data, affine), path)
        return path

    def test_native_rounding(self):
        np.testing.assert_array_equal(microstructure.load_image(self.write('ok', rounding=2**-23), self.ref), np.ones(self.ref.shape))

    def test_native_shift_and_shape(self):
        for path in (self.write('shifted', shift=.01), self.write('shape', np.ones((3, 3, 4), np.float32)), self.write('4d', np.ones((3, 3, 3, 1), np.float32))):
            with self.subTest(path=path), self.assertRaises(ValueError):
                microstructure.load_image(path, self.ref)

    def test_density_validation_before_statistics(self):
        for name, value in [('nan', np.nan), ('inf', np.inf), ('negative', -1.)]:
            with self.subTest(name=name):
                data = np.ones(self.ref.shape, np.float32); data[0, 0, 0] = value
                rows = []
                with self.assertRaisesRegex(ValueError, 'density'):
                    microstructure.add_structure(rows, {'FA': np.ones(self.ref.shape)}, 'sub-1', 'ses-1', 'GLOBAL', 'global', self.write(name, data), reference=self.ref)
                self.assertEqual(rows, [])

    def test_density_grid_before_statistics(self):
        rows = []
        with self.assertRaisesRegex(ValueError, 'grid'):
            microstructure.add_structure(rows, {'FA': np.ones(self.ref.shape)}, 'sub-1', 'ses-1', 'GLOBAL', 'global', self.write('shifted_density', shift=.01), reference=self.ref)
        self.assertEqual(rows, [])


class MatcherGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        science.load_matcher(science.matcher_path())

    def setUp(self):
        self.points = np.zeros((1, 24, 3), np.float32)
        self.points[0, :, 0] = np.arange(24)

    def test_invalid_reference(self):
        for value in (np.nan, np.inf, -np.inf):
            ref = self.points.copy(); ref[0, 5, 1] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite'):
                science.Tree(ref)

    def test_invalid_query(self):
        with science.Tree(self.points) as tree:
            for value in (np.nan, np.inf, -np.inf):
                query = self.points.copy(); query[0, 5, 1] = value
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite'):
                    tree.query(query, 4, 6)

    def test_invalid_lengths(self):
        for lengths in ([np.nan], [np.inf], [-1], [0], [], [23, 23]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                science.strata(self.points, lengths)

    def test_valid_and_empty_inputs(self):
        self.assertEqual(science.strata(self.points, [23]).shape, (1,))
        empty = np.empty((0,24,3), np.float32)
        self.assertEqual(science.strata(empty, []).size, 0)
        with science.Tree(self.points) as tree:
            ids, distances, _ = tree.query(self.points, 4, 6)
            np.testing.assert_array_equal(ids, [0]); np.testing.assert_array_equal(distances, [0.])
        with science.Tree(empty) as tree:
            ids, distances, _ = tree.query(self.points, 4, 6)
            np.testing.assert_array_equal(ids, [-1]); self.assertTrue(np.isinf(distances).all())


if __name__ == '__main__':
    unittest.main()
