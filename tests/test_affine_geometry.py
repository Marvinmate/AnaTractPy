import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np

from anatractpy.tractography import extract


class ReachedSelection(Exception):
    pass


class TestAffineGeometry(unittest.TestCase):

    def check_geometry(self, delta=0, shift=0,
                       different_shape=False, accepted=True):

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            affine = np.eye(4)
            affine[1, 1] = 0.9982962012291

            mask_affine = affine.copy()
            mask_affine[1, 1] += delta
            mask_affine[0, 3] += shift

            atlas_path = root / "atlas.nii.gz"
            mask_path = root / "mask.nii.gz"

            shape = (10, 10, 10)
            mask_shape = (11, 10, 10) if different_shape else shape

            nib.save(nib.Nifti1Image(
                np.ones(shape, dtype=np.int16), affine
            ), atlas_path)

            nib.save(nib.Nifti1Image(
                np.ones(mask_shape, dtype=np.uint8), mask_affine
            ), mask_path)

            args = SimpleNamespace(
                source_mask=mask_path,
                atlas=atlas_path,
                candidate_tck=root / "candidates.tck"
            )

            if delta:
                self.assertFalse(np.array_equal(
                    nib.load(mask_path).affine,
                    nib.load(atlas_path).affine
                ))

            with patch(
                "anatractpy.tractography.select_streamlines",
                side_effect=ReachedSelection
            ) as selection:

                if accepted:
                    with self.assertRaises(ReachedSelection):
                        extract(args)
                    selection.assert_called_once()
                else:
                    with self.assertRaisesRegex(
                        ValueError, "different geometry"
                    ):
                        extract(args)
                    selection.assert_not_called()

    def test_identical_affines(self):
        self.check_geometry()

    def test_geste_sub1011_rounding(self):
        self.check_geometry(delta=2**-24)

    def test_translation_001_mm(self):
        self.check_geometry(shift=0.01, accepted=False)

    def test_translation_1_mm(self):
        self.check_geometry(shift=1, accepted=False)

    def test_different_dimensions(self):
        self.check_geometry(different_shape=True, accepted=False)


if __name__ == "__main__":
    unittest.main()
