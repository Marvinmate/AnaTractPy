#!/bin/sh
set -eu
anatractpy_tractography_classify --version
anatractpy_population_match --version
python3 - <<'PY'
from importlib.metadata import version
from pathlib import Path
import ctypes
import anatractpy.population as p
for line in Path("/opt/anatractpy/container-core.txt").read_text().splitlines():
    if not line or line.startswith("#"):
        continue
    key, expected = line.split("==")
    assert version(key) == expected, (key, version(key), expected)
lib, = Path(p.__file__).parent.glob("_matcher*.so")
assert ctypes.CDLL(str(lib)).make_tree
from anatractpy.population import engine, products
from anatractpy import microstructure
from scipy.ndimage import map_coordinates
from dipy.segment.metricspeed import AveragePointwiseEuclideanMetric
import nibabel as nib
import numpy as np
from io import BytesIO
image = nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), np.eye(4))
assert np.array_equal(nib.Nifti1Image.from_bytes(image.to_bytes()).affine, np.eye(4))
PY
for tool in scil_tractogram_compute_density_map scil_tractogram_project_map_to_streamlines tckmap tsfvalidate; do
    command -v "$tool"
done
