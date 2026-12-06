import json
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

import anatractpy as atp
from anatractpy.population.science import save_tck


@pytest.fixture
def data(tmp_path):
    path = tmp_path / 'input.tck'
    curves = [np.array([[0, 0, 0], [4, 0, 0]]),
              np.array([[2, 0, 0], [2, 3, 0]]),
              np.array([[0, 2, 0], [0, 5, 0]]),
              np.array([[2, 0, 0], [2, 0, .2]])]
    save_tck(path, curves)
    mask = tmp_path / 'mask.nii.gz'
    voxels = np.zeros((5, 6, 2), dtype=np.uint8)
    voxels[2, 0, 0] = 1
    nib.save(nib.Nifti1Image(voxels, np.eye(4)), mask)
    return path, mask


@pytest.mark.parametrize('mode,count', [('intersection', 3), ('endpoint', 2), ('both-endpoints', 1)])
def test_extraction(data, tmp_path, mode, count):
    path, mask = data
    out = tmp_path / 'out.tck'
    result = atp.extract(path, mask=mask, mode=mode).save(out)
    assert result['streamline_count'] == atp.load(out).count == count
    if mode == 'intersection':
        np.testing.assert_allclose(next(iter(atp.load(out).streamlines)), [[0,0,0],[4,0,0]])


def test_oblique_mask_and_outside_segment(tmp_path):
    affine = np.array([[0,-2,0,10],[2,0,0,20],[0,0,3,30],[0,0,0,1]], dtype=float)
    mask = tmp_path / 'mask.nii.gz'
    voxels = np.zeros((4,4,4), dtype=np.uint8)
    voxels[1,1,1] = 1
    nib.save(nib.Nifti1Image(voxels, affine), mask)
    path = tmp_path / 'in.tck'
    save_tck(path, [nib.affines.apply_affine(affine, [[-2,1,1],[6,1,1]]),
                    nib.affines.apply_affine(affine, [[-2,2,1],[6,2,1]])])
    out = tmp_path / 'out.tck'
    assert atp.extract(path, mask=mask).save(out)['streamline_count'] == 1


def test_filter_inclusive(data, tmp_path):
    out = tmp_path / 'out.tck'
    atp.filter(data[0], min_length=3, max_length=4).save(out)
    np.testing.assert_allclose(atp.load(out).lengths, [4,3,3])


def test_empty_output(data, tmp_path):
    out = tmp_path / 'empty.tck'
    atp.filter(data[0], min_length=100).save(out)
    assert atp.load(out).count == 0


def test_resampling_duplicates_and_endpoints(tmp_path):
    path = tmp_path / 'input.tck'
    save_tck(path, [np.array([[0,0,0],[0,0,0],[3,0,0],[3,4,0]])])
    out = tmp_path / 'out.tck'
    atp.resample(path, points=8).save(out)
    p = next(iter(atp.load(out).streamlines))
    assert p.shape == (8,3)
    np.testing.assert_allclose(p, [[0,0,0],[1,0,0],[2,0,0],[3,0,0],[3,1,0],[3,2,0],[3,3,0],[3,4,0]])


def test_save_overwrite_protection(data, tmp_path):
    path, _ = data
    out = tmp_path / 'out.tck'
    original = path.read_bytes()
    atp.load(path).save(out)
    with pytest.raises(FileExistsError):
        atp.load(path).save(out)
    with pytest.raises(ValueError):
        atp.load(path).save(path, force=True)
    atp.filter(path, min_length=4).save(out, force=True)
    assert atp.load(out).count == 1
    assert path.read_bytes() == original


def test_invalid_geometry_no_partial_output(tmp_path):
    path = tmp_path / 'in.tck'
    save_tck(path, [np.array([[0,0,0],[1,0,0]]), np.array([[0,0,0],[0,0,0]])])
    out = tmp_path / 'out.tck'
    with pytest.raises(ValueError):
        atp.resample(path).save(out)
    assert not out.exists()
    assert not list(tmp_path.glob('.out-*.tck'))


@pytest.mark.parametrize('operation,kwargs', [(atp.filter, {}), (atp.filter, {'min_length': 4, 'max_length': 3}), (atp.resample, {'points': 1})])
def test_invalid_parameters(data, operation, kwargs):
    with pytest.raises(ValueError):
        operation(data[0], **kwargs)


def test_cli(data, tmp_path):
    out = tmp_path / 'out.tck'
    result = subprocess.run([sys.executable, '-m', 'anatractpy', 'resample', str(data[0]), str(out), '--points', '7'], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)['streamline_count'] == 4
    assert all(len(s) == 7 for s in atp.load(out).streamlines)
